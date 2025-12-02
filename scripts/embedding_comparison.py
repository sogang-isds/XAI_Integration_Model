#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
임베딩 비교 실험 스크립트

Attention Pooling 전/후 임베딩을 비교하여 유사 음성 검색에 최적인 레이어를 선정합니다.

비교 대상:
1. Pre-Attention: 세그먼트별 임베딩의 평균 (Attention Pooling 전)
2. Task-Specific: 태스크별 Attention Pooling 결과 (후)
3. Fused Embedding: 4개 태스크 결합 (1024차원)
4. Fused Features: 최종 압축 표현 (256차원)

평가 지표:
- Precision@K: 상위 K개 검색 결과 중 동일 심각도 비율
- Silhouette Score: 클러스터 분리도
- 클래스 내/간 유사도 비율
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import silhouette_score
from tqdm import tqdm

# 프로젝트 루트를 Python 경로에 추가
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import MultiTaskAllTasksDataset
from common import AUDIO_DATA_HOME
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


class EmbeddingExtractor:
    """임베딩 추출기 (Forward Hook을 사용하여 Pre-Attention 임베딩도 추출)"""

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()

        # Pre-attention 임베딩 저장소
        self.pre_attention_embeddings = {}

        # Forward hooks 등록
        self._register_hooks()

    def _register_hooks(self):
        """Pre-attention 임베딩 추출을 위한 hook 등록"""
        # 주의: forward 메서드 내부에서 직접 캡처해야 함
        # 여기서는 모델의 post_whisper_layer 출력을 캡처
        pass  # 모델 forward에서 직접 처리

    def extract_embeddings(self, dataloader, max_samples=None):
        """
        데이터로더에서 모든 임베딩 추출

        Returns:
            dict: {
                'speaker_ids': list,
                'severities': list,
                'pre_attention': {task: np.array},  # 세그먼트 평균
                'task_specific': {task: np.array},  # attention pooling 후
                'fused_embedding': np.array,  # 1024차원
                'fused_features': np.array,  # 256차원
            }
        """
        results = {
            'speaker_ids': [],
            'severities': [],
            'pre_attention': defaultdict(list),
            'task_specific': defaultdict(list),
            'fused_embedding': [],
            'fused_features': [],
            'attention_weights': defaultdict(list),
        }

        sample_count = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="임베딩 추출"):
                if max_samples and sample_count >= max_samples:
                    break

                # 배치 언패킹
                (paragraph_audios_list, paragraph_lengths,
                 word_audios_list, word_lengths,
                 ddk_audios_batch, mpt_audios_batch,
                 severities, speaker_ids, _) = batch

                # GPU로 이동
                paragraph_audios_list = paragraph_audios_list.to(self.device)
                word_audios_list = word_audios_list.to(self.device)
                ddk_audios_batch = ddk_audios_batch.to(self.device)
                mpt_audios_batch = mpt_audios_batch.to(self.device)
                paragraph_lengths = paragraph_lengths.to(self.device)
                word_lengths = word_lengths.to(self.device)

                # Forward pass with explanations
                logits, explanations = self.model(
                    paragraph_audios_list, paragraph_lengths,
                    word_audios_list, word_lengths,
                    ddk_audios_batch, mpt_audios_batch,
                    return_explanations=True
                )

                # Pre-attention 임베딩 추출 (커스텀 forward 필요)
                pre_attention = self._extract_pre_attention(
                    paragraph_audios_list, paragraph_lengths,
                    word_audios_list, word_lengths,
                    ddk_audios_batch, mpt_audios_batch
                )

                # 결과 저장
                batch_size = len(speaker_ids)
                for i in range(batch_size):
                    results['speaker_ids'].append(speaker_ids[i])
                    results['severities'].append(severities[i].item())

                    # Pre-attention (세그먼트 평균)
                    for task in ['paragraph', 'word', 'ddk', 'mpt']:
                        results['pre_attention'][task].append(
                            pre_attention[task][i].cpu().numpy()
                        )

                    # Task-specific (attention pooling 후)
                    for task in ['paragraph', 'word', 'ddk', 'mpt']:
                        results['task_specific'][task].append(
                            explanations['task_embeddings'][task][i].cpu().numpy()
                        )

                    # Fused
                    results['fused_embedding'].append(
                        explanations['fused_embedding'][i].cpu().numpy()
                    )
                    results['fused_features'].append(
                        explanations['fused_features'][i].cpu().numpy()
                    )

                    # Attention weights
                    for task in ['paragraph', 'word', 'ddk', 'mpt']:
                        results['attention_weights'][task].append(
                            explanations['attention_weights'][task][i].cpu().numpy()
                        )

                sample_count += batch_size

        # 리스트를 numpy 배열로 변환
        for task in ['paragraph', 'word', 'ddk', 'mpt']:
            results['pre_attention'][task] = np.stack(results['pre_attention'][task])
            results['task_specific'][task] = np.stack(results['task_specific'][task])
            results['attention_weights'][task] = results['attention_weights'][task]

        results['fused_embedding'] = np.stack(results['fused_embedding'])
        results['fused_features'] = np.stack(results['fused_features'])

        return results

    def _extract_pre_attention(self, paragraph_audios, paragraph_lengths,
                               word_audios, word_lengths,
                               ddk_audios, mpt_audios):
        """
        Attention Pooling 전 임베딩 추출 (세그먼트 평균)

        모델의 post_whisper_layer 출력을 직접 계산하여 추출
        """
        batch_size = paragraph_audios.size(0)

        # Paragraph: 세그먼트별 임베딩 추출 후 평균
        max_paragraph_segments = paragraph_audios.size(1)
        paragraph_all = paragraph_audios.reshape(batch_size * max_paragraph_segments, -1)

        paragraph_audio_list = [paragraph_all[i].cpu().numpy() for i in range(paragraph_all.size(0))]
        paragraph_inputs = self.model.feature_extractor(
            paragraph_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        paragraph_features = paragraph_inputs.input_features.to(self.device)
        paragraph_whisper = self.model.whisper_model.encoder(paragraph_features).last_hidden_state
        paragraph_embeddings = self.model.post_whisper_layer(paragraph_whisper)
        paragraph_embeddings = paragraph_embeddings.reshape(batch_size, max_paragraph_segments, -1)

        # 유효한 세그먼트만 평균
        paragraph_pre_attn = []
        for i in range(batch_size):
            valid_len = paragraph_lengths[i].item()
            if valid_len > 0:
                paragraph_pre_attn.append(paragraph_embeddings[i, :valid_len].mean(dim=0))
            else:
                paragraph_pre_attn.append(paragraph_embeddings[i, 0])
        paragraph_pre_attn = torch.stack(paragraph_pre_attn)

        # Word: 윈도우별 임베딩 추출 후 평균
        max_word_windows = word_audios.size(1)
        word_all = word_audios.reshape(batch_size * max_word_windows, -1)

        word_audio_list = [word_all[i].cpu().numpy() for i in range(word_all.size(0))]
        word_inputs = self.model.feature_extractor(
            word_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        word_features = word_inputs.input_features.to(self.device)
        word_whisper = self.model.whisper_model.encoder(word_features).last_hidden_state
        word_embeddings = self.model.post_whisper_layer(word_whisper)
        word_embeddings = word_embeddings.reshape(batch_size, max_word_windows, -1)

        word_pre_attn = []
        for i in range(batch_size):
            valid_len = word_lengths[i].item()
            if valid_len > 0:
                word_pre_attn.append(word_embeddings[i, :valid_len].mean(dim=0))
            else:
                word_pre_attn.append(word_embeddings[i, 0])
        word_pre_attn = torch.stack(word_pre_attn)

        # DDK: 4개 태스크 평균
        num_ddk = 4
        ddk_all = ddk_audios.reshape(batch_size * num_ddk, -1)

        ddk_audio_list = [ddk_all[i].cpu().numpy() for i in range(ddk_all.size(0))]
        ddk_inputs = self.model.feature_extractor(
            ddk_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        ddk_features = ddk_inputs.input_features.to(self.device)
        ddk_whisper = self.model.whisper_model.encoder(ddk_features).last_hidden_state
        ddk_embeddings = self.model.post_whisper_layer(ddk_whisper)
        ddk_embeddings = ddk_embeddings.reshape(batch_size, num_ddk, -1)
        ddk_pre_attn = ddk_embeddings.mean(dim=1)

        # MPT: 3개 태스크 평균
        num_mpt = 3
        mpt_all = mpt_audios.reshape(batch_size * num_mpt, -1)

        mpt_audio_list = [mpt_all[i].cpu().numpy() for i in range(mpt_all.size(0))]
        mpt_inputs = self.model.feature_extractor(
            mpt_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        mpt_features = mpt_inputs.input_features.to(self.device)
        mpt_whisper = self.model.whisper_model.encoder(mpt_features).last_hidden_state
        mpt_embeddings = self.model.post_whisper_layer(mpt_whisper)
        mpt_embeddings = mpt_embeddings.reshape(batch_size, num_mpt, -1)
        mpt_pre_attn = mpt_embeddings.mean(dim=1)

        return {
            'paragraph': paragraph_pre_attn,
            'word': word_pre_attn,
            'ddk': ddk_pre_attn,
            'mpt': mpt_pre_attn
        }


def compute_precision_at_k(embeddings, severities, k_values=[3, 5, 10]):
    """
    Precision@K 계산: 상위 K개 검색 결과 중 동일 심각도 비율
    """
    n_samples = len(severities)
    similarity_matrix = cosine_similarity(embeddings)

    results = {}
    for k in k_values:
        if k >= n_samples:
            k = n_samples - 1

        precisions = []
        for i in range(n_samples):
            # 자기 자신 제외하고 가장 유사한 k개 찾기
            sim_scores = similarity_matrix[i].copy()
            sim_scores[i] = -np.inf  # 자기 자신 제외
            top_k_indices = np.argsort(sim_scores)[-k:]

            # 동일 심각도 비율
            same_severity_count = sum(1 for idx in top_k_indices if severities[idx] == severities[i])
            precisions.append(same_severity_count / k)

        results[f'P@{k}'] = np.mean(precisions)

    return results


def compute_intra_inter_ratio(embeddings, severities):
    """
    클래스 내/간 유사도 비율 계산

    Returns:
        ratio: 클래스 내 평균 유사도 / 클래스 간 평균 유사도
    """
    similarity_matrix = cosine_similarity(embeddings)
    severities = np.array(severities)

    intra_similarities = []
    inter_similarities = []

    n_samples = len(severities)
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if severities[i] == severities[j]:
                intra_similarities.append(similarity_matrix[i, j])
            else:
                inter_similarities.append(similarity_matrix[i, j])

    intra_mean = np.mean(intra_similarities) if intra_similarities else 0
    inter_mean = np.mean(inter_similarities) if inter_similarities else 1

    ratio = intra_mean / inter_mean if inter_mean != 0 else float('inf')

    return {
        'intra_mean': intra_mean,
        'inter_mean': inter_mean,
        'ratio': ratio
    }


def compute_silhouette(embeddings, severities):
    """Silhouette Score 계산"""
    if len(set(severities)) < 2:
        return {'silhouette': 0.0}

    try:
        score = silhouette_score(embeddings, severities)
    except:
        score = 0.0

    return {'silhouette': score}


def evaluate_embeddings(embeddings, severities, name):
    """임베딩 평가"""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  차원: {embeddings.shape[1]}")

    # Precision@K
    precision_results = compute_precision_at_k(embeddings, severities)
    print(f"\n  [Precision@K]")
    for k, v in precision_results.items():
        print(f"    {k}: {v:.4f}")

    # 클래스 내/간 유사도
    ratio_results = compute_intra_inter_ratio(embeddings, severities)
    print(f"\n  [클래스 내/간 유사도]")
    print(f"    클래스 내 평균: {ratio_results['intra_mean']:.4f}")
    print(f"    클래스 간 평균: {ratio_results['inter_mean']:.4f}")
    print(f"    비율 (내/간): {ratio_results['ratio']:.4f}")

    # Silhouette Score
    sil_results = compute_silhouette(embeddings, severities)
    print(f"\n  [Silhouette Score]")
    print(f"    Score: {sil_results['silhouette']:.4f}")

    return {
        'name': name,
        'dim': embeddings.shape[1],
        **precision_results,
        **ratio_results,
        **sil_results
    }


def collate_fn(batch):
    """배치 콜레이트 함수 - 오디오 길이가 다른 경우 패딩 처리"""
    paragraph_audios_list = []
    word_audios_list = []
    ddk_audios_list = []
    mpt_audios_list = []
    severities = []
    speaker_ids = []
    egemaps_list = []

    for paragraph_audios, word_audios, ddk_audios, mpt_audios, severity, speaker_id, egemaps in batch:
        # Paragraph: 리스트의 각 텐서를 패딩 후 스택
        max_para_audio = max(a.size(0) for a in paragraph_audios)
        para_padded = [torch.nn.functional.pad(a, (0, max_para_audio - a.size(0))) for a in paragraph_audios]
        paragraph_tensor = torch.stack(para_padded)
        paragraph_audios_list.append(paragraph_tensor)

        # Word: 리스트의 각 텐서를 패딩 후 스택
        max_word_audio = max(a.size(0) for a in word_audios)
        word_padded = [torch.nn.functional.pad(a, (0, max_word_audio - a.size(0))) for a in word_audios]
        word_tensor = torch.stack(word_padded)
        word_audios_list.append(word_tensor)

        # DDK: 리스트의 각 텐서를 패딩 후 스택
        max_ddk_audio = max(a.size(0) for a in ddk_audios)
        ddk_padded = [torch.nn.functional.pad(a, (0, max_ddk_audio - a.size(0))) for a in ddk_audios]
        ddk_tensor = torch.stack(ddk_padded)
        ddk_audios_list.append(ddk_tensor)

        # MPT: 리스트의 각 텐서를 패딩 후 스택
        max_mpt_audio = max(a.size(0) for a in mpt_audios)
        mpt_padded = [torch.nn.functional.pad(a, (0, max_mpt_audio - a.size(0))) for a in mpt_audios]
        mpt_tensor = torch.stack(mpt_padded)
        mpt_audios_list.append(mpt_tensor)

        severities.append(severity)
        speaker_ids.append(speaker_id)
        egemaps_list.append(egemaps)

    # Paragraph 배치 패딩
    paragraph_lengths = torch.tensor([p.size(0) for p in paragraph_audios_list])
    max_para_len = max(p.size(0) for p in paragraph_audios_list)
    max_para_audio_len = max(p.size(1) for p in paragraph_audios_list)

    paragraph_padded = torch.zeros(len(batch), max_para_len, max_para_audio_len)
    for i, p in enumerate(paragraph_audios_list):
        paragraph_padded[i, :p.size(0), :p.size(1)] = p

    # Word 배치 패딩
    word_lengths = torch.tensor([w.size(0) for w in word_audios_list])
    max_word_len = max(w.size(0) for w in word_audios_list)
    max_word_audio_len = max(w.size(1) for w in word_audios_list)

    word_padded = torch.zeros(len(batch), max_word_len, max_word_audio_len)
    for i, w in enumerate(word_audios_list):
        word_padded[i, :w.size(0), :w.size(1)] = w

    # DDK 배치 패딩 (고정 크기: 4개 태스크)
    max_ddk_audio_len = max(d.size(1) for d in ddk_audios_list)
    ddk_batch_padded = torch.zeros(len(batch), 4, max_ddk_audio_len)
    for i, d in enumerate(ddk_audios_list):
        ddk_batch_padded[i, :, :d.size(1)] = d

    # MPT 배치 패딩 (고정 크기: 3개 태스크)
    max_mpt_audio_len = max(m.size(1) for m in mpt_audios_list)
    mpt_batch_padded = torch.zeros(len(batch), 3, max_mpt_audio_len)
    for i, m in enumerate(mpt_audios_list):
        mpt_batch_padded[i, :, :m.size(1)] = m

    severities = torch.tensor(severities)

    return (paragraph_padded, paragraph_lengths,
            word_padded, word_lengths,
            ddk_batch_padded, mpt_batch_padded,
            severities, speaker_ids, egemaps_list)


def load_model(checkpoint_path, device='cuda'):
    """모델 로드 (PyTorch Lightning 체크포인트)"""
    # 모델 임포트
    sys.path.insert(0, str(PROJECT_ROOT / 'training' / 'multi_task_fusion'))
    from whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel

    # Lightning의 load_from_checkpoint 사용 (strict=False로 추가 키 무시)
    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        checkpoint_path,
        map_location=device,
        strict=False
    )

    model.to(device)
    model.eval()

    return model


def create_dataset_from_csv(csv_path, data_home):
    """CSV 파일에서 데이터셋 생성"""
    # CSV 로드
    df = pd.read_csv(csv_path)
    speaker_ids = df['ID'].tolist()

    # 메타데이터 생성 (임시)
    metadata = {}
    for _, row in df.iterrows():
        metadata[row['ID']] = {'severity': int(row['severity'])}

    # 임시 메타데이터 파일 저장
    import json
    import tempfile

    metadata_path = Path(data_home) / 'metadata_temp.json'
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f)

    return speaker_ids, metadata, metadata_path


def merge_json_files(json_paths):
    """여러 JSON 파일을 병합"""
    import json

    merged = {'speaker': {}}

    for json_path in json_paths:
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'speaker' in data:
                    merged['speaker'].update(data['speaker'])

    return merged


def merge_complete_files(json_paths):
    """complete_files JSON 파일 병합"""
    import json

    merged = {'by_task': {}}

    for json_path in json_paths:
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'by_task' in data:
                    for task_key, task_data in data['by_task'].items():
                        if task_key not in merged['by_task']:
                            merged['by_task'][task_key] = {'files': []}
                        merged['by_task'][task_key]['files'].extend(task_data.get('files', []))

    return merged


def main():
    import argparse

    parser = argparse.ArgumentParser(description='임베딩 비교 실험')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='모델 체크포인트 경로')
    parser.add_argument('--csv', type=str,
                        default='data/processed/clinical_items_consensus_median_labeled.csv',
                        help='화자 메타데이터 CSV 경로')
    parser.add_argument('--data_home', type=str,
                        default='${AUDIO_DATA_HOME}',
                        help='오디오 데이터 홈 경로')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='배치 크기')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='최대 샘플 수 (테스트용)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='디바이스 (cuda/cpu)')

    args = parser.parse_args()

    # 경로 설정
    checkpoint_path = PROJECT_ROOT / args.checkpoint
    csv_path = PROJECT_ROOT / args.csv
    data_home = args.data_home

    print("=" * 70)
    print("  임베딩 비교 실험: Attention Pooling 전 vs 후")
    print("=" * 70)
    print(f"\n설정:")
    print(f"  - 체크포인트: {checkpoint_path}")
    print(f"  - CSV: {csv_path}")
    print(f"  - 데이터 홈: {data_home}")
    print(f"  - 디바이스: {args.device}")

    # CSV에서 화자 정보 로드
    df = pd.read_csv(csv_path)
    print(f"\n화자 정보:")
    print(f"  - 총 화자 수: {len(df)}")
    print(f"  - 심각도 분포:")
    severity_names = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}
    for sev, count in df['severity'].value_counts().sort_index().items():
        print(f"      {severity_names.get(sev, sev)}: {count}명")

    # 메타데이터 생성
    metadata = {}
    for _, row in df.iterrows():
        metadata[row['ID']] = {'severity': int(row['severity'])}

    # 임시 메타데이터 파일
    import tempfile
    import json

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(metadata, f)
        metadata_path = f.name

    # JSON 파일 병합 (train + valid + test)
    paragraph_jsons = [
        os.path.join(data_home, 'split', '006_windows', 'train_006_windows_complete.json'),
        os.path.join(data_home, 'split', '006_windows', 'valid_006_windows_complete.json'),
        os.path.join(data_home, 'split', '006_windows', 'test_006_windows_complete.json'),
    ]

    word_jsons = [
        os.path.join(data_home, 'split', '009_windows', 'train_009_windows_complete.json'),
        os.path.join(data_home, 'split', '009_windows', 'valid_009_windows_complete.json'),
        os.path.join(data_home, 'split', '009_windows', 'test_009_windows_complete.json'),
    ]

    complete_files_jsons = [
        os.path.join(data_home, 'split', 'complete_files', 'train_complete_files_v1.9.2.json'),
        os.path.join(data_home, 'split', 'complete_files', 'valid_complete_files_v1.9.2.json'),
        os.path.join(data_home, 'split', 'complete_files', 'test_complete_files_v1.9.2.json'),
    ]

    # 병합된 JSON 파일 생성
    merged_paragraph = merge_json_files(paragraph_jsons)
    merged_word = merge_json_files(word_jsons)
    merged_complete = merge_complete_files(complete_files_jsons)

    # 임시 파일로 저장
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(merged_paragraph, f)
        merged_paragraph_path = f.name

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(merged_word, f)
        merged_word_path = f.name

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(merged_complete, f)
        merged_complete_path = f.name

    try:
        # 데이터셋 생성
        print("\n데이터셋 로딩 중...")
        dataset = MultiTaskAllTasksDataset(
            paragraph_json=merged_paragraph_path,
            word_json=merged_word_path,
            complete_files_json=merged_complete_path,
            metadata_path=metadata_path,
            base_audio_path=data_home,
            max_paragraph_segments=10,
            max_word_windows=10
        )

        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn
        )

        # 모델 로드
        print("\n모델 로딩 중...")
        model = load_model(checkpoint_path, args.device)

        # 임베딩 추출기 생성
        extractor = EmbeddingExtractor(model, args.device)

        # 임베딩 추출
        print("\n임베딩 추출 중...")
        results = extractor.extract_embeddings(dataloader, args.max_samples)

        print(f"\n추출된 샘플 수: {len(results['speaker_ids'])}")

        # 비교 실험 결과 저장
        all_results = []

        # 1. Pre-Attention 임베딩 (태스크별 + 결합)
        print("\n" + "=" * 70)
        print("  실험 1: Attention Pooling 전 임베딩")
        print("=" * 70)

        for task in ['paragraph', 'word', 'ddk', 'mpt']:
            result = evaluate_embeddings(
                results['pre_attention'][task],
                results['severities'],
                f"Pre-Attention ({task.upper()})"
            )
            all_results.append(result)

        # Pre-attention 결합
        pre_attention_concat = np.concatenate([
            results['pre_attention']['paragraph'],
            results['pre_attention']['word'],
            results['pre_attention']['ddk'],
            results['pre_attention']['mpt']
        ], axis=1)
        result = evaluate_embeddings(
            pre_attention_concat,
            results['severities'],
            "Pre-Attention (결합, 1024차원)"
        )
        all_results.append(result)

        # 2. Task-Specific 임베딩 (Attention Pooling 후)
        print("\n" + "=" * 70)
        print("  실험 2: Attention Pooling 후 임베딩")
        print("=" * 70)

        for task in ['paragraph', 'word', 'ddk', 'mpt']:
            result = evaluate_embeddings(
                results['task_specific'][task],
                results['severities'],
                f"Post-Attention ({task.upper()})"
            )
            all_results.append(result)

        # 3. Fused Embeddings
        print("\n" + "=" * 70)
        print("  실험 3: Fusion 임베딩")
        print("=" * 70)

        result = evaluate_embeddings(
            results['fused_embedding'],
            results['severities'],
            "Fused Embedding (1024차원)"
        )
        all_results.append(result)

        result = evaluate_embeddings(
            results['fused_features'],
            results['severities'],
            "Fused Features (256차원)"
        )
        all_results.append(result)

        # 요약
        print("\n" + "=" * 70)
        print("  종합 비교 (P@5 기준 정렬)")
        print("=" * 70)

        # P@5 기준 정렬
        sorted_results = sorted(all_results, key=lambda x: x.get('P@5', 0), reverse=True)

        print(f"\n{'임베딩':<35} {'차원':>6} {'P@3':>8} {'P@5':>8} {'P@10':>8} {'내/간':>8} {'Sil':>8}")
        print("-" * 90)

        for r in sorted_results:
            print(f"{r['name']:<35} {r['dim']:>6} {r.get('P@3', 0):>8.4f} {r.get('P@5', 0):>8.4f} {r.get('P@10', 0):>8.4f} {r.get('ratio', 0):>8.4f} {r.get('silhouette', 0):>8.4f}")

        # 최적 임베딩 추천
        best = sorted_results[0]
        print("\n" + "=" * 70)
        print(f"  추천 임베딩: {best['name']}")
        print(f"  - P@5: {best.get('P@5', 0):.4f}")
        print(f"  - Silhouette: {best.get('silhouette', 0):.4f}")
        print("=" * 70)

    finally:
        # 임시 파일 삭제
        for temp_path in [metadata_path, merged_paragraph_path, merged_word_path, merged_complete_path]:
            if os.path.exists(temp_path):
                os.remove(temp_path)


if __name__ == '__main__':
    main()
