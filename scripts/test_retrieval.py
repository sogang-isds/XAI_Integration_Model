"""
검색 성능 테스트 스크립트

학습된 MultiTaskRetrievalModel을 사용하여:
1. Train ∩ Clinical (85명) → 검색 인덱스 (DB) 구축
2. Test ∩ Clinical (36명) → 검색 쿼리
3. 임상 항목 점수 기반 유사도와 비교하여 검색 성능 평가
"""

import os
import sys
import json
import argparse
import pickle
import hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import spearmanr
from collections import defaultdict

# 프로젝트 루트 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dataset import MultiTaskAllTasksDataset
from common import AUDIO_DATA_HOME
from training.multi_task_fusion.multi_level_retrieval.whisper_multitask_retrieval import MultiTaskRetrievalModel
from training.multi_task_fusion.multi_level_retrieval.retrieval_utils import (
    EmbeddingDatabase, compute_spearman_correlation
)

# 프로젝트 루트 및 캐시 디렉토리
PROJECT_ROOT = Path(__file__).parent.parent
CACHE_DIR = PROJECT_ROOT / 'cache' / 'retrieval_embeddings'


def get_cache_key(checkpoint_path: str, data_home: str) -> str:
    """
    캐시 키 생성

    Args:
        checkpoint_path: 체크포인트 경로
        data_home: 데이터 홈 경로

    Returns:
        str: 캐시 파일명
    """
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.exists():
        ckpt_mtime = ckpt_path.stat().st_mtime
    else:
        ckpt_mtime = 0

    key_str = f"{checkpoint_path}|{data_home}|{ckpt_mtime}"
    key_hash = hashlib.md5(key_str.encode()).hexdigest()[:12]

    ckpt_name = ckpt_path.stem if ckpt_path.exists() else "unknown"
    cache_name = f"retrieval_emb_{ckpt_name}_{key_hash}.pkl"

    return cache_name


def save_embeddings_cache(data: dict, cache_path: Path):
    """임베딩 결과를 캐시 파일로 저장"""
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)

    print(f"   캐시 저장됨: {cache_path}")


def load_embeddings_cache(cache_path: Path) -> dict:
    """캐시 파일에서 임베딩 결과 로드"""
    if not cache_path.exists():
        return None

    try:
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        print(f"   캐시 로드됨: {cache_path}")
        return data
    except Exception as e:
        print(f"   캐시 로드 실패: {e}")
        return None


def load_clinical_items(csv_path: str) -> pd.DataFrame:
    """임상 항목 데이터 로드"""
    df = pd.read_csv(csv_path)
    return df


def get_speaker_split_mapping(audio_data_home: str) -> dict:
    """화자별 split 정보 로드"""
    complete_files_base = os.path.join(audio_data_home, "split/complete_files")

    speaker_to_split = {}

    for split_name in ['train', 'valid', 'test']:
        json_path = os.path.join(complete_files_base, f"{split_name}_complete_files_v1.9.2.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
                # JSON 구조: {'by_speaker': {'speaker_id': {...}, ...}, ...}
                by_speaker = data.get('by_speaker', {})
                for speaker_id in by_speaker.keys():
                    speaker_to_split[speaker_id] = split_name

    return speaker_to_split


def compute_clinical_similarity(clinical_df: pd.DataFrame, speaker1: str, speaker2: str,
                                task_columns: dict = None) -> dict:
    """
    두 화자 간의 임상 항목 기반 유사도 계산

    Returns:
        dict: 태스크별 유사도 및 전체 유사도
    """
    if task_columns is None:
        # 태스크별 컬럼 정의 (값 컬럼만, _agreement 및 _n 제외)
        def is_value_col(col: str) -> bool:
            return not col.endswith('_agreement') and not col.endswith('_n')

        task_columns = {
            'mpt': [col for col in clinical_df.columns if col.startswith('MPT_') and is_value_col(col)],
            'ddk': [col for col in clinical_df.columns if col.startswith('DDK_') and is_value_col(col)],
            'paragraph': [col for col in clinical_df.columns if col.startswith('문단읽기_') and is_value_col(col)],
            'word': [col for col in clinical_df.columns if col.startswith('단어읽기_') and is_value_col(col)]
        }

    # 화자 데이터 가져오기
    row1 = clinical_df[clinical_df['ID'] == speaker1]
    row2 = clinical_df[clinical_df['ID'] == speaker2]

    if len(row1) == 0 or len(row2) == 0:
        return None

    row1 = row1.iloc[0]
    row2 = row2.iloc[0]

    similarities = {}
    all_diffs = []

    for task_name, columns in task_columns.items():
        valid_cols = [c for c in columns if c in clinical_df.columns]
        if valid_cols:
            vec1 = row1[valid_cols].values.astype(float)
            vec2 = row2[valid_cols].values.astype(float)

            # NaN 처리
            mask = ~(np.isnan(vec1) | np.isnan(vec2))
            if mask.sum() > 0:
                vec1_valid = vec1[mask]
                vec2_valid = vec2[mask]

                # 코사인 유사도 또는 유클리드 거리 기반 유사도
                diff = np.abs(vec1_valid - vec2_valid).mean()
                similarity = 1.0 / (1.0 + diff)  # 거리 -> 유사도 변환
                similarities[task_name] = similarity
                all_diffs.extend(np.abs(vec1_valid - vec2_valid).tolist())

    if all_diffs:
        overall_diff = np.mean(all_diffs)
        similarities['overall'] = 1.0 / (1.0 + overall_diff)

    return similarities


class ClinicalFeaturesLoader:
    """임상 평가 점수 CSV 파일에서 특징을 로드하는 클래스"""

    # 태스크별 임상 피쳐 매핑
    TASK_FEATURES = {
        'mpt': [
            'MPT_음량 변동', 'MPT_소리 선명도', 'MPT_목소리 떨림', 'MPT_소리 높낮이',
            'MPT_소리 크기', 'MPT_일정한 소리 크기', 'MPT_발성 시간', 'MPT_일정한 소리 높낮이'
        ],
        'ddk': [
            'DDK_반복 횟수', 'DDK_반복 규칙성', 'DDK_반복 길이', 'DDK_음절 쉼 횟수',
            'DDK_음절 쉼 시간', 'DDK_일정한 음절 쉼 시간', 'DDK_자음 정확도', 'DDK_모음 정확도'
        ],
        'paragraph': [
            '문단읽기_소리 높낮이', '문단읽기_소리 크기', '문단읽기_일정한 소리 크기',
            '문단읽기_목소리 떨림', '문단읽기_음량 변동', '문단읽기_소리 선명도',
            '문단읽기_일정한 소리 높낮이', '문단읽기_말 속도', '문단읽기_발음 속도',
            '문단읽기_부적절한 쉼', '문단읽기_쉼 횟수', '문단읽기_쉼 길이', '문단읽기_발음 정확도'
        ],
        'word': [
            '단어읽기_자음 정확도', '단어읽기_모음 정확도'
        ]
    }

    # 메타데이터 컬럼
    METADATA_COLS = ['ID', 'evaluator', 'severity']

    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.df = None
        self.feature_cols = None
        self._load()

    def _load(self):
        """CSV 파일 로드 및 특징 컬럼 식별"""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"임상 평가 CSV 파일을 찾을 수 없습니다: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)

        # 특징 컬럼 식별 (메타데이터 및 agreement/n 컬럼 제외)
        self.feature_cols = [
            col for col in self.df.columns
            if col not in self.METADATA_COLS
            and not col.endswith('_agreement')
            and not col.endswith('_n')
        ]

    def get_features(self, speaker_id, task_group=None):
        """화자별 임상 피쳐 반환"""
        row = self.df[self.df['ID'] == speaker_id]
        if len(row) == 0:
            return None

        if task_group and task_group in self.TASK_FEATURES:
            cols = self.TASK_FEATURES[task_group]
        else:
            cols = self.feature_cols

        features = row[cols].values[0]
        return features.astype(np.float32)

    def get_features_dict(self, speaker_ids, task_group=None):
        """여러 화자의 임상 피쳐를 딕셔너리로 반환"""
        result = {}
        for speaker_id in speaker_ids:
            features = self.get_features(speaker_id, task_group)
            if features is not None:
                result[speaker_id] = features
        return result

    @property
    def n_features(self):
        """전체 임상 피쳐 수"""
        return len(self.feature_cols)

    def get_task_n_features(self, task_group):
        """태스크별 임상 피쳐 수"""
        if task_group in self.TASK_FEATURES:
            return len(self.TASK_FEATURES[task_group])
        return self.n_features


def compute_retrieval_distances(embeddings, clinical_features, k_values=[3, 5]):
    """
    검색 기반 거리 통계 계산: 각 쿼리의 Top-K 검색 결과와의 거리 평균
    (동일 집합 내에서 검색 - 자기 자신 제외)

    Args:
        embeddings: (N, D) 임베딩 행렬
        clinical_features: (N, F) 임상 피쳐 행렬 또는 리스트
        k_values: Top-K 값 리스트

    Returns:
        dict: Top-K별 임베딩 거리 및 임상 피쳐 MAE (항목별 절대 차이 평균)
    """
    from scipy.spatial.distance import cdist

    if clinical_features is None or len(clinical_features) < 3:
        return {f'retrieval_emb_dist@{k}': 0.0 for k in k_values} | \
               {f'retrieval_clinical_mae@{k}': 0.0 for k in k_values}

    # 유효한 임상 피쳐만 필터링
    valid_mask = []
    for c in clinical_features:
        if c is None:
            valid_mask.append(False)
        elif isinstance(c, np.ndarray):
            valid_mask.append(not np.isnan(c).all())
        else:
            valid_mask.append(True)

    if sum(valid_mask) < 3:
        return {f'retrieval_emb_dist@{k}': 0.0 for k in k_values} | \
               {f'retrieval_clinical_mae@{k}': 0.0 for k in k_values}

    valid_embeddings = embeddings[valid_mask]
    valid_clinical = np.stack([c for c, v in zip(clinical_features, valid_mask) if v])

    # NaN 값을 평균으로 대체
    col_means = np.nanmean(valid_clinical, axis=0)
    for i in range(valid_clinical.shape[1]):
        mask = np.isnan(valid_clinical[:, i])
        valid_clinical[mask, i] = col_means[i]

    n_samples = len(valid_embeddings)
    n_features = valid_clinical.shape[1]

    # 전체 거리 행렬 계산 (N x N)
    emb_dist_matrix = cdist(valid_embeddings, valid_embeddings, metric='cosine')
    # MAE: cityblock(L1) / 피쳐 수 = 항목별 절대 차이의 평균
    clinical_mae_matrix = cdist(valid_clinical, valid_clinical, metric='cityblock') / n_features

    # 자기 자신과의 거리를 무한대로 설정 (검색에서 제외)
    np.fill_diagonal(emb_dist_matrix, np.inf)

    results = {}

    for k in k_values:
        if k >= n_samples:
            k_actual = n_samples - 1
        else:
            k_actual = k

        emb_dists_topk = []
        clinical_mae_topk = []

        for i in range(n_samples):
            # 임베딩 거리 기준 Top-K 인덱스
            topk_indices = np.argsort(emb_dist_matrix[i])[:k_actual]

            # Top-K와의 임베딩 거리
            emb_dists_topk.extend(emb_dist_matrix[i, topk_indices])

            # Top-K와의 임상 피쳐 MAE
            clinical_mae_topk.extend(clinical_mae_matrix[i, topk_indices])

        results[f'retrieval_emb_dist@{k}'] = float(np.mean(emb_dists_topk))
        results[f'retrieval_clinical_mae@{k}'] = float(np.mean(clinical_mae_topk))

    return results


def compute_retrieval_distances_with_corpus(
    query_embeddings, query_clinical, query_ids,
    corpus_embeddings, corpus_clinical, corpus_ids,
    query_severities=None, corpus_severities=None,
    k_values=[3, 5]
):
    """
    전체 코퍼스에서 검색하는 거리 통계 및 Precision@K, Recall@K 계산 (학술적으로 올바른 방법)

    Args:
        query_embeddings: (Q, D) 쿼리 임베딩 행렬
        query_clinical: 쿼리 임상 피쳐 리스트
        query_ids: 쿼리 화자 ID 리스트
        corpus_embeddings: (C, D) 코퍼스 임베딩 행렬
        corpus_clinical: 코퍼스 임상 피쳐 리스트
        corpus_ids: 코퍼스 화자 ID 리스트
        query_severities: 쿼리 심각도 딕셔너리 {speaker_id: severity}
        corpus_severities: 코퍼스 심각도 딕셔너리 {speaker_id: severity}
        k_values: Top-K 값 리스트

    Returns:
        dict: Top-K별 임베딩 거리, 임상 피쳐 MAE, Precision@K, Recall@K
    """
    from scipy.spatial.distance import cdist

    empty_results = {f'retrieval_emb_dist@{k}': 0.0 for k in k_values}
    empty_results.update({f'retrieval_clinical_mae@{k}': 0.0 for k in k_values})
    empty_results.update({f'precision@{k}': 0.0 for k in k_values})
    empty_results.update({f'recall@{k}': 0.0 for k in k_values})

    if len(query_embeddings) < 1 or len(corpus_embeddings) < 3:
        return empty_results

    # 유효한 쿼리 필터링
    valid_query_mask = []
    for c in query_clinical:
        if c is None:
            valid_query_mask.append(False)
        elif isinstance(c, np.ndarray):
            valid_query_mask.append(not np.isnan(c).all())
        else:
            valid_query_mask.append(True)

    # 유효한 코퍼스 필터링
    valid_corpus_mask = []
    for c in corpus_clinical:
        if c is None:
            valid_corpus_mask.append(False)
        elif isinstance(c, np.ndarray):
            valid_corpus_mask.append(not np.isnan(c).all())
        else:
            valid_corpus_mask.append(True)

    if sum(valid_query_mask) < 1 or sum(valid_corpus_mask) < 3:
        return empty_results

    # 유효한 데이터만 추출
    valid_query_emb = query_embeddings[valid_query_mask]
    valid_query_clinical = np.stack([c for c, v in zip(query_clinical, valid_query_mask) if v])
    valid_query_ids = [sid for sid, v in zip(query_ids, valid_query_mask) if v]

    valid_corpus_emb = corpus_embeddings[valid_corpus_mask]
    valid_corpus_clinical = np.stack([c for c, v in zip(corpus_clinical, valid_corpus_mask) if v])
    valid_corpus_ids = [sid for sid, v in zip(corpus_ids, valid_corpus_mask) if v]

    # NaN 값을 평균으로 대체
    query_col_means = np.nanmean(valid_query_clinical, axis=0)
    for i in range(valid_query_clinical.shape[1]):
        mask = np.isnan(valid_query_clinical[:, i])
        valid_query_clinical[mask, i] = query_col_means[i]

    corpus_col_means = np.nanmean(valid_corpus_clinical, axis=0)
    for i in range(valid_corpus_clinical.shape[1]):
        mask = np.isnan(valid_corpus_clinical[:, i])
        valid_corpus_clinical[mask, i] = corpus_col_means[i]

    n_queries = len(valid_query_emb)
    n_corpus = len(valid_corpus_emb)
    n_features = valid_corpus_clinical.shape[1]

    # 쿼리 vs 코퍼스 거리 행렬 계산 (Q x C)
    emb_dist_matrix = cdist(valid_query_emb, valid_corpus_emb, metric='cosine')
    clinical_mae_matrix = cdist(valid_query_clinical, valid_corpus_clinical, metric='cityblock') / n_features

    # 자기 자신 제외를 위한 마스크 생성
    # 쿼리 ID가 코퍼스에 있는 경우 해당 위치를 무한대로 설정
    corpus_id_to_idx = {sid: idx for idx, sid in enumerate(valid_corpus_ids)}
    for q_idx, q_id in enumerate(valid_query_ids):
        if q_id in corpus_id_to_idx:
            c_idx = corpus_id_to_idx[q_id]
            emb_dist_matrix[q_idx, c_idx] = np.inf

    results = {}

    # 코퍼스 내 심각도별 개수 미리 계산 (Recall 계산용)
    corpus_severity_counts = {}
    if corpus_severities is not None:
        for cid in valid_corpus_ids:
            sev = corpus_severities.get(cid)
            if sev is not None:
                corpus_severity_counts[sev] = corpus_severity_counts.get(sev, 0) + 1

    for k in k_values:
        k_actual = min(k, n_corpus - 1)  # 자기 자신 제외 고려

        emb_dists_topk = []
        clinical_mae_topk = []
        precision_scores = []
        recall_scores = []

        for i in range(n_queries):
            # 임베딩 거리 기준 Top-K 인덱스
            topk_indices = np.argsort(emb_dist_matrix[i])[:k_actual]

            # Top-K와의 임베딩 거리
            emb_dists_topk.extend(emb_dist_matrix[i, topk_indices])

            # Top-K와의 임상 피쳐 MAE
            clinical_mae_topk.extend(clinical_mae_matrix[i, topk_indices])

            # Precision@K, Recall@K (동일 심각도) 계산
            if query_severities is not None and corpus_severities is not None:
                query_id = valid_query_ids[i]
                query_sev = query_severities.get(query_id)
                if query_sev is not None:
                    same_severity_count = 0
                    for idx in topk_indices:
                        corpus_id = valid_corpus_ids[idx]
                        corpus_sev = corpus_severities.get(corpus_id)
                        if corpus_sev == query_sev:
                            same_severity_count += 1

                    # Precision@K = 검색된 관련 문서 / K
                    precision_scores.append(same_severity_count / k_actual if k_actual > 0 else 0.0)

                    # Recall@K = 검색된 관련 문서 / 전체 관련 문서 (자기 자신 제외)
                    total_relevant = corpus_severity_counts.get(query_sev, 0)
                    # 자기 자신이 코퍼스에 포함된 경우 1 빼기
                    if query_id in corpus_id_to_idx:
                        total_relevant = max(0, total_relevant - 1)
                    recall_scores.append(same_severity_count / total_relevant if total_relevant > 0 else 0.0)

        results[f'retrieval_emb_dist@{k}'] = float(np.mean(emb_dists_topk)) if emb_dists_topk else 0.0
        results[f'retrieval_clinical_mae@{k}'] = float(np.mean(clinical_mae_topk)) if clinical_mae_topk else 0.0
        results[f'precision@{k}'] = float(np.mean(precision_scores)) if precision_scores else 0.0
        results[f'recall@{k}'] = float(np.mean(recall_scores)) if recall_scores else 0.0

    return results


def extract_embeddings(model, dataloader, device='cuda'):
    """모델에서 임베딩 추출"""
    model.eval()
    model.to(device)

    embeddings_dict = {}
    severities_dict = {}

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, severities, speaker_ids = batch

            # 패딩 처리
            paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=device)
            word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=device)

            # Paragraph 패딩
            max_paragraph_segments = max(paragraph_lengths).item()
            max_audio_len_paragraph = max(seg.size(0) for segs in paragraph_audios_list for seg in segs)
            padded_paragraph = []

            for segs in paragraph_audios_list:
                padded_segs_list = []
                for seg in segs:
                    if seg.size(0) < max_audio_len_paragraph:
                        pad_len = max_audio_len_paragraph - seg.size(0)
                        seg = torch.cat([seg, torch.zeros(pad_len, device=seg.device)])
                    padded_segs_list.append(seg)

                if len(segs) < max_paragraph_segments:
                    padding_count = max_paragraph_segments - len(segs)
                    device_seg = segs[0].device if len(segs) > 0 else 'cpu'
                    zero_seg = torch.zeros(max_audio_len_paragraph, device=device_seg)
                    padded_segs_list.extend([zero_seg] * padding_count)

                padded_paragraph.append(torch.stack(padded_segs_list))

            padded_paragraph = torch.stack(padded_paragraph).to(device)

            # Word 패딩
            max_word_windows = max(word_lengths).item()
            max_audio_len_word = max(win.size(0) for wins in word_audios_list for win in wins)
            padded_word = []

            for wins in word_audios_list:
                padded_wins_list = []
                for win in wins:
                    if win.size(0) < max_audio_len_word:
                        pad_len = max_audio_len_word - win.size(0)
                        win = torch.cat([win, torch.zeros(pad_len, device=win.device)])
                    padded_wins_list.append(win)

                if len(wins) < max_word_windows:
                    padding_count = max_word_windows - len(wins)
                    device_win = wins[0].device if len(wins) > 0 else 'cpu'
                    zero_win = torch.zeros(max_audio_len_word, device=device_win)
                    padded_wins_list.extend([zero_win] * padding_count)

                padded_word.append(torch.stack(padded_wins_list))

            padded_word = torch.stack(padded_word).to(device)

            # DDK 패딩
            max_audio_len_ddk = max(audio.size(0) for ddk in ddk_audios for audio in ddk)
            ddk_audios_batch = []
            for ddk in ddk_audios:
                padded_ddk_list = []
                for audio in ddk:
                    if audio.size(0) < max_audio_len_ddk:
                        pad_len = max_audio_len_ddk - audio.size(0)
                        audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                    padded_ddk_list.append(audio)
                ddk_audios_batch.append(torch.stack(padded_ddk_list))
            ddk_audios_batch = torch.stack(ddk_audios_batch).to(device)

            # MPT 패딩
            max_audio_len_mpt = max(audio.size(0) for mpt in mpt_audios for audio in mpt)
            mpt_audios_batch = []
            for mpt in mpt_audios:
                padded_mpt_list = []
                for audio in mpt:
                    if audio.size(0) < max_audio_len_mpt:
                        pad_len = max_audio_len_mpt - audio.size(0)
                        audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                    padded_mpt_list.append(audio)
                mpt_audios_batch.append(torch.stack(padded_mpt_list))
            mpt_audios_batch = torch.stack(mpt_audios_batch).to(device)

            # Forward pass
            _, task_embeddings = model(
                padded_paragraph, paragraph_lengths,
                padded_word, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                return_embeddings=True
            )

            # 결과 저장
            batch_size = len(speaker_ids)
            for i in range(batch_size):
                speaker_id = speaker_ids[i]
                embeddings_dict[speaker_id] = {
                    task_name: emb[i].cpu()
                    for task_name, emb in task_embeddings.items()
                }
                severities_dict[speaker_id] = severities[i].item()

            if (batch_idx + 1) % 10 == 0:
                print(f"  처리 중: {batch_idx + 1} 배치 완료")

    return embeddings_dict, severities_dict


def evaluate_retrieval(index_db: EmbeddingDatabase, query_embeddings: dict,
                       query_severities: dict, clinical_df: pd.DataFrame,
                       top_k_list=[1, 3, 5, 10]):
    """검색 성능 평가"""
    # 태스크 이름 매핑 (임베딩 태스크명 -> 임상 태스크명)
    task_mapping = {
        'ddk': 'ddk',
        'mpt': 'mpt',
        'paragraph': 'paragraph',
        'word': 'word'
    }

    results = {
        'spearman_overall': [],
        'spearman_by_task': {task: [] for task in task_mapping.keys()},
        'precision_at_k': {k: [] for k in top_k_list},
        'precision_same_severity_at_k': {k: [] for k in top_k_list},
        'precision_same_severity_by_task': {task: {k: [] for k in top_k_list} for task in task_mapping.keys()}
    }

    query_speaker_ids = list(query_embeddings.keys())

    for query_id in query_speaker_ids:
        query_embs = query_embeddings[query_id]

        # 검색 수행
        retrieved_ids, similarities, task_sims = index_db.search(
            query_embs, top_k=max(top_k_list)
        )

        # 임상 유사도 계산 (전체 및 태스크별)
        clinical_sims_overall = []
        embedding_sims_overall = []
        clinical_sims_by_task = {task: [] for task in task_mapping.keys()}
        embedding_sims_by_task = {task: [] for task in task_mapping.keys()}

        for idx, retrieved_id in enumerate(retrieved_ids):
            clin_sim = compute_clinical_similarity(clinical_df, query_id, retrieved_id)
            if clin_sim:
                # 전체 유사도
                if 'overall' in clin_sim:
                    clinical_sims_overall.append(clin_sim['overall'])
                    embedding_sims_overall.append(similarities[idx])

                # 태스크별 유사도
                for emb_task, clin_task in task_mapping.items():
                    if clin_task in clin_sim and emb_task in task_sims:
                        clinical_sims_by_task[emb_task].append(clin_sim[clin_task])
                        embedding_sims_by_task[emb_task].append(task_sims[emb_task][idx])

        # 전체 Spearman 상관계수
        if len(clinical_sims_overall) >= 3:
            corr, _ = spearmanr(embedding_sims_overall, clinical_sims_overall)
            if not np.isnan(corr):
                results['spearman_overall'].append(corr)

        # 태스크별 Spearman 상관계수
        for task in task_mapping.keys():
            if len(clinical_sims_by_task[task]) >= 3:
                corr, _ = spearmanr(embedding_sims_by_task[task], clinical_sims_by_task[task])
                if not np.isnan(corr):
                    results['spearman_by_task'][task].append(corr)

        # Precision@K (심각도 기반) - 쿼리 심각도는 query_severities에서 조회
        query_severity = query_severities.get(query_id)
        if query_severity is not None:
            for k in top_k_list:
                top_k_ids = retrieved_ids[:k]
                same_severity = sum(1 for rid in top_k_ids
                                   if index_db.severities.get(rid) == query_severity)
                results['precision_same_severity_at_k'][k].append(same_severity / k)

            # 태스크별 Precision@K (각 태스크 임베딩만으로 검색할 때)
            for task in task_mapping.keys():
                if task in query_embs:
                    # 태스크별 개별 검색
                    task_retrieved_ids, task_sims, _ = index_db.search(
                        {task: query_embs[task]}, top_k=max(top_k_list)
                    )
                    for k in top_k_list:
                        top_k_ids = task_retrieved_ids[:k]
                        same_severity = sum(1 for rid in top_k_ids
                                           if index_db.severities.get(rid) == query_severity)
                        results['precision_same_severity_by_task'][task][k].append(same_severity / k)

    # 평균 계산
    final_results = {
        'spearman_overall': np.mean(results['spearman_overall']) if results['spearman_overall'] else 0.0,
        'spearman_std': np.std(results['spearman_overall']) if results['spearman_overall'] else 0.0,
    }

    # 태스크별 상관계수 평균
    final_results['spearman_by_task'] = {}
    for task in task_mapping.keys():
        values = results['spearman_by_task'][task]
        final_results['spearman_by_task'][task] = {
            'mean': np.mean(values) if values else 0.0,
            'std': np.std(values) if values else 0.0,
            'n': len(values)
        }

    for k in top_k_list:
        values = results['precision_same_severity_at_k'][k]
        final_results[f'precision_same_severity@{k}'] = np.mean(values) if values else 0.0

    # 태스크별 Precision@K 평균
    final_results['precision_same_severity_by_task'] = {}
    for task in task_mapping.keys():
        final_results['precision_same_severity_by_task'][task] = {}
        for k in top_k_list:
            values = results['precision_same_severity_by_task'][task][k]
            final_results['precision_same_severity_by_task'][task][f'P@{k}'] = np.mean(values) if values else 0.0

    return final_results


def main():
    parser = argparse.ArgumentParser(description='검색 성능 테스트')
    parser.add_argument('--ckpt_path', type=str, required=True,
                        help='학습된 모델 체크포인트 경로')
    parser.add_argument('--clinical_csv', type=str,
                        default='data/processed/clinical_items_consensus_median_labeled.csv',
                        help='임상 항목 CSV 파일 경로')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--max_paragraph_segments', type=int, default=10)
    parser.add_argument('--max_word_windows', type=int, default=10)
    parser.add_argument('--output_dir', type=str, default='evaluation_results')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--use_cache', action='store_true',
                        help='임베딩 캐시 사용 (재실행 시 속도 향상)')

    args = parser.parse_args()

    print("=" * 60)
    print("Multi-Task Retrieval Model 검색 성능 테스트")
    print("=" * 60)

    # 1. 임상 데이터 로드
    print("\n1. 임상 항목 데이터 로드...")
    clinical_df = load_clinical_items(args.clinical_csv)
    clinical_speakers = set(clinical_df['ID'].tolist())
    print(f"   임상 데이터 화자 수: {len(clinical_speakers)}")

    # 2. 화자 split 정보 로드
    print("\n2. 화자 split 정보 로드...")
    speaker_to_split = get_speaker_split_mapping(AUDIO_DATA_HOME)

    # Train ∩ Clinical, Valid ∩ Clinical, Test ∩ Clinical 분리
    train_clinical = [s for s in clinical_speakers if speaker_to_split.get(s) == 'train']
    valid_clinical_speakers = [s for s in clinical_speakers if speaker_to_split.get(s) == 'valid']
    test_clinical = [s for s in clinical_speakers if speaker_to_split.get(s) == 'test']

    print(f"   Train ∩ Clinical: {len(train_clinical)}명 (검색 인덱스)")
    print(f"   Valid ∩ Clinical: {len(valid_clinical_speakers)}명")
    print(f"   Test ∩ Clinical: {len(test_clinical)}명 (검색 쿼리)")

    # 3. 모델 로드
    print("\n3. 모델 로드...")

    # args 객체 생성 (argparse.Namespace 사용)
    model_args = argparse.Namespace(
        n_classes=3,
        lr=1e-4,
        batch_size=args.batch_size,
        max_paragraph_segments=args.max_paragraph_segments,
        max_word_windows=args.max_word_windows,
        contrastive_weight=0.5,
        classification_weight=0.5,
        temperature=0.07,
        freeze_encoder=True
    )

    model = MultiTaskRetrievalModel.load_from_checkpoint(
        args.ckpt_path,
        args=model_args,
        map_location=args.device,
        strict=False  # class_weights 등 추가 키 무시
    )
    model.to(args.device)
    model.eval()
    print(f"   체크포인트 로드 완료: {args.ckpt_path}")

    # 4. 데이터셋 로드 및 임베딩 추출
    print("\n4. 데이터셋 로드 및 임베딩 추출...")

    # 캐시 경로 설정
    cache_key = get_cache_key(args.ckpt_path, AUDIO_DATA_HOME)
    cache_path = CACHE_DIR / cache_key

    # 캐시 사용 시도
    cached_data = None
    if args.use_cache:
        cached_data = load_embeddings_cache(cache_path)

    if cached_data is not None and 'valid_embeddings' in cached_data:
        # 캐시에서 로드 (valid 포함)
        train_embeddings = cached_data['train_embeddings']
        train_severities = cached_data['train_severities']
        valid_embeddings = cached_data['valid_embeddings']
        valid_severities = cached_data['valid_severities']
        test_embeddings = cached_data['test_embeddings']
        test_severities = cached_data['test_severities']
        print(f"   캐시에서 임베딩 로드 완료: Train {len(train_embeddings)}명, Valid {len(valid_embeddings)}명, Test {len(test_embeddings)}명")
    else:
        # 경로 설정
        paragraph_windows_base = os.path.join(AUDIO_DATA_HOME, "split/006_windows")
        word_segments_base = os.path.join(AUDIO_DATA_HOME, "split/009_windows")
        complete_files_base = os.path.join(AUDIO_DATA_HOME, "split/complete_files")
        metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

        # Train 데이터셋 (인덱스용)
        print("   Train 데이터셋 로드 및 임베딩 추출...")
        train_dataset = MultiTaskAllTasksDataset(
            os.path.join(paragraph_windows_base, "train_006_windows_complete.json"),
            os.path.join(word_segments_base, "train_009_windows_complete.json"),
            os.path.join(complete_files_base, "train_complete_files_v1.9.2.json"),
            metadata_path, AUDIO_DATA_HOME,
            max_paragraph_segments=args.max_paragraph_segments,
            max_word_windows=args.max_word_windows
        )

        def collate_fn(batch):
            paragraph_audios_list = [item[0] for item in batch]
            word_audios_list = [item[1] for item in batch]
            ddk_audios = [item[2] for item in batch]
            mpt_audios = [item[3] for item in batch]
            severities = torch.tensor([item[4] for item in batch], dtype=torch.long)
            speaker_ids = [item[5] for item in batch]
            return paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, severities, speaker_ids

        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn
        )

        train_embeddings, train_severities = extract_embeddings(model, train_loader, args.device)
        print(f"   Train 임베딩 추출 완료: {len(train_embeddings)}명")

        # Test 데이터셋 (쿼리용)
        print("   Test 데이터셋 로드 및 임베딩 추출...")
        test_dataset = MultiTaskAllTasksDataset(
            os.path.join(paragraph_windows_base, "test_006_windows_complete.json"),
            os.path.join(word_segments_base, "test_009_windows_complete.json"),
            os.path.join(complete_files_base, "test_complete_files_v1.9.2.json"),
            metadata_path, AUDIO_DATA_HOME,
            max_paragraph_segments=args.max_paragraph_segments,
            max_word_windows=args.max_word_windows
        )

        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn
        )

        test_embeddings, test_severities = extract_embeddings(model, test_loader, args.device)
        print(f"   Test 임베딩 추출 완료: {len(test_embeddings)}명")

        # Valid 데이터셋
        print("   Valid 데이터셋 로드 및 임베딩 추출...")
        valid_dataset = MultiTaskAllTasksDataset(
            os.path.join(paragraph_windows_base, "valid_006_windows_complete.json"),
            os.path.join(word_segments_base, "valid_009_windows_complete.json"),
            os.path.join(complete_files_base, "valid_complete_files_v1.9.2.json"),
            metadata_path, AUDIO_DATA_HOME,
            max_paragraph_segments=args.max_paragraph_segments,
            max_word_windows=args.max_word_windows
        )

        valid_loader = DataLoader(
            valid_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=4, collate_fn=collate_fn
        )

        valid_embeddings, valid_severities = extract_embeddings(model, valid_loader, args.device)
        print(f"   Valid 임베딩 추출 완료: {len(valid_embeddings)}명")

        # 캐시 저장
        if args.use_cache:
            cache_data = {
                'train_embeddings': train_embeddings,
                'train_severities': train_severities,
                'valid_embeddings': valid_embeddings,
                'valid_severities': valid_severities,
                'test_embeddings': test_embeddings,
                'test_severities': test_severities
            }
            save_embeddings_cache(cache_data, cache_path)

    # 5. 검색 데이터베이스 구축 (Train ∩ Clinical만 사용)
    print("\n5. 검색 데이터베이스 구축 (Train ∩ Clinical)...")

    index_db = EmbeddingDatabase()
    for speaker_id in train_clinical:
        if speaker_id in train_embeddings:
            index_db.add_embedding(
                speaker_id,
                train_embeddings[speaker_id],
                train_severities.get(speaker_id)
            )

    index_db.build_index()
    print(f"   인덱스 구축 완료: {len(index_db)}명")

    # 6. 검색 쿼리 준비 (Test ∩ Clinical)
    print("\n6. 검색 쿼리 준비 (Test ∩ Clinical)...")
    query_embeddings = {
        speaker_id: test_embeddings[speaker_id]
        for speaker_id in test_clinical
        if speaker_id in test_embeddings
    }
    print(f"   쿼리 준비 완료: {len(query_embeddings)}명")

    # 7. 검색 성능 평가
    print("\n7. 검색 성능 평가...")
    results = evaluate_retrieval(
        index_db, query_embeddings, test_severities, clinical_df,
        top_k_list=[1, 3, 5, 10]
    )

    # 8. 결과 출력
    print("\n" + "=" * 60)
    print("검색 성능 결과")
    print("=" * 60)
    print(f"\nSpearman 상관계수 (임베딩 유사도 vs 임상 유사도):")
    print(f"  Overall: {results['spearman_overall']:.4f} (±{results['spearman_std']:.4f})")

    # 태스크별 상관계수 출력
    if 'spearman_by_task' in results:
        print(f"\n  태스크별 상관계수:")
        task_labels = {'ddk': 'DDK', 'mpt': 'MPT', 'paragraph': '문단읽기', 'word': '단어읽기'}
        for task, stats in results['spearman_by_task'].items():
            label = task_labels.get(task, task)
            if stats['n'] > 0:
                print(f"    {label:8s}: {stats['mean']:.4f} (±{stats['std']:.4f}, n={stats['n']})")
            else:
                print(f"    {label:8s}: N/A (데이터 부족)")

    print(f"\nPrecision@K (동일 심각도 검색):")
    for k in [1, 3, 5, 10]:
        key = f'precision_same_severity@{k}'
        if key in results:
            print(f"  P@{k}: {results[key]:.4f}")

    # 태스크별 Precision@K 출력
    if 'precision_same_severity_by_task' in results:
        print(f"\n  태스크별 Precision@K (동일 심각도):")
        task_labels = {'ddk': 'DDK', 'mpt': 'MPT', 'paragraph': '문단읽기', 'word': '단어읽기'}
        print(f"    {'태스크':8s}  {'P@1':>8} {'P@3':>8} {'P@5':>8} {'P@10':>8}")
        print(f"    {'-'*44}")
        for task, prec_dict in results['precision_same_severity_by_task'].items():
            label = task_labels.get(task, task)
            p1 = prec_dict.get('P@1', 0.0)
            p3 = prec_dict.get('P@3', 0.0)
            p5 = prec_dict.get('P@5', 0.0)
            p10 = prec_dict.get('P@10', 0.0)
            print(f"    {label:8s}  {p1:>8.4f} {p3:>8.4f} {p5:>8.4f} {p10:>8.4f}")

    # 8-1. 검색 거리 통계 (태스크별, Split별) - 전체 코퍼스에서 검색
    print("\n" + "=" * 60)
    print("검색 거리 통계 (Top-K 검색 결과의 MAE)")
    print("=" * 60)
    print("* 검색 방식: 각 Split의 쿼리가 전체 코퍼스에서 검색 (자기 자신 제외)")

    # 임상 피쳐 로더 초기화
    clinical_loader = ClinicalFeaturesLoader(args.clinical_csv)

    task_labels = {'ddk': 'DDK', 'mpt': 'MPT', 'paragraph': 'PARAGRAPH', 'word': 'WORD'}
    tasks = ['paragraph', 'word', 'ddk', 'mpt']

    # 각 Split별 화자 ID 목록
    train_speaker_ids = [sid for sid in train_clinical if sid in train_embeddings]
    valid_speaker_ids = [sid for sid in valid_clinical_speakers if sid in valid_embeddings]
    test_speaker_ids = [sid for sid in test_clinical if sid in test_embeddings]

    # 전체 코퍼스 화자 ID (Train + Valid + Test)
    all_speaker_ids = train_speaker_ids + valid_speaker_ids + test_speaker_ids
    print(f"* 전체 코퍼스: {len(all_speaker_ids)}명 (Train {len(train_speaker_ids)} + Valid {len(valid_speaker_ids)} + Test {len(test_speaker_ids)})")

    # 전체 임베딩 딕셔너리 통합
    all_embeddings = {}
    all_embeddings.update(train_embeddings)
    all_embeddings.update(valid_embeddings)
    all_embeddings.update(test_embeddings)

    # 전체 심각도 딕셔너리 통합
    all_severities = {}
    all_severities.update(train_severities)
    all_severities.update(valid_severities)
    all_severities.update(test_severities)

    # Train 코퍼스 크기 계산
    n_train_corpus = len(train_speaker_ids)

    for task in tasks:
        print(f"\n  [{task_labels[task]}]")
        print(f"  {'Split':<8} {'쿼리':>5} {'코퍼스':>5} | {'Emb@3':>8} {'MAE@3':>8} {'P@3':>6} | {'Emb@5':>8} {'MAE@5':>8} {'P@5':>6}")
        print(f"  {'-'*90}")

        # Train 코퍼스 임베딩 및 임상 피쳐 구축 (코퍼스는 Train만 사용)
        corpus_emb_list = []
        corpus_clinical_list = []
        corpus_ids = []
        for sid in train_speaker_ids:
            if task in train_embeddings[sid]:
                corpus_emb_list.append(train_embeddings[sid][task].numpy())
                corpus_clinical_list.append(clinical_loader.get_features(sid, task))
                corpus_ids.append(sid)

        if len(corpus_emb_list) < 3:
            print(f"  코퍼스 데이터 부족 (태스크: {task})")
            continue

        corpus_emb_array = np.stack(corpus_emb_list)

        # Train 쿼리 → 전체 코퍼스 검색
        if len(train_speaker_ids) >= 1:
            query_emb_list = [train_embeddings[sid][task].numpy() for sid in train_speaker_ids if task in train_embeddings[sid]]
            query_clinical_list = [clinical_loader.get_features(sid, task) for sid in train_speaker_ids if task in train_embeddings[sid]]
            query_ids = [sid for sid in train_speaker_ids if task in train_embeddings[sid]]

            if len(query_emb_list) >= 1:
                query_emb_array = np.stack(query_emb_list)
                train_retrieval = compute_retrieval_distances_with_corpus(
                    query_emb_array, query_clinical_list, query_ids,
                    corpus_emb_array, corpus_clinical_list, corpus_ids,
                    query_severities=train_severities, corpus_severities=train_severities,
                    k_values=[3, 5]
                )
                print(f"  {'TRAIN':<8} {len(query_ids):>5} {len(corpus_ids):>5} | "
                      f"{train_retrieval['retrieval_emb_dist@3']:>8.4f} {train_retrieval['retrieval_clinical_mae@3']:>8.4f} {train_retrieval['precision@3']:>6.3f} | "
                      f"{train_retrieval['retrieval_emb_dist@5']:>8.4f} {train_retrieval['retrieval_clinical_mae@5']:>8.4f} {train_retrieval['precision@5']:>6.3f}")
            else:
                print(f"  {'TRAIN':<8} {0:>5} {len(corpus_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
        else:
            print(f"  {'TRAIN':<8} {0:>5} {len(corpus_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")

        # Valid 쿼리 → 전체 코퍼스 검색
        if len(valid_speaker_ids) >= 1:
            query_emb_list = [valid_embeddings[sid][task].numpy() for sid in valid_speaker_ids if task in valid_embeddings[sid]]
            query_clinical_list = [clinical_loader.get_features(sid, task) for sid in valid_speaker_ids if task in valid_embeddings[sid]]
            query_ids = [sid for sid in valid_speaker_ids if task in valid_embeddings[sid]]

            if len(query_emb_list) >= 1:
                query_emb_array = np.stack(query_emb_list)
                valid_retrieval = compute_retrieval_distances_with_corpus(
                    query_emb_array, query_clinical_list, query_ids,
                    corpus_emb_array, corpus_clinical_list, corpus_ids,
                    query_severities=valid_severities, corpus_severities=train_severities,
                    k_values=[3, 5]
                )
                print(f"  {'VALID':<8} {len(query_ids):>5} {len(corpus_ids):>5} | "
                      f"{valid_retrieval['retrieval_emb_dist@3']:>8.4f} {valid_retrieval['retrieval_clinical_mae@3']:>8.4f} {valid_retrieval['precision@3']:>6.3f} | "
                      f"{valid_retrieval['retrieval_emb_dist@5']:>8.4f} {valid_retrieval['retrieval_clinical_mae@5']:>8.4f} {valid_retrieval['precision@5']:>6.3f}")
            else:
                print(f"  {'VALID':<8} {0:>5} {len(corpus_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
        else:
            print(f"  {'VALID':<8} {0:>5} {len(corpus_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")

        # Test 쿼리 → Train 코퍼스 검색
        if len(test_speaker_ids) >= 1:
            query_emb_list = [test_embeddings[sid][task].numpy() for sid in test_speaker_ids if task in test_embeddings[sid]]
            query_clinical_list = [clinical_loader.get_features(sid, task) for sid in test_speaker_ids if task in test_embeddings[sid]]
            query_ids = [sid for sid in test_speaker_ids if task in test_embeddings[sid]]

            if len(query_emb_list) >= 1:
                query_emb_array = np.stack(query_emb_list)
                test_retrieval = compute_retrieval_distances_with_corpus(
                    query_emb_array, query_clinical_list, query_ids,
                    corpus_emb_array, corpus_clinical_list, corpus_ids,
                    query_severities=test_severities, corpus_severities=train_severities,
                    k_values=[3, 5]
                )
                print(f"  {'TEST':<8} {len(query_ids):>5} {len(corpus_ids):>5} | "
                      f"{test_retrieval['retrieval_emb_dist@3']:>8.4f} {test_retrieval['retrieval_clinical_mae@3']:>8.4f} {test_retrieval['precision@3']:>6.3f} | "
                      f"{test_retrieval['retrieval_emb_dist@5']:>8.4f} {test_retrieval['retrieval_clinical_mae@5']:>8.4f} {test_retrieval['precision@5']:>6.3f}")
            else:
                print(f"  {'TEST':<8} {0:>5} {len(corpus_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
        else:
            print(f"  {'TEST':<8} {0:>5} {len(corpus_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")

    # 8-2. Fused 임베딩 검색 거리 (모든 태스크 임베딩 결합) - 전체 코퍼스에서 검색
    print(f"\n  [FUSED (모든 태스크 결합)]")
    print(f"  {'Split':<8} {'쿼리':>5} {'코퍼스':>5} | {'Emb@3':>8} {'MAE@3':>8} {'P@3':>6} | {'Emb@5':>8} {'MAE@5':>8} {'P@5':>6}")
    print(f"  {'-'*90}")

    # Fused 임베딩 및 임상 피쳐 생성 함수
    def get_fused_embedding(embeddings_dict, speaker_id, tasks):
        """모든 태스크의 임베딩을 결합하여 하나의 벡터로 반환"""
        task_embs = []
        for task in tasks:
            if task in embeddings_dict[speaker_id]:
                task_embs.append(embeddings_dict[speaker_id][task].numpy())
        if task_embs:
            return np.concatenate(task_embs)
        return None

    def get_fused_clinical(clinical_loader, speaker_id, tasks):
        """모든 태스크의 임상 피쳐를 결합하여 하나의 벡터로 반환"""
        task_features = []
        for task in tasks:
            features = clinical_loader.get_features(speaker_id, task)
            if features is not None:
                task_features.append(features)
        if task_features:
            return np.concatenate(task_features)
        return None

    # Train 코퍼스 Fused 임베딩 구축 (코퍼스는 Train만 사용)
    corpus_fused_embs = []
    corpus_fused_clinical = []
    corpus_fused_ids = []
    for sid in train_speaker_ids:
        fused_emb = get_fused_embedding(train_embeddings, sid, tasks)
        fused_clinical = get_fused_clinical(clinical_loader, sid, tasks)
        if fused_emb is not None and fused_clinical is not None:
            corpus_fused_embs.append(fused_emb)
            corpus_fused_clinical.append(fused_clinical)
            corpus_fused_ids.append(sid)

    if len(corpus_fused_embs) >= 3:
        corpus_fused_emb_array = np.stack(corpus_fused_embs)

        # Train Fused 쿼리 → Train 코퍼스 검색
        train_query_embs = []
        train_query_clinical = []
        train_query_ids = []
        for sid in train_speaker_ids:
            fused_emb = get_fused_embedding(train_embeddings, sid, tasks)
            fused_clinical = get_fused_clinical(clinical_loader, sid, tasks)
            if fused_emb is not None and fused_clinical is not None:
                train_query_embs.append(fused_emb)
                train_query_clinical.append(fused_clinical)
                train_query_ids.append(sid)

        if len(train_query_embs) >= 1:
            train_query_emb_array = np.stack(train_query_embs)
            train_fused_retrieval = compute_retrieval_distances_with_corpus(
                train_query_emb_array, train_query_clinical, train_query_ids,
                corpus_fused_emb_array, corpus_fused_clinical, corpus_fused_ids,
                query_severities=train_severities, corpus_severities=train_severities,
                k_values=[3, 5]
            )
            print(f"  {'TRAIN':<8} {len(train_query_ids):>5} {len(corpus_fused_ids):>5} | "
                  f"{train_fused_retrieval['retrieval_emb_dist@3']:>8.4f} {train_fused_retrieval['retrieval_clinical_mae@3']:>8.4f} {train_fused_retrieval['precision@3']:>6.3f} | "
                  f"{train_fused_retrieval['retrieval_emb_dist@5']:>8.4f} {train_fused_retrieval['retrieval_clinical_mae@5']:>8.4f} {train_fused_retrieval['precision@5']:>6.3f}")
        else:
            print(f"  {'TRAIN':<8} {0:>5} {len(corpus_fused_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")

        # Valid Fused 쿼리 → Train 코퍼스 검색
        valid_query_embs = []
        valid_query_clinical = []
        valid_query_ids = []
        for sid in valid_speaker_ids:
            fused_emb = get_fused_embedding(valid_embeddings, sid, tasks)
            fused_clinical = get_fused_clinical(clinical_loader, sid, tasks)
            if fused_emb is not None and fused_clinical is not None:
                valid_query_embs.append(fused_emb)
                valid_query_clinical.append(fused_clinical)
                valid_query_ids.append(sid)

        if len(valid_query_embs) >= 1:
            valid_query_emb_array = np.stack(valid_query_embs)
            valid_fused_retrieval = compute_retrieval_distances_with_corpus(
                valid_query_emb_array, valid_query_clinical, valid_query_ids,
                corpus_fused_emb_array, corpus_fused_clinical, corpus_fused_ids,
                query_severities=valid_severities, corpus_severities=train_severities,
                k_values=[3, 5]
            )
            print(f"  {'VALID':<8} {len(valid_query_ids):>5} {len(corpus_fused_ids):>5} | "
                  f"{valid_fused_retrieval['retrieval_emb_dist@3']:>8.4f} {valid_fused_retrieval['retrieval_clinical_mae@3']:>8.4f} {valid_fused_retrieval['precision@3']:>6.3f} | "
                  f"{valid_fused_retrieval['retrieval_emb_dist@5']:>8.4f} {valid_fused_retrieval['retrieval_clinical_mae@5']:>8.4f} {valid_fused_retrieval['precision@5']:>6.3f}")
        else:
            print(f"  {'VALID':<8} {0:>5} {len(corpus_fused_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")

        # Test Fused 쿼리 → Train 코퍼스 검색
        test_query_embs = []
        test_query_clinical = []
        test_query_ids = []
        for sid in test_speaker_ids:
            fused_emb = get_fused_embedding(test_embeddings, sid, tasks)
            fused_clinical = get_fused_clinical(clinical_loader, sid, tasks)
            if fused_emb is not None and fused_clinical is not None:
                test_query_embs.append(fused_emb)
                test_query_clinical.append(fused_clinical)
                test_query_ids.append(sid)

        if len(test_query_embs) >= 1:
            test_query_emb_array = np.stack(test_query_embs)
            test_fused_retrieval = compute_retrieval_distances_with_corpus(
                test_query_emb_array, test_query_clinical, test_query_ids,
                corpus_fused_emb_array, corpus_fused_clinical, corpus_fused_ids,
                query_severities=test_severities, corpus_severities=train_severities,
                k_values=[3, 5]
            )
            print(f"  {'TEST':<8} {len(test_query_ids):>5} {len(corpus_fused_ids):>5} | "
                  f"{test_fused_retrieval['retrieval_emb_dist@3']:>8.4f} {test_fused_retrieval['retrieval_clinical_mae@3']:>8.4f} {test_fused_retrieval['precision@3']:>6.3f} | "
                  f"{test_fused_retrieval['retrieval_emb_dist@5']:>8.4f} {test_fused_retrieval['retrieval_clinical_mae@5']:>8.4f} {test_fused_retrieval['precision@5']:>6.3f}")
        else:
            print(f"  {'TEST':<8} {0:>5} {len(corpus_fused_ids):>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
    else:
        print(f"  코퍼스 데이터 부족 (Fused)")
        print(f"  {'TRAIN':<8} {'N/A':>5} {'N/A':>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
        print(f"  {'VALID':<8} {'N/A':>5} {'N/A':>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
        print(f"  {'TEST':<8} {'N/A':>5} {'N/A':>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")

    # 9. 결과 저장
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, 'retrieval_results.json')

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n결과 저장 완료: {output_path}")

    # 10. 샘플 검색 결과 출력
    print("\n" + "=" * 60)
    print("샘플 검색 결과 (상위 5개)")
    print("=" * 60)

    sample_query_id = list(query_embeddings.keys())[0] if query_embeddings else None
    if sample_query_id:
        query_embs = query_embeddings[sample_query_id]
        retrieved_ids, similarities, task_sims = index_db.search(query_embs, top_k=5)

        query_severity = test_severities.get(sample_query_id, "?")
        print(f"\n쿼리 화자: {sample_query_id} (심각도: {query_severity})")
        print("-" * 40)

        for rank, (rid, sim) in enumerate(zip(retrieved_ids, similarities), 1):
            ret_severity = index_db.severities.get(rid, "?")
            match = "✓" if ret_severity == query_severity else " "
            print(f"  {rank}. {rid} (심각도: {ret_severity}) {match} - 유사도: {sim:.4f}")


if __name__ == "__main__":
    main()
