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
        'precision_same_severity_at_k': {k: [] for k in top_k_list}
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

    # Train ∩ Clinical, Test ∩ Clinical 분리
    train_clinical = [s for s in clinical_speakers if speaker_to_split.get(s) == 'train']
    test_clinical = [s for s in clinical_speakers if speaker_to_split.get(s) == 'test']

    print(f"   Train ∩ Clinical: {len(train_clinical)}명 (검색 인덱스)")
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

    if cached_data is not None:
        # 캐시에서 로드
        train_embeddings = cached_data['train_embeddings']
        train_severities = cached_data['train_severities']
        test_embeddings = cached_data['test_embeddings']
        test_severities = cached_data['test_severities']
        print(f"   캐시에서 임베딩 로드 완료: Train {len(train_embeddings)}명, Test {len(test_embeddings)}명")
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

        # 캐시 저장
        if args.use_cache:
            cache_data = {
                'train_embeddings': train_embeddings,
                'train_severities': train_severities,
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
