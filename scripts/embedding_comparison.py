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
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.metrics import silhouette_score
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm

# 프로젝트 루트를 Python 경로에 추가
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import MultiTaskAllTasksDataset
from common import AUDIO_DATA_HOME
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


# 캐시 관련 import
import pickle
import hashlib

# eGeMAPS CSV 파일 기본 경로
DEFAULT_EGEMAPS_CSV = PROJECT_ROOT / 'data' / 'egemaps_features.csv'

# 캐시 디렉토리
CACHE_DIR = PROJECT_ROOT / 'cache' / 'embeddings'


def get_cache_key(checkpoint_path, data_home, max_samples=None):
    """
    캐시 키 생성

    Args:
        checkpoint_path: 체크포인트 경로
        data_home: 데이터 홈 경로
        max_samples: 최대 샘플 수

    Returns:
        str: 캐시 파일명
    """
    # 체크포인트 파일의 수정 시간 포함
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.exists():
        ckpt_mtime = ckpt_path.stat().st_mtime
    else:
        ckpt_mtime = 0

    # 해시 생성
    key_str = f"{checkpoint_path}|{data_home}|{max_samples}|{ckpt_mtime}"
    key_hash = hashlib.md5(key_str.encode()).hexdigest()[:12]

    # 파일명 생성
    ckpt_name = ckpt_path.stem if ckpt_path.exists() else "unknown"
    cache_name = f"emb_{ckpt_name}_{key_hash}.pkl"

    return cache_name


def save_embeddings_cache(results, cache_path):
    """
    임베딩 결과를 캐시 파일로 저장

    Args:
        results: 임베딩 추출 결과 딕셔너리
        cache_path: 캐시 파일 경로
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    with open(cache_path, 'wb') as f:
        pickle.dump(results, f)

    print(f"  캐시 저장됨: {cache_path}")


def load_embeddings_cache(cache_path):
    """
    캐시 파일에서 임베딩 결과 로드

    Args:
        cache_path: 캐시 파일 경로

    Returns:
        dict: 임베딩 결과 또는 None (캐시 없음)
    """
    cache_path = Path(cache_path)

    if not cache_path.exists():
        return None

    try:
        with open(cache_path, 'rb') as f:
            results = pickle.load(f)
        print(f"  캐시 로드됨: {cache_path}")
        return results
    except Exception as e:
        print(f"  캐시 로드 실패: {e}")
        return None

# eGeMAPS 특징 컬럼 (메타데이터 제외)
EGEMAPS_METADATA_COLS = ['task_type', 'file_path', 'speaker_id', 'severity',
                         'severity_label', 'gender', 'age', 'age_group', 'split']


class EgemapsLoader:
    """eGeMAPS CSV 파일에서 특징을 로드하는 클래스"""

    def __init__(self, csv_path=None):
        """
        Args:
            csv_path: eGeMAPS CSV 파일 경로 (None이면 기본 경로 사용)
        """
        self.csv_path = Path(csv_path) if csv_path else DEFAULT_EGEMAPS_CSV
        self.df = None
        self.feature_cols = None
        self._load()

    def _load(self):
        """CSV 파일 로드 및 특징 컬럼 식별"""
        if not self.csv_path.exists():
            raise FileNotFoundError(f"eGeMAPS CSV 파일을 찾을 수 없습니다: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path, encoding='utf-8-sig')

        # 특징 컬럼 식별 (메타데이터 제외)
        self.feature_cols = [col for col in self.df.columns if col not in EGEMAPS_METADATA_COLS]
        print(f"[eGeMAPS] 로드 완료: {len(self.df)} 샘플, {len(self.feature_cols)}차원 특징")

    def get_by_speaker(self, speaker_id, aggregate='mean'):
        """
        화자별 eGeMAPS 특징 반환 (모든 태스크 집계)

        Args:
            speaker_id: 화자 ID
            aggregate: 집계 방법 ('mean', 'median', 'first')

        Returns:
            np.ndarray: (n_features,) 집계된 특징 벡터 또는 None
        """
        speaker_df = self.df[self.df['speaker_id'] == speaker_id]
        if len(speaker_df) == 0:
            return None

        features = speaker_df[self.feature_cols].values

        if aggregate == 'mean':
            return np.mean(features, axis=0).astype(np.float32)
        elif aggregate == 'median':
            return np.median(features, axis=0).astype(np.float32)
        elif aggregate == 'first':
            return features[0].astype(np.float32)
        else:
            raise ValueError(f"Unknown aggregate method: {aggregate}")

    def get_by_task(self, speaker_id, task_type):
        """
        특정 화자의 특정 태스크 eGeMAPS 특징 반환

        Args:
            speaker_id: 화자 ID
            task_type: 태스크 타입 (예: 'task_001', 'task_006')

        Returns:
            np.ndarray: (n_features,) 특징 벡터 또는 None
        """
        mask = (self.df['speaker_id'] == speaker_id) & (self.df['task_type'] == task_type)
        task_df = self.df[mask]
        if len(task_df) == 0:
            return None

        return task_df[self.feature_cols].values[0].astype(np.float32)

    def get_speaker_features_dict(self, speaker_ids=None, aggregate='mean'):
        """
        여러 화자의 eGeMAPS 특징을 딕셔너리로 반환

        Args:
            speaker_ids: 화자 ID 리스트 (None이면 모든 화자)
            aggregate: 집계 방법

        Returns:
            dict: {speaker_id: np.ndarray} 형태의 딕셔너리
        """
        if speaker_ids is None:
            speaker_ids = self.df['speaker_id'].unique()

        result = {}
        for speaker_id in speaker_ids:
            features = self.get_by_speaker(speaker_id, aggregate)
            if features is not None:
                result[speaker_id] = features

        return result

    def get_task_features_dict(self, speaker_ids=None, task_type='task_006'):
        """
        여러 화자의 특정 태스크 eGeMAPS 특징을 딕셔너리로 반환

        Args:
            speaker_ids: 화자 ID 리스트 (None이면 모든 화자)
            task_type: 태스크 타입

        Returns:
            dict: {speaker_id: np.ndarray} 형태의 딕셔너리
        """
        if speaker_ids is None:
            speaker_ids = self.df['speaker_id'].unique()

        result = {}
        for speaker_id in speaker_ids:
            features = self.get_by_task(speaker_id, task_type)
            if features is not None:
                result[speaker_id] = features

        return result

    def get_task_group_features_dict(self, speaker_ids=None, task_group='paragraph'):
        """
        여러 화자의 태스크 그룹별 eGeMAPS 특징을 딕셔너리로 반환

        Args:
            speaker_ids: 화자 ID 리스트 (None이면 모든 화자)
            task_group: 태스크 그룹 ('paragraph', 'word', 'ddk', 'mpt')

        Returns:
            dict: {speaker_id: np.ndarray} 형태의 딕셔너리
        """
        # 태스크 그룹 정의
        TASK_GROUPS = {
            'paragraph': ['task_006'],
            'word': ['task_009'],
            'ddk': ['task_002', 'task_003', 'task_004', 'task_005'],
            'mpt': ['task_001', 'task_007', 'task_008']
        }

        if task_group not in TASK_GROUPS:
            raise ValueError(f"Unknown task group: {task_group}. Available: {list(TASK_GROUPS.keys())}")

        task_types = TASK_GROUPS[task_group]

        if speaker_ids is None:
            speaker_ids = self.df['speaker_id'].unique()

        result = {}
        for speaker_id in speaker_ids:
            # 해당 태스크 그룹의 모든 태스크 특징 수집
            features_list = []
            for task_type in task_types:
                features = self.get_by_task(speaker_id, task_type)
                if features is not None:
                    features_list.append(features)

            # 여러 태스크가 있으면 평균, 하나면 그대로
            if len(features_list) > 0:
                result[speaker_id] = np.mean(features_list, axis=0).astype(np.float32)

        return result

    @property
    def n_features(self):
        """eGeMAPS 특징 차원 수"""
        return len(self.feature_cols)

    @property
    def available_speakers(self):
        """사용 가능한 화자 ID 목록"""
        return self.df['speaker_id'].unique().tolist()

    @property
    def available_tasks(self):
        """사용 가능한 태스크 타입 목록"""
        return self.df['task_type'].unique().tolist()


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
        """
        Args:
            csv_path: 임상 평가 점수 CSV 파일 경로
        """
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
        print(f"[Clinical] 로드 완료: {len(self.df)} 화자, {len(self.feature_cols)}개 피쳐")

    def get_features(self, speaker_id, task_group=None):
        """
        화자별 임상 피쳐 반환

        Args:
            speaker_id: 화자 ID
            task_group: 태스크 그룹 ('mpt', 'ddk', 'paragraph', 'word', None=전체)

        Returns:
            np.ndarray: 임상 피쳐 벡터 또는 None
        """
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
        """
        여러 화자의 임상 피쳐를 딕셔너리로 반환

        Args:
            speaker_ids: 화자 ID 리스트
            task_group: 태스크 그룹

        Returns:
            dict: {speaker_id: features} 형태의 딕셔너리
        """
        result = {}
        for speaker_id in speaker_ids:
            features = self.get_features(speaker_id, task_group)
            if features is not None:
                result[speaker_id] = features
        return result

    def get_task_group_features_dict(self, speaker_ids, task_group='paragraph'):
        """
        태스크 그룹별 임상 피쳐 딕셔너리 반환

        Args:
            speaker_ids: 화자 ID 리스트
            task_group: 'paragraph', 'word', 'ddk', 'mpt'

        Returns:
            dict: {speaker_id: features} 형태의 딕셔너리
        """
        return self.get_features_dict(speaker_ids, task_group=task_group)

    @property
    def n_features(self):
        """전체 임상 피쳐 수"""
        return len(self.feature_cols)

    def get_task_n_features(self, task_group):
        """태스크별 임상 피쳐 수"""
        if task_group in self.TASK_FEATURES:
            return len(self.TASK_FEATURES[task_group])
        return self.n_features


def load_speaker_splits(data_home):
    """
    complete_files JSON에서 train/valid/test 화자 목록 로드

    Args:
        data_home: 데이터 홈 디렉토리 경로

    Returns:
        dict: {'train': set(), 'valid': set(), 'test': set()} 형태의 화자 집합
    """
    splits = {'train': set(), 'valid': set(), 'test': set()}

    for split_name in ['train', 'valid', 'test']:
        json_path = os.path.join(data_home, 'split', 'complete_files',
                                 f'{split_name}_complete_files_v1.9.2.json')
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data = json.load(f)
            for task_data in data.get('by_task', {}).values():
                for file_info in task_data.get('files', []):
                    splits[split_name].add(file_info['speaker_id'])

    return splits


def get_speaker_split_mapping(data_home):
    """
    화자 ID → split 매핑 딕셔너리 생성

    Args:
        data_home: 데이터 홈 디렉토리 경로

    Returns:
        dict: {speaker_id: 'train'/'valid'/'test'} 형태의 매핑
    """
    splits = load_speaker_splits(data_home)
    mapping = {}
    for split_name, speakers in splits.items():
        for speaker_id in speakers:
            mapping[speaker_id] = split_name
    return mapping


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
            'egemaps': [],  # eGeMAPS 특징 추가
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
                 severities, speaker_ids, egemaps_batch) = batch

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

                    # eGeMAPS 저장
                    if egemaps_batch[i] is not None:
                        results['egemaps'].append(egemaps_batch[i].numpy() if isinstance(egemaps_batch[i], torch.Tensor) else egemaps_batch[i])
                    else:
                        results['egemaps'].append(None)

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


def compute_clinical_correlation(embeddings, clinical_features, verbose=True):
    """
    임베딩 거리와 임상 피쳐 거리 간의 Spearman 상관계수 계산

    높은 상관계수 = 임베딩이 임상 평가 점수와 유사한 화자 관계를 반영함

    Args:
        embeddings: (N, D) 임베딩 행렬
        clinical_features: (N, F) 임상 피쳐 행렬 또는 리스트
        verbose: 거리 통계 출력 여부

    Returns:
        dict: Spearman 상관계수 및 p-value, 거리 통계
    """
    if clinical_features is None or len(clinical_features) < 3:
        return {'clinical_corr': 0.0, 'clinical_pval': 1.0}

    # 유효한 임상 피쳐만 필터링 (None이 아니고 NaN이 아닌 것)
    valid_mask = []
    for c in clinical_features:
        if c is None:
            valid_mask.append(False)
        elif isinstance(c, np.ndarray):
            valid_mask.append(not np.isnan(c).all())
        else:
            valid_mask.append(True)

    if sum(valid_mask) < 3:
        return {'clinical_corr': 0.0, 'clinical_pval': 1.0}

    valid_embeddings = embeddings[valid_mask]
    valid_clinical = np.stack([c for c, v in zip(clinical_features, valid_mask) if v])

    # NaN 값을 평균으로 대체
    col_means = np.nanmean(valid_clinical, axis=0)
    for i in range(valid_clinical.shape[1]):
        mask = np.isnan(valid_clinical[:, i])
        valid_clinical[mask, i] = col_means[i]

    # 거리 행렬 계산
    emb_distances = pdist(valid_embeddings, metric='cosine')
    clinical_distances = pdist(valid_clinical, metric='euclidean')

    # 거리 통계 출력
    if verbose:
        print(f"\n    [거리 통계]")
        print(f"      임베딩 거리 (cosine):  평균={np.mean(emb_distances):.4f}, "
              f"std={np.std(emb_distances):.4f}, min={np.min(emb_distances):.4f}, max={np.max(emb_distances):.4f}")
        print(f"      임상 피쳐 거리 (euclidean): 평균={np.mean(clinical_distances):.4f}, "
              f"std={np.std(clinical_distances):.4f}, min={np.min(clinical_distances):.4f}, max={np.max(clinical_distances):.4f}")

    # Spearman 상관계수
    corr, pval = spearmanr(emb_distances, clinical_distances)

    if verbose:
        print(f"      Spearman 상관계수: {corr:.4f} (p={pval:.4f})")

    return {
        'clinical_corr': corr if not np.isnan(corr) else 0.0,
        'clinical_pval': pval if not np.isnan(pval) else 1.0,
        'emb_dist_mean': float(np.mean(emb_distances)),
        'emb_dist_std': float(np.std(emb_distances)),
        'clinical_dist_mean': float(np.mean(clinical_distances)),
        'clinical_dist_std': float(np.std(clinical_distances)),
        'n_pairs': len(emb_distances)
    }


def compute_retrieval_distances(embeddings, clinical_features, k_values=[3, 5]):
    """
    검색 기반 거리 통계 계산: 각 쿼리의 Top-K 검색 결과와의 거리 평균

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
    전체 코퍼스에서 검색하는 거리 통계 및 Precision@K 계산 (학술적으로 올바른 방법)

    Args:
        query_embeddings: (N_query, D) 쿼리 임베딩 행렬
        query_clinical: 쿼리 임상 피쳐 리스트
        query_ids: 쿼리 화자 ID 리스트
        corpus_embeddings: (N_corpus, D) 코퍼스 임베딩 행렬
        corpus_clinical: 코퍼스 임상 피쳐 리스트
        corpus_ids: 코퍼스 화자 ID 리스트
        query_severities: {speaker_id: severity} 쿼리 심각도 딕셔너리
        corpus_severities: {speaker_id: severity} 코퍼스 심각도 딕셔너리
        k_values: Top-K 값 리스트

    Returns:
        dict: Top-K별 임베딩 거리, 임상 피쳐 MAE, Precision@K
    """
    from scipy.spatial.distance import cdist

    if len(query_embeddings) < 1 or len(corpus_embeddings) < 1:
        return {f'retrieval_emb_dist@{k}': 0.0 for k in k_values} | \
               {f'retrieval_clinical_mae@{k}': 0.0 for k in k_values} | \
               {f'precision@{k}': 0.0 for k in k_values} | \
               {f'recall@{k}': 0.0 for k in k_values}

    # 유효한 쿼리 필터링 (임상 피쳐가 있는 것만)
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
        return {f'retrieval_emb_dist@{k}': 0.0 for k in k_values} | \
               {f'retrieval_clinical_mae@{k}': 0.0 for k in k_values} | \
               {f'precision@{k}': 0.0 for k in k_values} | \
               {f'recall@{k}': 0.0 for k in k_values}

    valid_query_emb = query_embeddings[valid_query_mask]
    valid_query_clinical = np.stack([c for c, v in zip(query_clinical, valid_query_mask) if v])
    valid_query_ids = [sid for sid, v in zip(query_ids, valid_query_mask) if v]

    valid_corpus_emb = corpus_embeddings[valid_corpus_mask]
    valid_corpus_clinical = np.stack([c for c, v in zip(corpus_clinical, valid_corpus_mask) if v])
    valid_corpus_ids = [sid for sid, v in zip(corpus_ids, valid_corpus_mask) if v]

    n_query = len(valid_query_emb)
    n_corpus = len(valid_corpus_emb)

    # 임상 피쳐 NaN 처리
    col_means = np.nanmean(valid_corpus_clinical, axis=0)
    for i in range(valid_corpus_clinical.shape[1]):
        mask = np.isnan(valid_corpus_clinical[:, i])
        valid_corpus_clinical[mask, i] = col_means[i]
        mask = np.isnan(valid_query_clinical[:, i])
        valid_query_clinical[mask, i] = col_means[i]

    n_features = valid_corpus_clinical.shape[1]

    # 쿼리-코퍼스 거리 행렬 계산 (N_query x N_corpus)
    emb_dist_matrix = cdist(valid_query_emb, valid_corpus_emb, metric='cosine')
    clinical_mae_matrix = cdist(valid_query_clinical, valid_corpus_clinical, metric='cityblock') / n_features

    # 자기 자신 검색 제외를 위한 마스킹
    for i, qid in enumerate(valid_query_ids):
        for j, cid in enumerate(valid_corpus_ids):
            if qid == cid:
                emb_dist_matrix[i, j] = np.inf

    # 코퍼스 내 심각도별 개수 미리 계산 (Recall 계산용)
    corpus_id_to_idx = {cid: idx for idx, cid in enumerate(valid_corpus_ids)}
    corpus_severity_counts = {}
    if corpus_severities is not None:
        for cid in valid_corpus_ids:
            sev = corpus_severities.get(cid)
            if sev is not None:
                corpus_severity_counts[sev] = corpus_severity_counts.get(sev, 0) + 1

    results = {}

    for k in k_values:
        if k >= n_corpus:
            k_actual = n_corpus - 1
        else:
            k_actual = k

        emb_dists_topk = []
        clinical_mae_topk = []
        precision_scores = []
        recall_scores = []

        for i in range(n_query):
            # 임베딩 거리 기준 Top-K 인덱스
            topk_indices = np.argsort(emb_dist_matrix[i])[:k_actual]

            # Top-K와의 임베딩 거리 (inf 제외)
            valid_topk = [idx for idx in topk_indices if emb_dist_matrix[i, idx] != np.inf]
            if len(valid_topk) == 0:
                continue

            emb_dists_topk.extend(emb_dist_matrix[i, valid_topk])
            clinical_mae_topk.extend(clinical_mae_matrix[i, valid_topk])

            # Precision@K, Recall@K (동일 심각도) 계산
            if query_severities is not None and corpus_severities is not None:
                query_id = valid_query_ids[i]
                query_sev = query_severities.get(query_id)
                if query_sev is not None:
                    same_severity_count = 0
                    for idx in valid_topk:
                        corpus_id = valid_corpus_ids[idx]
                        corpus_sev = corpus_severities.get(corpus_id)
                        if corpus_sev == query_sev:
                            same_severity_count += 1
                    precision_scores.append(same_severity_count / len(valid_topk) if len(valid_topk) > 0 else 0.0)

                    # Recall@K = 검색된 관련 문서 / 전체 관련 문서 (자기 자신 제외)
                    total_relevant = corpus_severity_counts.get(query_sev, 0)
                    if query_id in corpus_id_to_idx:
                        total_relevant = max(0, total_relevant - 1)  # 자기 자신 제외
                    recall_scores.append(same_severity_count / total_relevant if total_relevant > 0 else 0.0)

        results[f'retrieval_emb_dist@{k}'] = float(np.mean(emb_dists_topk)) if emb_dists_topk else 0.0
        results[f'retrieval_clinical_mae@{k}'] = float(np.mean(clinical_mae_topk)) if clinical_mae_topk else 0.0
        results[f'precision@{k}'] = float(np.mean(precision_scores)) if precision_scores else 0.0
        results[f'recall@{k}'] = float(np.mean(recall_scores)) if recall_scores else 0.0

    return results


def compute_egemaps_correlation(embeddings, egemaps_features):
    """
    임베딩 거리와 eGeMAPS 거리 간의 Spearman 상관계수 계산

    높은 상관계수 = 임베딩이 음향 특성을 잘 반영함

    Args:
        embeddings: (N, D) 임베딩 행렬
        egemaps_features: (N, F) eGeMAPS 특징 행렬

    Returns:
        dict: Spearman 상관계수 및 p-value
    """
    if egemaps_features is None or len(egemaps_features) < 3:
        return {'egemaps_corr': 0.0, 'egemaps_pval': 1.0}

    # 유효한 eGeMAPS만 필터링 (None이 아닌 것)
    valid_mask = [e is not None and not np.isnan(e).all() for e in egemaps_features]
    if sum(valid_mask) < 3:
        return {'egemaps_corr': 0.0, 'egemaps_pval': 1.0}

    valid_embeddings = embeddings[valid_mask]
    valid_egemaps = np.stack([e for e, v in zip(egemaps_features, valid_mask) if v])

    # 거리 행렬 계산
    emb_distances = pdist(valid_embeddings, metric='cosine')
    egemaps_distances = pdist(valid_egemaps, metric='euclidean')

    # Spearman 상관계수
    corr, pval = spearmanr(emb_distances, egemaps_distances)

    return {
        'egemaps_corr': corr if not np.isnan(corr) else 0.0,
        'egemaps_pval': pval if not np.isnan(pval) else 1.0
    }


def compute_topk_overlap(embeddings, egemaps_features, k_values=[3, 5, 10]):
    """
    임베딩 기반 Top-K 검색과 eGeMAPS 기반 Top-K 검색의 일치율 계산

    높은 일치율 = 임베딩이 음향 특성과 유사한 순서로 화자를 찾음

    Args:
        embeddings: (N, D) 임베딩 행렬
        egemaps_features: (N, F) eGeMAPS 특징 행렬 또는 리스트
        k_values: 평가할 K 값들

    Returns:
        dict: 각 K에 대한 일치율
    """
    if egemaps_features is None:
        return {f'TopK_Overlap@{k}': 0.0 for k in k_values}

    # 유효한 eGeMAPS만 필터링
    valid_mask = [e is not None and not (isinstance(e, np.ndarray) and np.isnan(e).all())
                  for e in egemaps_features]
    if sum(valid_mask) < max(k_values) + 1:
        return {f'TopK_Overlap@{k}': 0.0 for k in k_values}

    valid_indices = [i for i, v in enumerate(valid_mask) if v]
    valid_embeddings = embeddings[valid_mask]
    valid_egemaps = np.stack([egemaps_features[i] for i in valid_indices])

    n_samples = len(valid_embeddings)

    # 유사도/거리 행렬 계산
    emb_similarity = cosine_similarity(valid_embeddings)
    egemaps_distances = euclidean_distances(valid_egemaps)

    results = {}
    for k in k_values:
        if k >= n_samples:
            k_actual = n_samples - 1
        else:
            k_actual = k

        overlaps = []
        for i in range(n_samples):
            # 임베딩 기준 Top-K (유사도 높은 순)
            emb_sim = emb_similarity[i].copy()
            emb_sim[i] = -np.inf  # 자기 자신 제외
            emb_topk = set(np.argsort(emb_sim)[-k_actual:])

            # eGeMAPS 기준 Top-K (거리 작은 순)
            egemaps_dist = egemaps_distances[i].copy()
            egemaps_dist[i] = np.inf  # 자기 자신 제외
            egemaps_topk = set(np.argsort(egemaps_dist)[:k_actual])

            # 일치율
            overlap = len(emb_topk & egemaps_topk) / k_actual
            overlaps.append(overlap)

        results[f'TopK_Overlap@{k}'] = np.mean(overlaps)

    return results


def visualize_embeddings(embeddings, severities, egemaps_features, name, output_dir=None):
    """
    t-SNE를 사용한 임베딩 시각화

    Args:
        embeddings: (N, D) 임베딩 행렬
        severities: 심각도 레이블
        egemaps_features: eGeMAPS 특징 (시각화에 직접 사용 안함)
        name: 임베딩 이름
        output_dir: 저장 경로 (None이면 표시만)
    """
    try:
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # GUI 없이 실행

        # t-SNE 차원 축소
        n_samples = embeddings.shape[0]
        perplexity = min(30, n_samples - 1)  # 샘플 수보다 작게

        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)

        # 시각화
        plt.figure(figsize=(10, 8))
        severity_names = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}
        colors = {0: 'green', 1: 'orange', 2: 'red'}

        for sev in sorted(set(severities)):
            mask = np.array(severities) == sev
            plt.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=colors.get(sev, 'gray'),
                label=severity_names.get(sev, f'Class {sev}'),
                alpha=0.7,
                s=50
            )

        plt.legend()
        plt.title(f'{name} - t-SNE Visualization')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.tight_layout()

        if output_dir:
            output_path = Path(output_dir) / f'{name.replace(" ", "_").replace("/", "-")}_tsne.png'
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150)
            plt.close()
            return str(output_path)
        else:
            plt.close()
            return None

    except Exception as e:
        print(f"  시각화 오류: {e}")
        return None


def evaluate_embeddings(embeddings, severities, name, egemaps_features=None,
                        clinical_features=None, output_dir=None):
    """임베딩 평가 - eGeMAPS 및 임상 피쳐 상관 분석"""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    print(f"  차원: {embeddings.shape[1]}")

    # ===== 주요 지표: eGeMAPS 상관 분석 =====
    egemaps_corr_results = compute_egemaps_correlation(embeddings, egemaps_features)
    topk_overlap_results = compute_topk_overlap(embeddings, egemaps_features)

    print(f"\n  [음향 특성 반영도 - 주요 지표]")
    print(f"    eGeMAPS 거리 상관: {egemaps_corr_results['egemaps_corr']:.4f} (p={egemaps_corr_results['egemaps_pval']:.4f})")
    print(f"    Top-K 일치율 (eGeMAPS):")
    for k, v in topk_overlap_results.items():
        print(f"      {k}: {v:.4f}")

    # ===== 임상 피쳐 상관 분석 (거리 통계 포함) =====
    if clinical_features is not None:
        print(f"\n  [임상 평가 반영도]")
        clinical_corr_results = compute_clinical_correlation(embeddings, clinical_features, verbose=True)
    else:
        clinical_corr_results = compute_clinical_correlation(embeddings, clinical_features, verbose=False)

    # ===== 보조 지표: 심각도 기반 =====
    print(f"\n  [심각도 기반 - 보조 지표]")

    # Precision@K
    precision_results = compute_precision_at_k(embeddings, severities)
    print(f"    Precision@K (동일 심각도):")
    for k, v in precision_results.items():
        print(f"      {k}: {v:.4f}")

    # Silhouette Score
    sil_results = compute_silhouette(embeddings, severities)
    print(f"    Silhouette Score: {sil_results['silhouette']:.4f}")

    # 클래스 내/간 유사도
    ratio_results = compute_intra_inter_ratio(embeddings, severities)
    print(f"    클래스 내/간 비율: {ratio_results['ratio']:.4f}")

    # 시각화 (output_dir이 지정된 경우)
    viz_path = None
    if output_dir:
        viz_path = visualize_embeddings(embeddings, severities, egemaps_features, name, output_dir)
        if viz_path:
            print(f"\n  [시각화 저장됨] {viz_path}")

    return {
        'name': name,
        'dim': embeddings.shape[1],
        # 주요 지표
        **egemaps_corr_results,
        **topk_overlap_results,
        # 임상 피쳐 상관
        **clinical_corr_results,
        # 보조 지표
        **precision_results,
        **ratio_results,
        **sil_results,
        'viz_path': viz_path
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
    parser.add_argument('--visualize', action='store_true',
                        help='t-SNE 시각화 생성')
    parser.add_argument('--output_dir', type=str, default='embedding_results',
                        help='결과 저장 디렉토리')
    parser.add_argument('--egemaps_csv', type=str,
                        default='data/egemaps_features.csv',
                        help='eGeMAPS 특징 CSV 파일 경로')
    parser.add_argument('--egemaps_mode', type=str, default='speaker',
                        choices=['speaker', 'task'],
                        help='eGeMAPS 처리 모드: speaker(화자단위 평균) 또는 task(태스크별)')
    parser.add_argument('--egemaps_task', type=str, default='task_006',
                        help='태스크 모드에서 사용할 태스크 타입 (예: task_006)')
    parser.add_argument('--use_cache', action='store_true',
                        help='캐시된 임베딩 사용 (있으면 로드, 없으면 추출 후 저장)')
    parser.add_argument('--no_cache', action='store_true',
                        help='캐시 사용 안 함 (항상 새로 추출)')
    parser.add_argument('--cache_dir', type=str, default=None,
                        help='캐시 디렉토리 경로 (기본: cache/embeddings)')

    args = parser.parse_args()

    # 경로 설정
    checkpoint_path = PROJECT_ROOT / args.checkpoint
    csv_path = PROJECT_ROOT / args.csv
    data_home = args.data_home

    egemaps_csv_path = PROJECT_ROOT / args.egemaps_csv

    print("=" * 70)
    print("  임베딩 비교 실험: Attention Pooling 전 vs 후")
    print("=" * 70)
    print(f"\n설정:")
    print(f"  - 체크포인트: {checkpoint_path}")
    print(f"  - CSV: {csv_path}")
    print(f"  - 데이터 홈: {data_home}")
    print(f"  - 디바이스: {args.device}")
    print(f"  - eGeMAPS CSV: {egemaps_csv_path}")
    print(f"  - eGeMAPS 모드: {args.egemaps_mode}")
    if args.egemaps_mode == 'task':
        print(f"  - eGeMAPS 태스크: {args.egemaps_task}")

    # 캐시 설정
    cache_dir = Path(args.cache_dir) if args.cache_dir else CACHE_DIR
    cache_name = get_cache_key(checkpoint_path, data_home, args.max_samples)
    cache_path = cache_dir / cache_name
    use_cache = args.use_cache and not args.no_cache

    print(f"  - 캐시 사용: {'예' if use_cache else '아니오'}")
    if use_cache:
        print(f"  - 캐시 경로: {cache_path}")

    # eGeMAPS 로더 초기화
    print("\neGeMAPS 특징 로딩 중...")
    egemaps_loader = EgemapsLoader(egemaps_csv_path)

    # 임상 피쳐 로더 초기화
    print("\n임상 피쳐 로딩 중...")
    clinical_loader = ClinicalFeaturesLoader(csv_path)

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
        # 데이터셋 생성 (egemaps_dir 제거 - CSV에서 직접 로드)
        print("\n데이터셋 로딩 중...")

        dataset = MultiTaskAllTasksDataset(
            paragraph_json=merged_paragraph_path,
            word_json=merged_word_path,
            complete_files_json=merged_complete_path,
            metadata_path=metadata_path,
            base_audio_path=data_home,
            max_paragraph_segments=10,
            max_word_windows=10,
            egemaps_dir=None  # CSV에서 별도 로드
        )

        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn
        )

        # 캐시에서 임베딩 로드 시도
        results = None
        if use_cache:
            print("\n캐시 확인 중...")
            results = load_embeddings_cache(cache_path)

        if results is None:
            # 캐시가 없거나 로드 실패 시 새로 추출
            # 모델 로드
            print("\n모델 로딩 중...")
            model = load_model(checkpoint_path, args.device)

            # 임베딩 추출기 생성
            extractor = EmbeddingExtractor(model, args.device)

            # 임베딩 추출
            print("\n임베딩 추출 중...")
            results = extractor.extract_embeddings(dataloader, args.max_samples)

            # 캐시 저장
            if use_cache:
                print("\n캐시 저장 중...")
                save_embeddings_cache(results, cache_path)
        else:
            print(f"  캐시에서 {len(results['speaker_ids'])}개 샘플 로드됨")

        print(f"\n추출된 샘플 수: {len(results['speaker_ids'])}")

        # Split 정보 로드
        print("\nSplit 정보 로딩 중...")
        speaker_split_mapping = get_speaker_split_mapping(data_home)
        speaker_ids = results['speaker_ids']

        # 각 화자의 split 저장
        results['splits'] = [speaker_split_mapping.get(sid, 'unknown') for sid in speaker_ids]

        # Split별 화자 수 출력
        split_counts = {}
        for split in results['splits']:
            split_counts[split] = split_counts.get(split, 0) + 1
        print(f"  - Train: {split_counts.get('train', 0)}명")
        print(f"  - Valid: {split_counts.get('valid', 0)}명")
        print(f"  - Test: {split_counts.get('test', 0)}명")

        # eGeMAPS CSV에서 특징 로드 (모드에 따라 처리)
        print(f"\neGeMAPS 특징 매핑 중 ({args.egemaps_mode} 모드)...")
        speaker_ids = results['speaker_ids']

        if args.egemaps_mode == 'speaker':
            # 화자단위: 모든 태스크의 평균
            egemaps_dict = egemaps_loader.get_speaker_features_dict(speaker_ids, aggregate='mean')
            egemaps_features = [egemaps_dict.get(sid) for sid in speaker_ids]
            # 모든 임베딩에 동일한 eGeMAPS 사용
            egemaps_by_task = {
                'paragraph': egemaps_features,
                'word': egemaps_features,
                'ddk': egemaps_features,
                'mpt': egemaps_features,
                'fused': egemaps_features
            }
            valid_egemaps = [e for e in egemaps_features if e is not None]
            print(f"유효한 eGeMAPS: {len(valid_egemaps)}/{len(egemaps_features)}")
        else:
            # 태스크별: 각 태스크 그룹에 해당하는 eGeMAPS 사용
            egemaps_by_task = {}
            task_groups = ['paragraph', 'word', 'ddk', 'mpt']

            for task_group in task_groups:
                egemaps_dict = egemaps_loader.get_task_group_features_dict(speaker_ids, task_group=task_group)
                egemaps_features = [egemaps_dict.get(sid) for sid in speaker_ids]
                egemaps_by_task[task_group] = egemaps_features
                valid_count = sum(1 for e in egemaps_features if e is not None)
                print(f"  - {task_group.upper()}: {valid_count}/{len(egemaps_features)} 유효")

            # Fused 임베딩용: 화자 평균 사용
            egemaps_dict = egemaps_loader.get_speaker_features_dict(speaker_ids, aggregate='mean')
            egemaps_by_task['fused'] = [egemaps_dict.get(sid) for sid in speaker_ids]

        # 임상 피쳐 매핑 (태스크 그룹별)
        print(f"\n임상 피쳐 매핑 중 (태스크 그룹별)...")
        clinical_by_task = {}
        task_groups = ['paragraph', 'word', 'ddk', 'mpt']

        for task_group in task_groups:
            clinical_dict = clinical_loader.get_task_group_features_dict(speaker_ids, task_group=task_group)
            clinical_features = [clinical_dict.get(sid) for sid in speaker_ids]
            clinical_by_task[task_group] = clinical_features
            valid_count = sum(1 for c in clinical_features if c is not None)
            n_features = clinical_loader.get_task_n_features(task_group)
            print(f"  - {task_group.upper()}: {valid_count}/{len(clinical_features)} 유효 ({n_features}개 피쳐)")

        # Fused 임베딩용: 전체 임상 피쳐 사용
        clinical_dict = clinical_loader.get_features_dict(speaker_ids)
        clinical_by_task['fused'] = [clinical_dict.get(sid) for sid in speaker_ids]
        valid_count = sum(1 for c in clinical_by_task['fused'] if c is not None)
        print(f"  - FUSED: {valid_count}/{len(speaker_ids)} 유효 ({clinical_loader.n_features}개 전체 피쳐)")

        # 시각화 출력 디렉토리
        output_dir = PROJECT_ROOT / args.output_dir if args.visualize else None
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
            print(f"시각화 저장 경로: {output_dir}")

        # 비교 실험 결과 저장
        all_results = []

        # Train 코퍼스 검색을 위한 설정
        # 심각도 딕셔너리 구축 (speaker_id -> severity)
        all_severities = {sid: sev for sid, sev in zip(results['speaker_ids'], results['severities'])}

        # Split별 인덱스 미리 계산
        split_indices_map = {
            split_name: [i for i, s in enumerate(results['splits']) if s == split_name]
            for split_name in ['train', 'valid', 'test']
        }

        # Train 코퍼스 설정 (코퍼스는 Train만 사용)
        train_indices = split_indices_map['train']
        n_train = len(train_indices)
        train_severities = {speaker_ids[i]: results['severities'][i] for i in train_indices}

        print(f"\nTrain 코퍼스 검색 설정:")
        print(f"  - Train 코퍼스: {n_train}명")
        for split_name, indices in split_indices_map.items():
            print(f"  - {split_name.upper()} 쿼리: {len(indices)}명")

        # 1. Pre-Attention 임베딩 (태스크별 + 결합)
        print("\n" + "=" * 70)
        print("  실험 1: Attention Pooling 전 임베딩")
        print("=" * 70)

        splits_to_evaluate = ['train', 'valid', 'test']

        for task in ['paragraph', 'word', 'ddk', 'mpt']:
            # 전체 데이터 평가
            result = evaluate_embeddings(
                results['pre_attention'][task],
                results['severities'],
                f"Pre-Attention ({task.upper()})",
                egemaps_features=egemaps_by_task[task],
                clinical_features=clinical_by_task[task],
                output_dir=output_dir
            )
            all_results.append(result)

            # Split별 평가 (Train 코퍼스에서 검색)
            print(f"\n    [Split별 검색 거리 - {task.upper()}] (Train 코퍼스 {n_train}명에서 검색)")
            print(f"    {'Split':<8} {'쿼리':>5} {'코퍼스':>5} | {'Emb@3':>8} {'MAE@3':>8} {'P@3':>6} | {'Emb@5':>8} {'MAE@5':>8} {'P@5':>6}")
            print(f"    {'-'*90}")

            # Train 코퍼스 데이터 준비 (코퍼스는 Train만 사용)
            corpus_emb = results['pre_attention'][task][train_indices]
            corpus_clinical = [clinical_by_task[task][i] for i in train_indices]
            corpus_ids = [speaker_ids[i] for i in train_indices]

            for split_name in splits_to_evaluate:
                split_indices = split_indices_map[split_name]
                if len(split_indices) < 1:
                    print(f"    {split_name.upper():<8} {0:>5} {n_train:>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
                    continue

                # 쿼리 데이터 추출
                query_emb = results['pre_attention'][task][split_indices]
                query_clinical = [clinical_by_task[task][i] for i in split_indices]
                query_ids = [speaker_ids[i] for i in split_indices]

                # Train 코퍼스에서 검색
                retrieval_res = compute_retrieval_distances_with_corpus(
                    query_emb, query_clinical, query_ids,
                    corpus_emb, corpus_clinical, corpus_ids,
                    query_severities=all_severities, corpus_severities=train_severities,
                    k_values=[3, 5]
                )

                print(f"    {split_name.upper():<8} {len(split_indices):>5} {n_train:>5} | "
                      f"{retrieval_res['retrieval_emb_dist@3']:>8.4f} {retrieval_res['retrieval_clinical_mae@3']:>8.4f} {retrieval_res['precision@3']:>6.3f} | "
                      f"{retrieval_res['retrieval_emb_dist@5']:>8.4f} {retrieval_res['retrieval_clinical_mae@5']:>8.4f} {retrieval_res['precision@5']:>6.3f}")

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
            "Pre-Attention (결합, 1024차원)",
            egemaps_features=egemaps_by_task['fused'],
            clinical_features=clinical_by_task['fused'],
            output_dir=output_dir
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
                f"Post-Attention ({task.upper()})",
                egemaps_features=egemaps_by_task[task],
                clinical_features=clinical_by_task[task],
                output_dir=output_dir
            )
            all_results.append(result)

            # Split별 평가 (Train 코퍼스에서 검색)
            print(f"\n    [Split별 검색 거리 - {task.upper()}] (Train 코퍼스 {n_train}명에서 검색)")
            print(f"    {'Split':<8} {'쿼리':>5} {'코퍼스':>5} | {'Emb@3':>8} {'MAE@3':>8} {'P@3':>6} | {'Emb@5':>8} {'MAE@5':>8} {'P@5':>6}")
            print(f"    {'-'*90}")

            # Train 코퍼스 데이터 준비 (코퍼스는 Train만 사용)
            corpus_emb = results['task_specific'][task][train_indices]
            corpus_clinical = [clinical_by_task[task][i] for i in train_indices]
            corpus_ids = [speaker_ids[i] for i in train_indices]

            for split_name in splits_to_evaluate:
                split_indices = split_indices_map[split_name]
                if len(split_indices) < 1:
                    print(f"    {split_name.upper():<8} {0:>5} {n_train:>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
                    continue

                # 쿼리 데이터 추출
                query_emb = results['task_specific'][task][split_indices]
                query_clinical = [clinical_by_task[task][i] for i in split_indices]
                query_ids = [speaker_ids[i] for i in split_indices]

                # Train 코퍼스에서 검색
                retrieval_res = compute_retrieval_distances_with_corpus(
                    query_emb, query_clinical, query_ids,
                    corpus_emb, corpus_clinical, corpus_ids,
                    query_severities=all_severities, corpus_severities=train_severities,
                    k_values=[3, 5]
                )

                print(f"    {split_name.upper():<8} {len(split_indices):>5} {n_train:>5} | "
                      f"{retrieval_res['retrieval_emb_dist@3']:>8.4f} {retrieval_res['retrieval_clinical_mae@3']:>8.4f} {retrieval_res['precision@3']:>6.3f} | "
                      f"{retrieval_res['retrieval_emb_dist@5']:>8.4f} {retrieval_res['retrieval_clinical_mae@5']:>8.4f} {retrieval_res['precision@5']:>6.3f}")

        # 3. Fused Embeddings
        print("\n" + "=" * 70)
        print("  실험 3: Fusion 임베딩")
        print("=" * 70)

        # Fused Embedding (1024차원)
        result = evaluate_embeddings(
            results['fused_embedding'],
            results['severities'],
            "Fused Embedding (1024차원)",
            egemaps_features=egemaps_by_task['fused'],
            clinical_features=clinical_by_task['fused'],
            output_dir=output_dir
        )
        all_results.append(result)

        # Split별 평가 (Train 코퍼스에서 검색) - Fused Embedding
        print(f"\n    [Split별 검색 거리 - FUSED EMBEDDING] (Train 코퍼스 {n_train}명에서 검색)")
        print(f"    {'Split':<8} {'쿼리':>5} {'코퍼스':>5} | {'Emb@3':>8} {'MAE@3':>8} {'P@3':>6} | {'Emb@5':>8} {'MAE@5':>8} {'P@5':>6}")
        print(f"    {'-'*90}")

        # Train 코퍼스 데이터 준비 (코퍼스는 Train만 사용)
        corpus_emb_fused = results['fused_embedding'][train_indices]
        corpus_clinical_fused = [clinical_by_task['fused'][i] for i in train_indices]
        corpus_ids_fused = [speaker_ids[i] for i in train_indices]

        for split_name in splits_to_evaluate:
            split_indices = split_indices_map[split_name]
            if len(split_indices) < 1:
                print(f"    {split_name.upper():<8} {0:>5} {n_train:>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
                continue

            # 쿼리 데이터 추출
            query_emb = results['fused_embedding'][split_indices]
            query_clinical = [clinical_by_task['fused'][i] for i in split_indices]
            query_ids = [speaker_ids[i] for i in split_indices]

            # Train 코퍼스에서 검색
            retrieval_res = compute_retrieval_distances_with_corpus(
                query_emb, query_clinical, query_ids,
                corpus_emb_fused, corpus_clinical_fused, corpus_ids_fused,
                query_severities=all_severities, corpus_severities=train_severities,
                k_values=[3, 5]
            )

            print(f"    {split_name.upper():<8} {len(split_indices):>5} {n_train:>5} | "
                  f"{retrieval_res['retrieval_emb_dist@3']:>8.4f} {retrieval_res['retrieval_clinical_mae@3']:>8.4f} {retrieval_res['precision@3']:>6.3f} | "
                  f"{retrieval_res['retrieval_emb_dist@5']:>8.4f} {retrieval_res['retrieval_clinical_mae@5']:>8.4f} {retrieval_res['precision@5']:>6.3f}")

        # Fused Features (256차원)
        result = evaluate_embeddings(
            results['fused_features'],
            results['severities'],
            "Fused Features (256차원)",
            egemaps_features=egemaps_by_task['fused'],
            clinical_features=clinical_by_task['fused'],
            output_dir=output_dir
        )
        all_results.append(result)

        # Split별 평가 (Train 코퍼스에서 검색) - Fused Features
        print(f"\n    [Split별 검색 거리 - FUSED FEATURES] (Train 코퍼스 {n_train}명에서 검색)")
        print(f"    {'Split':<8} {'쿼리':>5} {'코퍼스':>5} | {'Emb@3':>8} {'MAE@3':>8} {'P@3':>6} | {'Emb@5':>8} {'MAE@5':>8} {'P@5':>6}")
        print(f"    {'-'*90}")

        # Train 코퍼스 데이터 준비 (코퍼스는 Train만 사용)
        corpus_emb_features = results['fused_features'][train_indices]
        corpus_clinical_features = [clinical_by_task['fused'][i] for i in train_indices]
        corpus_ids_features = [speaker_ids[i] for i in train_indices]

        for split_name in splits_to_evaluate:
            split_indices = split_indices_map[split_name]
            if len(split_indices) < 1:
                print(f"    {split_name.upper():<8} {0:>5} {n_train:>5} | {'N/A':>8} {'N/A':>8} {'N/A':>6} | {'N/A':>8} {'N/A':>8} {'N/A':>6}")
                continue

            # 쿼리 데이터 추출
            query_emb = results['fused_features'][split_indices]
            query_clinical = [clinical_by_task['fused'][i] for i in split_indices]
            query_ids = [speaker_ids[i] for i in split_indices]

            # Train 코퍼스에서 검색
            retrieval_res = compute_retrieval_distances_with_corpus(
                query_emb, query_clinical, query_ids,
                corpus_emb_features, corpus_clinical_features, corpus_ids_features,
                query_severities=all_severities, corpus_severities=train_severities,
                k_values=[3, 5]
            )

            print(f"    {split_name.upper():<8} {len(split_indices):>5} {n_train:>5} | "
                  f"{retrieval_res['retrieval_emb_dist@3']:>8.4f} {retrieval_res['retrieval_clinical_mae@3']:>8.4f} {retrieval_res['precision@3']:>6.3f} | "
                  f"{retrieval_res['retrieval_emb_dist@5']:>8.4f} {retrieval_res['retrieval_clinical_mae@5']:>8.4f} {retrieval_res['precision@5']:>6.3f}")

        # 요약
        print("\n" + "=" * 80)
        print("  종합 비교 (eGeMAPS 상관계수 기준 정렬)")
        print("=" * 80)

        # eGeMAPS 상관계수 기준 정렬 (높을수록 좋음)
        sorted_results = sorted(all_results, key=lambda x: x.get('egemaps_corr', 0), reverse=True)

        # 주요 지표: eGeMAPS 상관, 임상 상관, Top-K 일치율
        print(f"\n{'임베딩':<35} {'차원':>6} {'eGeMAPS':>10} {'임상피쳐':>10} {'Top3':>8} {'Top5':>8} {'P@5':>8}")
        print("-" * 95)

        for r in sorted_results:
            egemaps_corr = r.get('egemaps_corr', 0)
            clinical_corr = r.get('clinical_corr', 0)
            top3_overlap = r.get('TopK_Overlap@3', 0)
            top5_overlap = r.get('TopK_Overlap@5', 0)
            print(f"{r['name']:<35} {r['dim']:>6} {egemaps_corr:>10.4f} {clinical_corr:>10.4f} {top3_overlap:>8.4f} {top5_overlap:>8.4f} {r.get('P@5', 0):>8.4f}")

        # 최적 임베딩 추천
        best = sorted_results[0]
        print("\n" + "=" * 80)
        print(f"  추천 임베딩: {best['name']}")
        print(f"  [주요 지표]")
        print(f"  - eGeMAPS 상관계수: {best.get('egemaps_corr', 0):.4f} (임베딩-음성특성 거리 상관)")
        print(f"  - 임상 피쳐 상관계수: {best.get('clinical_corr', 0):.4f} (임베딩-임상평가 거리 상관)")
        top3 = best.get('TopK_Overlap@3', 0)
        top5 = best.get('TopK_Overlap@5', 0)
        if top3 > 0 or top5 > 0:
            print(f"  - Top-K 일치율: Top3={top3:.4f}, Top5={top5:.4f}")
        print(f"  [보조 지표]")
        print(f"  - P@5 (심각도 기반): {best.get('P@5', 0):.4f}")
        print(f"  - Silhouette Score: {best.get('silhouette', 0):.4f}")
        print("=" * 80)

    finally:
        # 임시 파일 삭제
        for temp_path in [metadata_path, merged_paragraph_path, merged_word_path, merged_complete_path]:
            if os.path.exists(temp_path):
                os.remove(temp_path)


if __name__ == '__main__':
    main()
