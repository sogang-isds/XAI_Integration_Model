"""
Retrieval Utilities

유사 음성 검색을 위한 유틸리티 함수들
- 태스크별 코사인 유사도 계산
- 가중 평균 유사도
- Top-K 검색
- 임베딩 추출 및 저장
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class RetrievalResult:
    """검색 결과를 담는 데이터 클래스"""
    query_speaker_id: str
    retrieved_speaker_ids: List[str]
    similarities: List[float]
    task_similarities: Dict[str, List[float]]
    query_severity: Optional[int] = None
    retrieved_severities: Optional[List[int]] = None


class EmbeddingDatabase:
    """
    검색용 임베딩 데이터베이스

    화자별 태스크 임베딩을 저장하고 검색 기능 제공
    """

    def __init__(self, task_weights: Dict[str, float] = None):
        """
        Args:
            task_weights: 태스크별 가중치 딕셔너리
                         기본값: {'paragraph': 0.3, 'word': 0.2, 'ddk': 0.3, 'mpt': 0.2}
        """
        if task_weights is None:
            task_weights = {
                'paragraph': 0.3,
                'word': 0.2,
                'ddk': 0.3,
                'mpt': 0.2
            }

        self.task_weights = task_weights
        self.task_names = list(task_weights.keys())

        # 저장소 초기화
        self.embeddings: Dict[str, Dict[str, torch.Tensor]] = {}  # speaker_id -> task_name -> embedding
        self.speaker_ids: List[str] = []
        self.severities: Dict[str, int] = {}  # speaker_id -> severity

        # 인덱스용 텐서 (검색 최적화)
        self._indexed = False
        self._task_index_tensors: Dict[str, torch.Tensor] = {}  # task_name -> (N, D) tensor
        self._indexed_speaker_ids: List[str] = []

    def add_embedding(self, speaker_id: str, task_embeddings: Dict[str, torch.Tensor],
                     severity: Optional[int] = None):
        """
        화자의 임베딩 추가

        Args:
            speaker_id: 화자 ID
            task_embeddings: 태스크별 임베딩 딕셔너리 {'paragraph': tensor, ...}
            severity: 심각도 라벨 (선택적)
        """
        self.embeddings[speaker_id] = {
            task_name: emb.detach().cpu() if isinstance(emb, torch.Tensor) else torch.tensor(emb)
            for task_name, emb in task_embeddings.items()
        }

        if speaker_id not in self.speaker_ids:
            self.speaker_ids.append(speaker_id)

        if severity is not None:
            self.severities[speaker_id] = severity

        # 인덱스 무효화
        self._indexed = False

    def build_index(self):
        """검색 최적화를 위한 인덱스 구축"""
        if len(self.embeddings) == 0:
            raise ValueError("데이터베이스가 비어있습니다. 먼저 임베딩을 추가하세요.")

        self._indexed_speaker_ids = list(self.embeddings.keys())

        for task_name in self.task_names:
            embeddings_list = []
            for speaker_id in self._indexed_speaker_ids:
                if task_name in self.embeddings[speaker_id]:
                    embeddings_list.append(self.embeddings[speaker_id][task_name])
                else:
                    # 태스크 임베딩이 없으면 0 벡터
                    dim = next(iter(self.embeddings[speaker_id].values())).shape[-1]
                    embeddings_list.append(torch.zeros(dim))

            self._task_index_tensors[task_name] = torch.stack(embeddings_list)

        self._indexed = True

    def search(self, query_embeddings: Dict[str, torch.Tensor],
               top_k: int = 10,
               exclude_speaker_ids: Optional[List[str]] = None) -> Tuple[List[str], List[float], Dict[str, List[float]]]:
        """
        쿼리 임베딩과 유사한 화자 검색

        Args:
            query_embeddings: 쿼리 화자의 태스크별 임베딩
            top_k: 반환할 상위 K개
            exclude_speaker_ids: 검색에서 제외할 화자 ID 리스트

        Returns:
            speaker_ids: 검색된 화자 ID 리스트 (유사도 높은 순)
            similarities: 가중 평균 유사도 리스트
            task_similarities: 태스크별 유사도 딕셔너리
        """
        if not self._indexed:
            self.build_index()

        # 쿼리 임베딩을 텐서로 변환
        query_tensors = {
            task_name: emb.detach().cpu() if isinstance(emb, torch.Tensor) else torch.tensor(emb)
            for task_name, emb in query_embeddings.items()
        }

        # 태스크별 유사도 계산
        task_sims = {}
        for task_name in self.task_names:
            if task_name not in query_tensors:
                continue

            query = query_tensors[task_name]
            if query.dim() == 1:
                query = query.unsqueeze(0)

            # L2 정규화 확인
            query = F.normalize(query, p=2, dim=-1)
            index_tensor = F.normalize(self._task_index_tensors[task_name], p=2, dim=-1)

            # 코사인 유사도 계산 (내적)
            sim = torch.matmul(query, index_tensor.T).squeeze(0)  # (N,)
            task_sims[task_name] = sim

        # 가중 평균 유사도 계산
        weighted_sim = torch.zeros(len(self._indexed_speaker_ids))
        total_weight = 0.0

        for task_name, sim in task_sims.items():
            weight = self.task_weights.get(task_name, 0.0)
            weighted_sim += weight * sim
            total_weight += weight

        if total_weight > 0:
            weighted_sim /= total_weight

        # 제외할 화자 처리
        if exclude_speaker_ids:
            exclude_indices = [
                self._indexed_speaker_ids.index(sid)
                for sid in exclude_speaker_ids
                if sid in self._indexed_speaker_ids
            ]
            for idx in exclude_indices:
                weighted_sim[idx] = -float('inf')

        # Top-K 선택
        top_k = min(top_k, len(self._indexed_speaker_ids))
        top_values, top_indices = torch.topk(weighted_sim, top_k)

        # 결과 구성
        result_speaker_ids = [self._indexed_speaker_ids[i] for i in top_indices.tolist()]
        result_similarities = top_values.tolist()
        result_task_similarities = {
            task_name: [sim[idx].item() for idx in top_indices.tolist()]
            for task_name, sim in task_sims.items()
        }

        return result_speaker_ids, result_similarities, result_task_similarities

    def save(self, path: str):
        """데이터베이스를 파일로 저장"""
        save_dict = {
            'task_weights': self.task_weights,
            'speaker_ids': self.speaker_ids,
            'severities': self.severities,
            'embeddings': {
                speaker_id: {
                    task_name: emb.numpy().tolist()
                    for task_name, emb in task_embs.items()
                }
                for speaker_id, task_embs in self.embeddings.items()
            }
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(save_dict, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> 'EmbeddingDatabase':
        """파일에서 데이터베이스 로드"""
        with open(path, 'r', encoding='utf-8') as f:
            save_dict = json.load(f)

        db = cls(task_weights=save_dict['task_weights'])
        db.speaker_ids = save_dict['speaker_ids']
        db.severities = save_dict['severities']
        db.embeddings = {
            speaker_id: {
                task_name: torch.tensor(emb)
                for task_name, emb in task_embs.items()
            }
            for speaker_id, task_embs in save_dict['embeddings'].items()
        }

        return db

    def __len__(self):
        return len(self.speaker_ids)


def compute_cosine_similarity(query: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """
    코사인 유사도 계산

    Args:
        query: 쿼리 텐서, shape (D,) or (1, D) or (Q, D)
        index: 인덱스 텐서, shape (N, D)

    Returns:
        similarity: 유사도 텐서, shape (Q, N) or (N,)
    """
    if query.dim() == 1:
        query = query.unsqueeze(0)

    # L2 정규화
    query_norm = F.normalize(query, p=2, dim=-1)
    index_norm = F.normalize(index, p=2, dim=-1)

    # 코사인 유사도 (내적)
    similarity = torch.matmul(query_norm, index_norm.T)

    if similarity.shape[0] == 1:
        similarity = similarity.squeeze(0)

    return similarity


def compute_weighted_similarity(
    task_similarities: Dict[str, torch.Tensor],
    task_weights: Dict[str, float]
) -> torch.Tensor:
    """
    태스크별 유사도의 가중 평균 계산

    Args:
        task_similarities: 태스크별 유사도 딕셔너리
        task_weights: 태스크별 가중치

    Returns:
        weighted_similarity: 가중 평균 유사도
    """
    weighted_sum = None
    total_weight = 0.0

    for task_name, sim in task_similarities.items():
        weight = task_weights.get(task_name, 0.0)
        if weight > 0:
            if weighted_sum is None:
                weighted_sum = weight * sim
            else:
                weighted_sum += weight * sim
            total_weight += weight

    if weighted_sum is None or total_weight == 0:
        raise ValueError("유효한 태스크 유사도가 없습니다.")

    return weighted_sum / total_weight


def top_k_retrieval(
    similarities: torch.Tensor,
    k: int,
    exclude_indices: Optional[List[int]] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Top-K 검색

    Args:
        similarities: 유사도 텐서, shape (N,)
        k: 반환할 상위 K개
        exclude_indices: 제외할 인덱스 리스트

    Returns:
        top_indices: 상위 K개 인덱스
        top_similarities: 상위 K개 유사도
    """
    if exclude_indices:
        mask_sim = similarities.clone()
        mask_sim[exclude_indices] = -float('inf')
    else:
        mask_sim = similarities

    k = min(k, len(similarities))
    top_similarities, top_indices = torch.topk(mask_sim, k)

    return top_indices, top_similarities


def extract_embeddings_from_model(
    model,
    dataloader,
    device: str = 'cuda'
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, int]]:
    """
    모델에서 임베딩 추출

    Args:
        model: MultiTaskRetrievalModel 인스턴스
        dataloader: 데이터 로더
        device: 디바이스

    Returns:
        embeddings_dict: speaker_id -> task_name -> embedding 딕셔너리
        severities_dict: speaker_id -> severity 딕셔너리
    """
    model.eval()
    model.to(device)

    embeddings_dict = {}
    severities_dict = {}

    with torch.no_grad():
        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, severities, speaker_ids = batch

            # 패딩 처리 (model._shared_step과 동일한 로직)
            paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=device)
            word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=device)

            # Paragraph 패딩
            max_paragraph_segments = max(paragraph_lengths)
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
            max_word_windows = max(word_lengths)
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

            # Forward pass with embeddings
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

    return embeddings_dict, severities_dict


def build_database_from_model(
    model,
    dataloader,
    task_weights: Dict[str, float] = None,
    device: str = 'cuda'
) -> EmbeddingDatabase:
    """
    모델과 데이터로더에서 검색 데이터베이스 구축

    Args:
        model: MultiTaskRetrievalModel 인스턴스
        dataloader: 데이터 로더
        task_weights: 태스크별 가중치
        device: 디바이스

    Returns:
        db: 구축된 EmbeddingDatabase
    """
    embeddings_dict, severities_dict = extract_embeddings_from_model(
        model, dataloader, device
    )

    db = EmbeddingDatabase(task_weights=task_weights)

    for speaker_id, task_embs in embeddings_dict.items():
        severity = severities_dict.get(speaker_id)
        db.add_embedding(speaker_id, task_embs, severity)

    db.build_index()

    return db


def evaluate_retrieval(
    query_db: EmbeddingDatabase,
    index_db: EmbeddingDatabase,
    clinical_similarity_fn=None,
    top_k_list: List[int] = [1, 5, 10],
    exclude_same_speaker: bool = True
) -> Dict[str, float]:
    """
    검색 성능 평가

    Args:
        query_db: 쿼리 화자 데이터베이스
        index_db: 검색 대상 데이터베이스
        clinical_similarity_fn: 임상 유사도 계산 함수 (선택적)
        top_k_list: 평가할 K 값 리스트
        exclude_same_speaker: 같은 화자 제외 여부

    Returns:
        metrics: 평가 지표 딕셔너리
    """
    metrics = defaultdict(list)

    for query_speaker_id in query_db.speaker_ids:
        query_embs = query_db.embeddings[query_speaker_id]

        exclude_ids = [query_speaker_id] if exclude_same_speaker else None
        retrieved_ids, similarities, task_sims = index_db.search(
            query_embs, top_k=max(top_k_list), exclude_speaker_ids=exclude_ids
        )

        # 검색 결과 기록
        result = RetrievalResult(
            query_speaker_id=query_speaker_id,
            retrieved_speaker_ids=retrieved_ids,
            similarities=similarities,
            task_similarities=task_sims,
            query_severity=query_db.severities.get(query_speaker_id),
            retrieved_severities=[index_db.severities.get(sid) for sid in retrieved_ids]
        )

        # Precision@K 계산 (심각도 기반)
        query_severity = result.query_severity
        if query_severity is not None:
            for k in top_k_list:
                top_k_severities = result.retrieved_severities[:k]
                same_severity_count = sum(1 for s in top_k_severities if s == query_severity)
                precision_at_k = same_severity_count / k
                metrics[f'precision_at_{k}_same_severity'].append(precision_at_k)

        # 임상 유사도 기반 평가 (선택적)
        if clinical_similarity_fn is not None:
            for k in top_k_list:
                clinical_sims = [
                    clinical_similarity_fn(query_speaker_id, rid)
                    for rid in retrieved_ids[:k]
                ]
                avg_clinical_sim = np.mean(clinical_sims)
                metrics[f'avg_clinical_sim_at_{k}'].append(avg_clinical_sim)

    # 평균 계산
    final_metrics = {
        key: np.mean(values) for key, values in metrics.items()
    }

    return final_metrics


def compute_spearman_correlation(
    embedding_similarities: List[float],
    clinical_similarities: List[float]
) -> float:
    """
    임베딩 유사도와 임상 유사도 간의 Spearman 상관계수 계산

    Args:
        embedding_similarities: 임베딩 기반 유사도 리스트
        clinical_similarities: 임상 기반 유사도 리스트

    Returns:
        correlation: Spearman 상관계수
    """
    from scipy.stats import spearmanr

    corr, p_value = spearmanr(embedding_similarities, clinical_similarities)
    return corr
