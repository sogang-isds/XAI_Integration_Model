"""
Multi-Level Retrieval Module

유사 음성 검색 + 심각도 분류 하이브리드 모델
"""

from training.multi_task_fusion.multi_level_retrieval.whisper_multitask_retrieval import (
    MultiTaskRetrievalModel,
    TaskSpecificPostProcessing,
    EmbeddingProjectionHead
)

from training.multi_task_fusion.multi_level_retrieval.ordinal_contrastive_loss import (
    OrdinalContrastiveLoss,
    MultiTaskOrdinalContrastiveLoss,
    HybridLoss
)

from training.multi_task_fusion.multi_level_retrieval.retrieval_utils import (
    EmbeddingDatabase,
    RetrievalResult,
    compute_cosine_similarity,
    compute_weighted_similarity,
    top_k_retrieval,
    extract_embeddings_from_model,
    build_database_from_model,
    evaluate_retrieval,
    compute_spearman_correlation
)

__all__ = [
    # Model
    'MultiTaskRetrievalModel',
    'TaskSpecificPostProcessing',
    'EmbeddingProjectionHead',

    # Loss
    'OrdinalContrastiveLoss',
    'MultiTaskOrdinalContrastiveLoss',
    'HybridLoss',

    # Retrieval Utils
    'EmbeddingDatabase',
    'RetrievalResult',
    'compute_cosine_similarity',
    'compute_weighted_similarity',
    'top_k_retrieval',
    'extract_embeddings_from_model',
    'build_database_from_model',
    'evaluate_retrieval',
    'compute_spearman_correlation'
]
