"""
Ordinal-Aware Contrastive Loss

심각도의 순서형(ordinal) 특성을 반영한 Contrastive Loss
- 같은 클래스: Positive (가깝게)
- 인접 클래스 (거리 1): Weak Negative (약간 멀게)
- 먼 클래스 (거리 2): Strong Negative (많이 멀게)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalContrastiveLoss(nn.Module):
    """
    Ordinal-Aware Supervised Contrastive Loss

    심각도 라벨 간의 거리를 반영하여 임베딩 공간을 학습:
    - NORMAL(0) ↔ MILD-MODERATE(1): 거리 1 (Weak Negative)
    - NORMAL(0) ↔ SEVERE(2): 거리 2 (Strong Negative)
    - MILD-MODERATE(1) ↔ SEVERE(2): 거리 1 (Weak Negative)
    """

    def __init__(self, temperature=0.07, base_temperature=0.07, max_distance=2):
        """
        Args:
            temperature: Softmax temperature (낮을수록 hard negative에 집중)
            base_temperature: Base temperature for scaling
            max_distance: 라벨 간 최대 거리 (3-class 분류의 경우 2)
        """
        super(OrdinalContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.max_distance = max_distance

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: L2 정규화된 임베딩, shape (B, D)
            labels: 심각도 라벨, shape (B,) - 값: 0, 1, 2

        Returns:
            loss: Ordinal-aware contrastive loss
        """
        device = embeddings.device
        batch_size = embeddings.shape[0]

        # 배치 크기가 너무 작으면 loss 계산 불가
        if batch_size < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)

        # L2 정규화 (이미 정규화되어 있어도 안전을 위해)
        embeddings = F.normalize(embeddings, p=2, dim=1)

        # 코사인 유사도 행렬 계산: (B, B)
        similarity_matrix = torch.matmul(embeddings, embeddings.T)

        # 라벨 거리 행렬 계산: |label_i - label_j|
        labels = labels.contiguous().view(-1, 1)
        label_distance = torch.abs(labels - labels.T).float()  # (B, B)

        # Positive mask: 같은 라벨 (거리 0)
        positive_mask = (label_distance == 0).float()

        # 자기 자신 제외
        self_mask = torch.eye(batch_size, device=device)
        positive_mask = positive_mask - self_mask

        # Negative mask: 다른 라벨 (거리 > 0)
        negative_mask = (label_distance > 0).float()

        # 거리 기반 가중치: 거리가 멀수록 더 강한 negative
        # 거리 1: weight = 0.5, 거리 2: weight = 1.0
        distance_weights = label_distance / self.max_distance

        # 유사도를 temperature로 스케일링
        anchor_dot_contrast = similarity_matrix / self.temperature

        # 수치 안정성을 위해 최대값 빼기
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # Positive가 있는 샘플만 loss 계산
        # 각 샘플에 대해 positive가 하나 이상 있어야 함
        positive_count = positive_mask.sum(dim=1)
        valid_samples = (positive_count > 0)

        if not valid_samples.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        # exp(similarity) 계산
        exp_logits = torch.exp(logits)

        # Negative에 거리 가중치 적용
        # 거리가 먼 negative는 더 강하게 밀어냄
        weighted_negative = exp_logits * negative_mask * (1 + distance_weights)

        # 분모: 모든 negative의 가중합 + 현재 positive
        # SupCon 스타일: 각 positive에 대해 별도로 계산
        log_prob_sum = torch.zeros(batch_size, device=device)

        for i in range(batch_size):
            if not valid_samples[i]:
                continue

            # 현재 샘플의 positive 인덱스들
            pos_indices = torch.where(positive_mask[i] > 0)[0]

            for pos_idx in pos_indices:
                # 분자: exp(sim(anchor, positive))
                numerator = exp_logits[i, pos_idx]

                # 분모: exp(sim(anchor, positive)) + sum(weighted_negative)
                denominator = numerator + weighted_negative[i].sum()

                # log probability
                log_prob_sum[i] += torch.log(numerator / (denominator + 1e-8))

        # 각 샘플의 positive 수로 나누어 평균
        loss = -log_prob_sum[valid_samples] / positive_count[valid_samples].clamp(min=1)

        # 전체 평균
        loss = loss.mean()

        return loss


class MultiTaskOrdinalContrastiveLoss(nn.Module):
    """
    태스크별 Ordinal Contrastive Loss를 가중 평균하는 손실 함수

    각 태스크(DDK, MPT, 문단, 단어)에 대해 개별 contrastive loss를 계산하고
    가중 평균으로 최종 손실 계산
    """

    def __init__(self, temperature=0.07, task_weights=None):
        """
        Args:
            temperature: Contrastive loss temperature
            task_weights: 태스크별 가중치 딕셔너리
                         기본값: {'paragraph': 0.3, 'word': 0.2, 'ddk': 0.3, 'mpt': 0.2}
        """
        super(MultiTaskOrdinalContrastiveLoss, self).__init__()

        self.contrastive_loss = OrdinalContrastiveLoss(temperature=temperature)

        if task_weights is None:
            task_weights = {
                'paragraph': 0.3,
                'word': 0.2,
                'ddk': 0.3,
                'mpt': 0.2
            }
        self.task_weights = task_weights

    def forward(self, task_embeddings, labels):
        """
        Args:
            task_embeddings: 태스크별 임베딩 딕셔너리
                           {'paragraph': (B, D), 'word': (B, D), 'ddk': (B, D), 'mpt': (B, D)}
            labels: 심각도 라벨, shape (B,)

        Returns:
            total_loss: 가중 평균 contrastive loss
            task_losses: 태스크별 loss 딕셔너리
        """
        task_losses = {}
        total_loss = 0.0

        for task_name, embeddings in task_embeddings.items():
            if task_name in self.task_weights:
                loss = self.contrastive_loss(embeddings, labels)
                task_losses[task_name] = loss
                total_loss += self.task_weights[task_name] * loss

        return total_loss, task_losses


class HybridLoss(nn.Module):
    """
    Classification Loss + Ordinal Contrastive Loss 결합

    검색 + 분류 하이브리드 모델을 위한 손실 함수
    """

    def __init__(
        self,
        temperature=0.07,
        contrastive_weight=0.5,
        classification_weight=0.5,
        task_weights=None,
        class_weights=None
    ):
        """
        Args:
            temperature: Contrastive loss temperature
            contrastive_weight: Contrastive loss 가중치 (α)
            classification_weight: Classification loss 가중치 (β)
            task_weights: 태스크별 contrastive loss 가중치
            class_weights: 클래스별 가중치 (불균형 처리)
        """
        super(HybridLoss, self).__init__()

        self.contrastive_weight = contrastive_weight
        self.classification_weight = classification_weight

        self.contrastive_loss = MultiTaskOrdinalContrastiveLoss(
            temperature=temperature,
            task_weights=task_weights
        )

        if class_weights is not None:
            self.classification_loss = nn.CrossEntropyLoss(weight=class_weights)
        else:
            self.classification_loss = nn.CrossEntropyLoss()

    def update_class_weights(self, class_weights):
        """클래스 가중치 업데이트"""
        self.classification_loss = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, task_embeddings, logits, labels):
        """
        Args:
            task_embeddings: 태스크별 임베딩 딕셔너리
            logits: 분류기 출력, shape (B, n_classes)
            labels: 심각도 라벨, shape (B,)

        Returns:
            total_loss: α × contrastive_loss + β × classification_loss
            loss_dict: 개별 손실 딕셔너리
        """
        # Contrastive Loss
        contrastive_loss, task_losses = self.contrastive_loss(task_embeddings, labels)

        # Classification Loss
        cls_loss = self.classification_loss(logits, labels)

        # Total Loss
        total_loss = (
            self.contrastive_weight * contrastive_loss +
            self.classification_weight * cls_loss
        )

        loss_dict = {
            'total_loss': total_loss,
            'contrastive_loss': contrastive_loss,
            'classification_loss': cls_loss,
            'task_losses': task_losses
        }

        return total_loss, loss_dict
