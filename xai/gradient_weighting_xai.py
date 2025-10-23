"""
Gradient-based Task Weighting XAI

Loss gradient의 크기로 각 태스크의 중요도를 측정
재현 가능하고 매우 빠른 태스크 중요도 분석
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm


class GradientTaskWeighting:
    """
    Gradient 기반 태스크 가중치 분석 클래스

    각 태스크 임베딩에 대한 loss gradient의 크기로 중요도 측정
    - 재현성: 100% (완전히 결정적)
    - 속도: 매우 빠름 (1 forward + 1 backward)
    - 해석: gradient 크기 = 예측에 대한 민감도
    """

    def __init__(self, model):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
        """
        self.model = model
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']

    def compute_task_gradient_importance(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        target_class: Optional[int] = None,
        device: str = 'cuda'
    ) -> Dict:
        """
        단일 샘플의 태스크별 gradient 중요도 계산

        Args:
            샘플 데이터
            target_class: 목표 클래스 (None이면 예측 클래스 사용)
            device: 디바이스

        Returns:
            태스크별 gradient 기반 중요도
        """
        self.model.to(device)
        self.model.train()  # Gradient 계산을 위해 train 모드

        # 배치 차원 추가
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        # Forward pass로 태스크 임베딩 추출
        logits, explanations = self.model(
            paragraph_audios_batch, paragraph_lengths,
            word_audios_batch, word_lengths,
            ddk_audios_batch, mpt_audios_batch,
            return_explanations=True
        )

        # 예측 클래스 결정
        if target_class is None:
            target_class = torch.argmax(logits, dim=-1).item()

        # 태스크 임베딩에 grad 활성화
        task_embeddings = explanations['task_embeddings']
        for task_name in self.task_names:
            task_embeddings[task_name].requires_grad_(True)

        # Loss 계산
        target_logit = logits[0, target_class]

        # 각 태스크 임베딩에 대한 gradient 계산
        task_gradients = {}

        for task_name in self.task_names:
            # Gradient 계산
            grad = torch.autograd.grad(
                target_logit,
                task_embeddings[task_name],
                retain_graph=True,
                create_graph=False
            )[0]  # (1, 256)

            # Gradient 통계
            grad_np = grad.squeeze(0).detach().cpu().numpy()  # (256,)

            task_gradients[task_name] = {
                'gradient_norm': float(torch.norm(grad).item()),
                'gradient_mean': float(torch.mean(torch.abs(grad)).item()),
                'gradient_std': float(torch.std(grad).item()),
                'gradient_max': float(torch.max(torch.abs(grad)).item())
            }

        # 상대적 중요도 계산 (정규화)
        total_norm = sum(g['gradient_norm'] for g in task_gradients.values())
        for task_name in self.task_names:
            task_gradients[task_name]['relative_importance'] = (
                task_gradients[task_name]['gradient_norm'] / total_norm
                if total_norm > 0 else 0.0
            )

        # 중요도 순위
        ranking = sorted(
            task_gradients.items(),
            key=lambda x: x[1]['gradient_norm'],
            reverse=True
        )

        result = {
            'target_class': target_class,
            'task_gradients': task_gradients,
            'importance_ranking': [(task, grad['gradient_norm']) for task, grad in ranking]
        }

        # 모델을 다시 eval 모드로
        self.model.eval()

        return result

    def analyze_batch(
        self,
        dataloader,
        max_samples: int = 100,
        device: str = 'cuda'
    ) -> Dict:
        """
        배치 데이터의 gradient 기반 중요도 분석

        Args:
            dataloader: 데이터로더
            max_samples: 최대 분석 샘플 수
            device: 디바이스

        Returns:
            배치 분석 결과
        """
        self.model.to(device)

        all_gradients = {task: [] for task in self.task_names}
        all_labels = []
        all_predictions = []

        sample_count = 0

        print(f"\n⚡ Gradient Weighting 분석 시작 (최대 {max_samples}개 샘플)...")

        for batch in tqdm(dataloader, desc="Gradient 분석"):
            if sample_count >= max_samples:
                break

            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

            # 배치의 각 샘플에 대해 처리
            batch_size = len(y)
            for i in range(batch_size):
                if sample_count >= max_samples:
                    break

                # 단일 샘플 추출
                para_sample = [paragraph_audios_list[i]]
                word_sample = [word_audios_list[i]]
                ddk_sample = [ddk_audios[i]]
                mpt_sample = [mpt_audios[i]]

                paragraph_length = len(paragraph_audios_list[i])
                word_length = len(word_audios_list[i])

                # Padding
                para_tensor = torch.stack(para_sample[0]) if len(para_sample[0]) > 0 else torch.zeros(1, 80, 3000)
                word_tensor = torch.stack(word_sample[0]) if len(word_sample[0]) > 0 else torch.zeros(1, 80, 3000)
                ddk_tensor = torch.stack(ddk_sample[0]) if len(ddk_sample[0]) > 0 else torch.zeros(4, 80, 3000)
                mpt_tensor = torch.stack(mpt_sample[0]) if len(mpt_sample[0]) > 0 else torch.zeros(3, 80, 3000)

                # Gradient 중요도 계산
                try:
                    grad_result = self.compute_task_gradient_importance(
                        para_tensor, paragraph_length,
                        word_tensor, word_length,
                        ddk_tensor, mpt_tensor,
                        device=device
                    )

                    # 결과 저장
                    for task_name in self.task_names:
                        all_gradients[task_name].append(
                            grad_result['task_gradients'][task_name]['gradient_norm']
                        )

                    all_labels.append(y[i].item())
                    all_predictions.append(grad_result['target_class'])

                    sample_count += 1

                except Exception as e:
                    print(f"⚠️  샘플 {sample_count} 분석 실패: {str(e)}")
                    continue

        print(f"✅ Gradient Weighting 분석 완료: {sample_count}개 샘플")

        # 전체 통계 계산
        task_statistics = {}
        for task_name in self.task_names:
            if len(all_gradients[task_name]) > 0:
                gradients_array = np.array(all_gradients[task_name])
                task_statistics[task_name] = {
                    'mean': float(np.mean(gradients_array)),
                    'std': float(np.std(gradients_array)),
                    'min': float(np.min(gradients_array)),
                    'max': float(np.max(gradients_array))
                }
            else:
                task_statistics[task_name] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'min': 0.0,
                    'max': 0.0
                }

        result = {
            'task_statistics': task_statistics,
            'n_samples': sample_count,
            'all_gradients': all_gradients,
            'labels': all_labels,
            'predictions': all_predictions
        }

        return result

    def compute_global_importance(
        self,
        batch_results: Dict,
        class_names: Optional[List[str]] = None
    ) -> Dict:
        """
        클래스별 전역 gradient 중요도 계산

        Args:
            batch_results: analyze_batch()의 결과
            class_names: 클래스 이름 리스트

        Returns:
            클래스별 태스크 중요도
        """
        all_gradients = batch_results['all_gradients']
        labels = batch_results['labels']
        predictions = batch_results['predictions']

        n_classes = max(max(labels), max(predictions)) + 1

        if class_names is None:
            class_names = [f"Class_{i}" for i in range(n_classes)]

        # 클래스별 gradient 중요도
        class_specific_importance = {}

        for class_idx in range(n_classes):
            class_indices = [i for i, pred in enumerate(predictions) if pred == class_idx]

            if len(class_indices) == 0:
                continue

            class_importance = {}
            for task_name in self.task_names:
                if len(all_gradients[task_name]) == 0:
                    class_importance[task_name] = {
                        'mean': 0.0,
                        'std': 0.0
                    }
                    continue

                gradients_array = np.array(all_gradients[task_name])
                class_gradients = gradients_array[class_indices]

                class_importance[task_name] = {
                    'mean': float(np.mean(class_gradients)),
                    'std': float(np.std(class_gradients))
                }

            class_specific_importance[class_names[class_idx]] = class_importance

        # 전체 평균 중요도
        task_avg_importance = {}
        for task_name in self.task_names:
            if len(all_gradients[task_name]) > 0:
                task_avg_importance[task_name] = float(np.mean(all_gradients[task_name]))
            else:
                task_avg_importance[task_name] = 0.0

        # 중요도 랭킹
        task_ranking = sorted(
            task_avg_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )

        result = {
            'class_specific_importance': class_specific_importance,
            'task_ranking': task_ranking,
            'task_avg_importance': task_avg_importance
        }

        return result
