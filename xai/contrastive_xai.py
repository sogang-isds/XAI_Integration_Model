"""
Contrastive XAI

대조적 관점에서 모델 예측을 설명:
- Counterfactual Explanations: "만약 X가 Y였다면?"
- 클래스 간 차별화 요인 분석
- 오분류 패턴 분석
- 결정 경계 분석
- 프로토타입 비교
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


class ContrastiveXAI:
    """
    대조 분석(Contrastive Analysis) 기반 XAI 클래스

    예측에 대한 "왜?"를 대조적 관점에서 설명:
    - 무엇이 다르면 예측이 바뀌는가?
    - 클래스 간 차이점은 무엇인가?
    - 오분류 원인은 무엇인가?
    """

    def __init__(self, model):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
        """
        self.model = model
        self.model.eval()
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']
        self.severity_names = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

    def generate_counterfactuals(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        target_class: int,
        max_iterations: int = 100,
        learning_rate: float = 0.01,
        lambda_l2: float = 0.1,
        device: str = 'cuda'
    ) -> Dict:
        """
        Counterfactual Explanation 생성

        "어떤 태스크를 어떻게 변경하면 예측이 target_class로 바뀌는가?"

        Args:
            샘플 데이터
            target_class: 목표 클래스 (예: NORMAL → SEVERE로 바꾸고 싶으면 2)
            max_iterations: 최대 반복 횟수
            learning_rate: 학습률
            lambda_l2: L2 정규화 계수 (변경량 최소화)
            device: 디바이스

        Returns:
            counterfactual 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        # 배치 차원 추가
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        # 원본 예측
        with torch.no_grad():
            logits_original, explanations_original = self.model(
                paragraph_audios_batch, paragraph_lengths,
                word_audios_batch, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                return_explanations=True
            )
            probs_original = torch.softmax(logits_original, dim=-1)
            pred_original = torch.argmax(probs_original, dim=-1).item()

            # 원본 태스크 임베딩
            original_embeddings = {
                task: emb.clone().detach()
                for task, emb in explanations_original['task_embeddings'].items()
            }

        # Counterfactual 임베딩 초기화 (원본으로부터 시작)
        cf_embeddings = {
            task: emb.clone().requires_grad_(True)
            for task, emb in original_embeddings.items()
        }

        # Optimizer
        optimizer = torch.optim.Adam(cf_embeddings.values(), lr=learning_rate)

        # 반복 최적화
        history = []
        best_cf = None
        best_distance = float('inf')

        for iteration in range(max_iterations):
            optimizer.zero_grad()

            # Counterfactual 임베딩으로 forward
            fused_embedding = torch.cat([
                cf_embeddings['paragraph'],
                cf_embeddings['word'],
                cf_embeddings['ddk'],
                cf_embeddings['mpt']
            ], dim=1)

            fused_features = self.model.fusion_layer(fused_embedding)
            logits_cf = self.model.classifier(fused_features)
            probs_cf = torch.softmax(logits_cf, dim=-1)

            # Loss 계산
            # 1. Target class 확률 최대화
            target_loss = -torch.log(probs_cf[0, target_class] + 1e-8)

            # 2. 변경량 최소화 (L2 distance)
            distance_loss = sum(
                torch.norm(cf_embeddings[task] - original_embeddings[task])
                for task in self.task_names
            )

            total_loss = target_loss + lambda_l2 * distance_loss

            # Backward
            total_loss.backward()
            optimizer.step()

            # 진행 상황 기록
            with torch.no_grad():
                pred_cf = torch.argmax(probs_cf, dim=-1).item()
                distance = distance_loss.item()

                history.append({
                    'iteration': iteration,
                    'prediction': pred_cf,
                    'target_prob': probs_cf[0, target_class].item(),
                    'distance': distance,
                    'loss': total_loss.item()
                })

                # 목표 달성 시 최소 거리 업데이트
                if pred_cf == target_class and distance < best_distance:
                    best_distance = distance
                    best_cf = {
                        task: emb.clone().detach()
                        for task, emb in cf_embeddings.items()
                    }

        # 결과 정리
        if best_cf is not None:
            # 최적 counterfactual로 최종 예측
            with torch.no_grad():
                fused_embedding = torch.cat([
                    best_cf['paragraph'],
                    best_cf['word'],
                    best_cf['ddk'],
                    best_cf['mpt']
                ], dim=1)
                fused_features = self.model.fusion_layer(fused_embedding)
                logits_final = self.model.classifier(fused_features)
                probs_final = torch.softmax(logits_final, dim=-1)

            # 태스크별 변경량
            task_changes = {
                task: {
                    'l2_distance': float(torch.norm(best_cf[task] - original_embeddings[task]).item()),
                    'relative_change': float(
                        torch.norm(best_cf[task] - original_embeddings[task]).item() /
                        (torch.norm(original_embeddings[task]).item() + 1e-8)
                    )
                }
                for task in self.task_names
            }

            # 가장 많이 변경된 태스크 순위
            task_ranking = sorted(
                task_changes.items(),
                key=lambda x: x[1]['relative_change'],
                reverse=True
            )

            result = {
                'success': True,
                'original_prediction': pred_original,
                'target_class': target_class,
                'final_prediction': int(torch.argmax(probs_final, dim=-1).item()),
                'original_probs': probs_original.squeeze(0).cpu().numpy().tolist(),
                'final_probs': probs_final.squeeze(0).cpu().numpy().tolist(),
                'total_distance': best_distance,
                'task_changes': task_changes,
                'most_critical_tasks': [
                    (task, changes['relative_change'])
                    for task, changes in task_ranking
                ],
                'optimization_history': history
            }
        else:
            result = {
                'success': False,
                'original_prediction': pred_original,
                'target_class': target_class,
                'message': f'Could not find counterfactual within {max_iterations} iterations',
                'optimization_history': history
            }

        return result

    @torch.no_grad()
    def analyze_class_discrimination(
        self,
        dataloader,
        device: str = 'cuda',
        max_samples_per_class: Optional[int] = None
    ) -> Dict:
        """
        클래스 간 차별화 요인 분석

        "NORMAL과 SEVERE를 구분하는 가장 중요한 태스크는?"

        Args:
            dataloader: 데이터로더
            device: 디바이스
            max_samples_per_class: 클래스당 최대 샘플 수

        Returns:
            클래스 차별화 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        # 클래스별 임베딩 수집
        class_embeddings = {
            0: {task: [] for task in self.task_names},
            1: {task: [] for task in self.task_names},
            2: {task: [] for task in self.task_names}
        }
        class_samples = {0: 0, 1: 0, 2: 0}

        print("🔍 클래스별 임베딩 수집 중...")

        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch
            batch_size = len(y)

            for i in range(batch_size):
                class_label = y[i].item()

                # 샘플 수 제한 체크
                if max_samples_per_class and class_samples[class_label] >= max_samples_per_class:
                    continue

                # 개별 샘플 추출 및 패딩
                paragraph_audio = self._pad_audio_list(paragraph_audios_list[i])
                word_audio = self._pad_audio_list(word_audios_list[i])
                ddk_audio = self._pad_audio_list(ddk_audios[i])
                mpt_audio = self._pad_audio_list(mpt_audios[i])

                paragraph_length = len(paragraph_audios_list[i])
                word_length = len(word_audios_list[i])

                # 배치 차원 추가
                paragraph_batch = paragraph_audio.unsqueeze(0).to(device)
                word_batch = word_audio.unsqueeze(0).to(device)
                ddk_batch = ddk_audio.unsqueeze(0).to(device)
                mpt_batch = mpt_audio.unsqueeze(0).to(device)
                paragraph_lengths = torch.tensor([paragraph_length], device=device)
                word_lengths = torch.tensor([word_length], device=device)

                # 임베딩 추출
                _, explanations = self.model(
                    paragraph_batch, paragraph_lengths,
                    word_batch, word_lengths,
                    ddk_batch, mpt_batch,
                    return_explanations=True
                )

                # 클래스별로 저장
                for task in self.task_names:
                    embedding = explanations['task_embeddings'][task].squeeze(0).cpu().numpy()
                    class_embeddings[class_label][task].append(embedding)

                class_samples[class_label] += 1

        print(f"✅ 수집 완료: {class_samples}")

        # 클래스별 평균 임베딩 계산
        class_centroids = {}
        for class_id in [0, 1, 2]:
            class_centroids[class_id] = {
                task: np.mean(class_embeddings[class_id][task], axis=0)
                if len(class_embeddings[class_id][task]) > 0 else None
                for task in self.task_names
            }

        # 클래스 쌍 간 차별화 요인 계산
        discrimination_results = {}

        for class_a in [0, 1, 2]:
            for class_b in [0, 1, 2]:
                if class_a >= class_b:
                    continue

                pair_name = f"{self.severity_names[class_a]}_vs_{self.severity_names[class_b]}"

                # 태스크별 차별화 점수 (L2 distance)
                task_discrimination = {}
                for task in self.task_names:
                    if class_centroids[class_a][task] is not None and class_centroids[class_b][task] is not None:
                        distance = np.linalg.norm(
                            class_centroids[class_a][task] - class_centroids[class_b][task]
                        )
                        task_discrimination[task] = float(distance)
                    else:
                        task_discrimination[task] = 0.0

                # 정규화 (합이 1이 되도록)
                total_distance = sum(task_discrimination.values())
                if total_distance > 0:
                    task_discrimination = {
                        task: score / total_distance
                        for task, score in task_discrimination.items()
                    }

                # 순위 매기기
                ranking = sorted(
                    task_discrimination.items(),
                    key=lambda x: x[1],
                    reverse=True
                )

                discrimination_results[pair_name] = {
                    'task_scores': task_discrimination,
                    'ranking': ranking
                }

        result = {
            'class_centroids': {
                self.severity_names[class_id]: {
                    task: centroid.tolist() if centroid is not None else None
                    for task, centroid in centroids.items()
                }
                for class_id, centroids in class_centroids.items()
            },
            'discrimination_analysis': discrimination_results,
            'samples_per_class': class_samples
        }

        return result

    @torch.no_grad()
    def analyze_misclassification_patterns(
        self,
        dataloader,
        device: str = 'cuda'
    ) -> Dict:
        """
        오분류 패턴 분석

        "모델이 MILD를 SEVERE로 오분류하는 이유는?"

        Args:
            dataloader: 데이터로더
            device: 디바이스

        Returns:
            오분류 패턴 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        # 오분류 및 정분류 샘플 수집
        misclassified_samples = []
        correctly_classified_samples = []

        # Confusion matrix 초기화
        confusion_matrix = np.zeros((3, 3), dtype=int)

        print("🔍 오분류 샘플 탐색 중...")

        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch
            batch_size = len(y)

            for i in range(batch_size):
                # 개별 샘플 추출 및 패딩
                paragraph_audio = self._pad_audio_list(paragraph_audios_list[i])
                word_audio = self._pad_audio_list(word_audios_list[i])
                ddk_audio = self._pad_audio_list(ddk_audios[i])
                mpt_audio = self._pad_audio_list(mpt_audios[i])

                paragraph_length = len(paragraph_audios_list[i])
                word_length = len(word_audios_list[i])

                # 배치 차원 추가
                paragraph_batch = paragraph_audio.unsqueeze(0).to(device)
                word_batch = word_audio.unsqueeze(0).to(device)
                ddk_batch = ddk_audio.unsqueeze(0).to(device)
                mpt_batch = mpt_audio.unsqueeze(0).to(device)
                paragraph_lengths = torch.tensor([paragraph_length], device=device)
                word_lengths = torch.tensor([word_length], device=device)

                # 예측
                logits, explanations = self.model(
                    paragraph_batch, paragraph_lengths,
                    word_batch, word_lengths,
                    ddk_batch, mpt_batch,
                    return_explanations=True
                )

                probs = torch.softmax(logits, dim=-1)
                pred = torch.argmax(probs, dim=-1).item()
                true_label = y[i].item()

                # Confusion matrix 업데이트
                confusion_matrix[true_label, pred] += 1

                # 샘플 정보 저장
                sample_info = {
                    'speaker_id': speaker_ids[i],
                    'true_label': true_label,
                    'prediction': pred,
                    'probabilities': probs.squeeze(0).cpu().numpy(),
                    'attention_weights': {
                        task: weights.squeeze(0).cpu().numpy()
                        for task, weights in explanations['attention_weights'].items()
                    }
                }

                if pred != true_label:
                    misclassified_samples.append(sample_info)
                else:
                    correctly_classified_samples.append(sample_info)

        print(f"✅ 총 {len(misclassified_samples)}개 오분류 발견")

        # 오분류 타입별 패턴 분석
        misclass_patterns = {}

        for true_class in [0, 1, 2]:
            for pred_class in [0, 1, 2]:
                if true_class == pred_class:
                    continue

                # 해당 오분류 타입의 샘플들
                type_samples = [
                    s for s in misclassified_samples
                    if s['true_label'] == true_class and s['prediction'] == pred_class
                ]

                if len(type_samples) == 0:
                    continue

                pattern_name = f"{self.severity_names[true_class]}_to_{self.severity_names[pred_class]}"

                # Attention 패턴 평균 (가변 길이 고려)
                avg_attention = {}
                task_avg_weights = {}

                for task in self.task_names:
                    if task in ['ddk', 'mpt']:
                        # 고정 길이 태스크: 배열 평균
                        avg_attention[task] = np.mean(
                            [s['attention_weights'][task] for s in type_samples], axis=0
                        )
                        task_avg_weights[task] = float(np.mean(avg_attention[task]))
                    else:
                        # 가변 길이 태스크 (paragraph, word): 전체 평균
                        all_weights = []
                        for s in type_samples:
                            weights = s['attention_weights'][task]
                            if isinstance(weights, np.ndarray):
                                all_weights.extend(weights.flatten())
                            else:
                                all_weights.append(weights)
                        task_avg_weights[task] = float(np.mean(all_weights)) if all_weights else 0.0
                        avg_attention[task] = task_avg_weights[task]  # 스칼라 값 저장

                # 가장 의심되는 태스크 (정분류와 비교)
                # 동일 true_label을 가진 정분류 샘플의 attention
                correct_same_class = [
                    s for s in correctly_classified_samples
                    if s['true_label'] == true_class
                ]

                if len(correct_same_class) > 0:
                    # 각 태스크별로 평균 계산 (가변 길이 고려)
                    correct_avg_attention = {}
                    for task in self.task_names:
                        if task in ['ddk', 'mpt']:
                            # 고정 길이 태스크: 직접 평균
                            correct_avg_attention[task] = np.mean(
                                [s['attention_weights'][task] for s in correct_same_class], axis=0
                            )
                        else:
                            # 가변 길이 태스크 (paragraph, word): 전체 평균만 계산
                            all_weights = []
                            for s in correct_same_class:
                                weights = s['attention_weights'][task]
                                if isinstance(weights, np.ndarray):
                                    all_weights.extend(weights.flatten())
                                else:
                                    all_weights.append(weights)
                            correct_avg_attention[task] = np.mean(all_weights) if all_weights else 0.0

                    # Attention 차이 (오분류 - 정분류)
                    attention_diff = {}
                    for task in self.task_names:
                        if task in ['ddk', 'mpt']:
                            # 고정 길이: 배열 평균
                            misclass_mean = np.mean(avg_attention[task])
                            correct_mean = np.mean(correct_avg_attention[task])
                        else:
                            # 가변 길이: 이미 스칼라
                            misclass_mean = np.mean(avg_attention[task])
                            correct_mean = correct_avg_attention[task]

                        attention_diff[task] = float(misclass_mean - correct_mean)

                    # 차이가 큰 태스크 순위
                    suspect_tasks = sorted(
                        attention_diff.items(),
                        key=lambda x: abs(x[1]),
                        reverse=True
                    )
                else:
                    attention_diff = None
                    suspect_tasks = None

                misclass_patterns[pattern_name] = {
                    'num_samples': len(type_samples),
                    'avg_task_attention': task_avg_weights,
                    'attention_diff_from_correct': attention_diff,
                    'suspect_tasks': suspect_tasks,
                    'sample_ids': [s['speaker_id'] for s in type_samples]
                }

        result = {
            'confusion_matrix': confusion_matrix.tolist(),
            'total_misclassified': len(misclassified_samples),
            'total_correctly_classified': len(correctly_classified_samples),
            'misclassification_patterns': misclass_patterns
        }

        return result

    def _pad_audio_list(self, audio_list: List[torch.Tensor]) -> torch.Tensor:
        """오디오 리스트를 텐서로 변환 (패딩 적용)"""
        if isinstance(audio_list, torch.Tensor):
            return audio_list

        max_len = max(audio.size(0) for audio in audio_list)
        padded_list = []

        for audio in audio_list:
            if audio.size(0) < max_len:
                pad_len = max_len - audio.size(0)
                audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
            padded_list.append(audio)

        return torch.stack(padded_list)

    @torch.no_grad()
    def analyze_decision_boundary(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        num_steps: int = 20,
        device: str = 'cuda'
    ) -> Dict:
        """
        결정 경계 분석

        "각 태스크를 조금씩 변경할 때 예측이 언제 바뀌는가?"

        Args:
            샘플 데이터
            num_steps: 각 태스크별 변경 스텝 수
            device: 디바이스

        Returns:
            결정 경계 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        # 배치 차원 추가
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        # 원본 예측
        logits_original, explanations_original = self.model(
            paragraph_audios_batch, paragraph_lengths,
            word_audios_batch, word_lengths,
            ddk_audios_batch, mpt_audios_batch,
            return_explanations=True
        )
        probs_original = torch.softmax(logits_original, dim=-1)
        pred_original = torch.argmax(probs_original, dim=-1).item()

        original_embeddings = explanations_original['task_embeddings']

        # 각 태스크별로 변경하며 민감도 측정
        task_sensitivity = {}

        for task_name in self.task_names:
            # 변경 스케일 (0 ~ 200%)
            scales = np.linspace(0.0, 2.0, num_steps)

            predictions_history = []
            probs_history = []

            for scale in scales:
                # 해당 태스크만 스케일 변경
                modified_embeddings = {
                    task: (emb * scale if task == task_name else emb)
                    for task, emb in original_embeddings.items()
                }

                # Forward
                fused_embedding = torch.cat([
                    modified_embeddings['paragraph'],
                    modified_embeddings['word'],
                    modified_embeddings['ddk'],
                    modified_embeddings['mpt']
                ], dim=1)

                fused_features = self.model.fusion_layer(fused_embedding)
                logits = self.model.classifier(fused_features)
                probs = torch.softmax(logits, dim=-1)
                pred = torch.argmax(probs, dim=-1).item()

                predictions_history.append(pred)
                probs_history.append(probs.squeeze(0).cpu().numpy())

            # 예측이 바뀌는 지점 찾기
            decision_changes = []
            for i in range(1, len(predictions_history)):
                if predictions_history[i] != predictions_history[i-1]:
                    decision_changes.append({
                        'scale': float(scales[i]),
                        'from_class': int(predictions_history[i-1]),
                        'to_class': int(predictions_history[i])
                    })

            # 민감도 점수: 예측 변경 횟수 및 확률 변동성
            prob_variance = float(np.var([p[pred_original] for p in probs_history]))

            task_sensitivity[task_name] = {
                'num_decision_changes': len(decision_changes),
                'decision_changes': decision_changes,
                'prob_variance': prob_variance,
                'sensitivity_score': len(decision_changes) + prob_variance,
                'predictions_history': [int(p) for p in predictions_history],
                'probs_history': [p.tolist() for p in probs_history],
                'scales': scales.tolist()
            }

        # 가장 민감한 태스크 순위
        sensitivity_ranking = sorted(
            task_sensitivity.items(),
            key=lambda x: x[1]['sensitivity_score'],
            reverse=True
        )

        result = {
            'original_prediction': pred_original,
            'original_probs': probs_original.squeeze(0).cpu().numpy().tolist(),
            'task_sensitivity': task_sensitivity,
            'sensitivity_ranking': [
                (task, score['sensitivity_score'])
                for task, score in sensitivity_ranking
            ]
        }

        return result

    @torch.no_grad()
    def compare_to_prototypes(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        dataloader,
        device: str = 'cuda',
        num_prototypes_per_class: int = 5
    ) -> Dict:
        """
        프로토타입 비교 분석

        "이 샘플은 어느 클래스의 대표 샘플과 가장 유사한가?"

        Args:
            샘플 데이터
            dataloader: 전체 데이터셋
            device: 디바이스
            num_prototypes_per_class: 클래스당 프로토타입 수

        Returns:
            프로토타입 비교 결과
        """
        self.model.to(device)
        self.model.eval()

        # 현재 샘플의 임베딩
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        _, explanations_current = self.model(
            paragraph_audios_batch, paragraph_lengths,
            word_audios_batch, word_lengths,
            ddk_audios_batch, mpt_audios_batch,
            return_explanations=True
        )

        current_embedding = torch.cat([
            explanations_current['task_embeddings']['paragraph'],
            explanations_current['task_embeddings']['word'],
            explanations_current['task_embeddings']['ddk'],
            explanations_current['task_embeddings']['mpt']
        ], dim=1).squeeze(0).cpu().numpy()

        # 전체 데이터셋에서 클래스별 중심 계산 (간단한 프로토타입)
        class_distances = {}

        # 각 클래스의 centroid까지 거리
        print("🔍 클래스별 프로토타입 거리 계산 중...")

        class_embeddings = {0: [], 1: [], 2: []}
        class_speaker_ids = {0: [], 1: [], 2: []}

        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch
            batch_size = len(y)

            for i in range(batch_size):
                class_label = y[i].item()

                # 개별 샘플 임베딩 추출
                paragraph_audio = self._pad_audio_list(paragraph_audios_list[i])
                word_audio = self._pad_audio_list(word_audios_list[i])
                ddk_audio = self._pad_audio_list(ddk_audios[i])
                mpt_audio = self._pad_audio_list(mpt_audios[i])

                paragraph_length_i = len(paragraph_audios_list[i])
                word_length_i = len(word_audios_list[i])

                paragraph_batch = paragraph_audio.unsqueeze(0).to(device)
                word_batch = word_audio.unsqueeze(0).to(device)
                ddk_batch = ddk_audio.unsqueeze(0).to(device)
                mpt_batch = mpt_audio.unsqueeze(0).to(device)
                paragraph_lengths_i = torch.tensor([paragraph_length_i], device=device)
                word_lengths_i = torch.tensor([word_length_i], device=device)

                _, explanations = self.model(
                    paragraph_batch, paragraph_lengths_i,
                    word_batch, word_lengths_i,
                    ddk_batch, mpt_batch,
                    return_explanations=True
                )

                embedding = torch.cat([
                    explanations['task_embeddings']['paragraph'],
                    explanations['task_embeddings']['word'],
                    explanations['task_embeddings']['ddk'],
                    explanations['task_embeddings']['mpt']
                ], dim=1).squeeze(0).cpu().numpy()

                class_embeddings[class_label].append(embedding)
                class_speaker_ids[class_label].append(speaker_ids[i])

        # 클래스별 centroid 거리
        for class_id in [0, 1, 2]:
            if len(class_embeddings[class_id]) > 0:
                centroid = np.mean(class_embeddings[class_id], axis=0)
                distance = np.linalg.norm(current_embedding - centroid)
                class_distances[self.severity_names[class_id]] = float(distance)

                # 가장 가까운 샘플 찾기
                distances_to_samples = [
                    np.linalg.norm(current_embedding - emb)
                    for emb in class_embeddings[class_id]
                ]
                nearest_indices = np.argsort(distances_to_samples)[:num_prototypes_per_class]

                class_distances[f"{self.severity_names[class_id]}_nearest_samples"] = [
                    {
                        'speaker_id': class_speaker_ids[class_id][idx],
                        'distance': float(distances_to_samples[idx])
                    }
                    for idx in nearest_indices
                ]

        # 가장 가까운 클래스
        nearest_class = min(
            [(name, dist) for name, dist in class_distances.items() if not name.endswith('_nearest_samples')],
            key=lambda x: x[1]
        )

        result = {
            'class_distances': class_distances,
            'nearest_class': nearest_class[0],
            'nearest_class_distance': nearest_class[1]
        }

        return result
