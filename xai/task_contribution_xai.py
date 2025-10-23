"""
Task Contribution Analysis XAI

각 태스크가 최종 예측 확률에 기여하는 정도를 직접 측정
재현 가능하고 임상적으로 해석 가능한 분석
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm


class TaskContributionAnalysis:
    """
    태스크 기여도 분석 클래스

    각 태스크가 클래스 확률에 기여하는 정도를 측정
    - 재현성: 100% (완전히 결정적)
    - 해석성: 확률 변화로 설명 ("Paragraph로 SEVERE 확률 15%p 증가")
    - 속도: 빠름 (태스크 수 + 1번 forward)
    """

    def __init__(self, model):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
        """
        self.model = model
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']

    @torch.no_grad()
    def compute_task_contributions(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        device: str = 'cuda'
    ) -> Dict:
        """
        단일 샘플의 태스크별 확률 기여도 계산

        Args:
            샘플 데이터
            device: 디바이스

        Returns:
            태스크별 확률 기여도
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

        # 1. 전체 태스크 사용 시 예측 (baseline)
        full_logits, full_explanations = self.model(
            paragraph_audios_batch, paragraph_lengths,
            word_audios_batch, word_lengths,
            ddk_audios_batch, mpt_audios_batch,
            return_explanations=True
        )
        full_probs = torch.softmax(full_logits, dim=-1).squeeze(0)  # (3,)
        predicted_class = torch.argmax(full_probs).item()

        # 태스크 임베딩 추출
        task_embeddings = full_explanations['task_embeddings']

        # 2. 배경 임베딩 계산 (평균 임베딩 사용)
        # 실제로는 전체 데이터셋의 평균을 사용해야 하지만,
        # 여기서는 0 벡터 또는 작은 값 사용
        background_embedding = torch.zeros(1, 256, device=device)

        # 3. 각 태스크만 사용했을 때 예측
        single_task_probs = {}

        for task_name in self.task_names:
            # 해당 태스크만 유지, 나머지는 background로 대체
            modified_embeddings = []
            for t in ['paragraph', 'word', 'ddk', 'mpt']:
                if t == task_name:
                    modified_embeddings.append(task_embeddings[t])
                else:
                    modified_embeddings.append(background_embedding)

            # Fusion 및 분류
            fused = torch.cat(modified_embeddings, dim=1)
            fused_features = self.model.fusion_layer(fused)
            logits = self.model.classifier(fused_features)
            probs = torch.softmax(logits, dim=-1).squeeze(0)

            single_task_probs[task_name] = probs.cpu().numpy()

        # 4. 기여도 계산
        full_probs_np = full_probs.cpu().numpy()
        contributions = {}

        for task_name in self.task_names:
            single_probs = single_task_probs[task_name]

            # 확률 변화
            prob_shift = full_probs_np - single_probs

            # KL divergence (정보 이론적 거리)
            kl_div = self._kl_divergence(full_probs_np, single_probs)

            # 예측 클래스의 확률 변화
            predicted_class_shift = prob_shift[predicted_class]

            contributions[task_name] = {
                'probability_shift': prob_shift.tolist(),  # (3,)
                'predicted_class_shift': float(predicted_class_shift),
                'kl_divergence': float(kl_div),
                'contribution_score': float(abs(predicted_class_shift))
            }

        # 상대적 중요도 (contribution_score 기준)
        total_contribution = sum(c['contribution_score'] for c in contributions.values())
        for task_name in self.task_names:
            contributions[task_name]['relative_importance'] = (
                contributions[task_name]['contribution_score'] / total_contribution
                if total_contribution > 0 else 0.0
            )

        # 중요도 랭킹
        ranking = sorted(
            contributions.items(),
            key=lambda x: x[1]['contribution_score'],
            reverse=True
        )

        result = {
            'predicted_class': predicted_class,
            'full_probabilities': full_probs_np.tolist(),
            'task_contributions': contributions,
            'importance_ranking': [(task, cont['contribution_score']) for task, cont in ranking]
        }

        return result

    def _kl_divergence(self, p, q, eps=1e-10):
        """
        KL divergence: KL(P||Q) = Σ P(x) log(P(x)/Q(x))
        """
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        return np.sum(p * np.log(p / q))

    def analyze_batch(
        self,
        dataloader,
        max_samples: int = 100,
        device: str = 'cuda'
    ) -> Dict:
        """
        배치 데이터의 태스크 기여도 분석

        Args:
            dataloader: 데이터로더
            max_samples: 최대 분석 샘플 수
            device: 디바이스

        Returns:
            배치 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        all_contributions = {task: [] for task in self.task_names}
        all_labels = []
        all_predictions = []

        sample_count = 0

        print(f"\n💡 Task Contribution 분석 시작 (최대 {max_samples}개 샘플)...")

        for batch in tqdm(dataloader, desc="Contribution 분석"):
            if sample_count >= max_samples:
                break

            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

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

                # Padding (각 세그먼트의 길이가 다를 수 있으므로 처리)
                # Paragraph
                if len(para_sample[0]) > 0:
                    max_len = max(seg.size(0) for seg in para_sample[0])
                    padded_para = []
                    for seg in para_sample[0]:
                        if seg.size(0) < max_len:
                            pad = torch.zeros(max_len - seg.size(0), device=seg.device)
                            seg = torch.cat([seg, pad])
                        padded_para.append(seg)
                    para_tensor = torch.stack(padded_para)
                else:
                    para_tensor = torch.zeros(1, device=device)

                # Word
                if len(word_sample[0]) > 0:
                    max_len = max(win.size(0) for win in word_sample[0])
                    padded_word = []
                    for win in word_sample[0]:
                        if win.size(0) < max_len:
                            pad = torch.zeros(max_len - win.size(0), device=win.device)
                            win = torch.cat([win, pad])
                        padded_word.append(win)
                    word_tensor = torch.stack(padded_word)
                else:
                    word_tensor = torch.zeros(1, device=device)

                # DDK
                if len(ddk_sample[0]) > 0:
                    max_len = max(audio.size(0) for audio in ddk_sample[0])
                    padded_ddk = []
                    for audio in ddk_sample[0]:
                        if audio.size(0) < max_len:
                            pad = torch.zeros(max_len - audio.size(0), device=audio.device)
                            audio = torch.cat([audio, pad])
                        padded_ddk.append(audio)
                    ddk_tensor = torch.stack(padded_ddk)
                else:
                    ddk_tensor = torch.zeros(4, device=device)

                # MPT
                if len(mpt_sample[0]) > 0:
                    max_len = max(audio.size(0) for audio in mpt_sample[0])
                    padded_mpt = []
                    for audio in mpt_sample[0]:
                        if audio.size(0) < max_len:
                            pad = torch.zeros(max_len - audio.size(0), device=audio.device)
                            audio = torch.cat([audio, pad])
                        padded_mpt.append(audio)
                    mpt_tensor = torch.stack(padded_mpt)
                else:
                    mpt_tensor = torch.zeros(3, device=device)

                try:
                    contrib_result = self.compute_task_contributions(
                        para_tensor, paragraph_length,
                        word_tensor, word_length,
                        ddk_tensor, mpt_tensor,
                        device=device
                    )

                    for task_name in self.task_names:
                        all_contributions[task_name].append(
                            contrib_result['task_contributions'][task_name]['contribution_score']
                        )

                    all_labels.append(y[i].item())
                    all_predictions.append(contrib_result['predicted_class'])

                    sample_count += 1

                except Exception as e:
                    print(f"⚠️  샘플 {sample_count} 분석 실패: {str(e)}")
                    continue

        print(f"✅ Task Contribution 분석 완료: {sample_count}개 샘플")

        # 전체 통계
        task_statistics = {}
        for task_name in self.task_names:
            if len(all_contributions[task_name]) > 0:
                contrib_array = np.array(all_contributions[task_name])
                task_statistics[task_name] = {
                    'mean': float(np.mean(contrib_array)),
                    'std': float(np.std(contrib_array)),
                    'min': float(np.min(contrib_array)),
                    'max': float(np.max(contrib_array))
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
            'all_contributions': all_contributions,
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
        클래스별 전역 기여도 계산
        """
        all_contributions = batch_results['all_contributions']
        labels = batch_results['labels']
        predictions = batch_results['predictions']

        n_classes = max(max(labels), max(predictions)) + 1

        if class_names is None:
            class_names = [f"Class_{i}" for i in range(n_classes)]

        # 클래스별 기여도
        class_specific_importance = {}

        for class_idx in range(n_classes):
            class_indices = [i for i, pred in enumerate(predictions) if pred == class_idx]

            if len(class_indices) == 0:
                continue

            class_importance = {}
            for task_name in self.task_names:
                if len(all_contributions[task_name]) == 0:
                    class_importance[task_name] = {'mean': 0.0, 'std': 0.0}
                    continue

                contrib_array = np.array(all_contributions[task_name])
                class_contrib = contrib_array[class_indices]

                class_importance[task_name] = {
                    'mean': float(np.mean(class_contrib)),
                    'std': float(np.std(class_contrib))
                }

            class_specific_importance[class_names[class_idx]] = class_importance

        # 전체 평균
        task_avg_importance = {}
        for task_name in self.task_names:
            if len(all_contributions[task_name]) > 0:
                task_avg_importance[task_name] = float(np.mean(all_contributions[task_name]))
            else:
                task_avg_importance[task_name] = 0.0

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
