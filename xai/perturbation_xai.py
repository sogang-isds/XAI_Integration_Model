"""
Perturbation-based XAI

태스크를 제거하거나 마스킹하여 예측 변화를 관찰함으로써
각 태스크의 중요도를 측정
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import torchmetrics


class PerturbationBasedXAI:
    """
    Perturbation 기반 XAI 분석 클래스
    Leave-One-Task-Out (LOTO) 분석
    """

    def __init__(self, model):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
        """
        self.model = model
        self.model.eval()
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']

    @torch.no_grad()
    def leave_one_task_out_analysis(
        self,
        dataloader,
        device: str = 'cuda'
    ) -> Dict:
        """
        Leave-One-Task-Out (LOTO) 분석
        각 태스크를 하나씩 제거하며 성능 변화 측정

        Args:
            dataloader: 테스트 데이터로더
            device: 디바이스

        Returns:
            LOTO 분석 결과
        """
        self.model.to(device)

        # 전체 태스크 사용 시 성능 (baseline)
        print("=== Baseline (모든 태스크 사용) ===")
        baseline_metrics = self._evaluate_with_mask(dataloader, device, mask_tasks=None)

        # 각 태스크를 제거했을 때 성능
        loto_results = {}
        for task_to_remove in self.task_names:
            print(f"\n=== {task_to_remove.upper()} 태스크 제거 ===")
            metrics = self._evaluate_with_mask(dataloader, device, mask_tasks=[task_to_remove])
            loto_results[task_to_remove] = metrics

        # 태스크 중요도 계산 (성능 하락폭)
        task_importance = self._calculate_task_importance(baseline_metrics, loto_results)

        result = {
            'baseline': baseline_metrics,
            'leave_one_out': loto_results,
            'task_importance': task_importance
        }

        return result

    def _evaluate_with_mask(
        self,
        dataloader,
        device: str,
        mask_tasks: Optional[List[str]] = None
    ) -> Dict:
        """
        특정 태스크를 마스킹한 상태로 모델 평가

        Args:
            dataloader: 데이터로더
            device: 디바이스
            mask_tasks: 마스킹할 태스크 리스트 (None이면 마스킹 없음)

        Returns:
            평가 메트릭
        """
        all_preds = []
        all_labels = []
        all_probs = []

        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

            # 길이 계산
            paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=device)
            word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=device)

            # 패딩 처리
            padded_paragraph, padded_word, ddk_batch, mpt_batch = self._prepare_batch(
                paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios,
                paragraph_lengths, word_lengths, device
            )

            # Forward pass (마스킹 적용)
            if mask_tasks is None:
                logits = self.model(
                    padded_paragraph, paragraph_lengths,
                    padded_word, word_lengths,
                    ddk_batch, mpt_batch
                )
            else:
                logits = self.model.forward_with_task_mask(
                    padded_paragraph, paragraph_lengths,
                    padded_word, word_lengths,
                    ddk_batch, mpt_batch,
                    mask_tasks=mask_tasks
                )

            # 예측 및 확률
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        # 메트릭 계산
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # Accuracy
        micro_acc = accuracy_score(all_labels, all_preds)

        # Macro Accuracy (클래스별 accuracy의 평균)
        class_accs = []
        for class_id in range(3):
            class_mask = all_labels == class_id
            if class_mask.sum() > 0:
                class_acc = accuracy_score(
                    all_labels[class_mask],
                    all_preds[class_mask]
                )
                class_accs.append(class_acc)
        macro_acc = np.mean(class_accs)

        # Precision, Recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0
        )

        metrics = {
            'micro_accuracy': float(micro_acc),
            'macro_accuracy': float(macro_acc),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'num_samples': len(all_labels)
        }

        print(f"  Micro Accuracy: {micro_acc:.4f}")
        print(f"  Macro Accuracy: {macro_acc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")

        return metrics

    def _prepare_batch(
        self,
        paragraph_audios_list,
        word_audios_list,
        ddk_audios,
        mpt_audios,
        paragraph_lengths,
        word_lengths,
        device
    ):
        """배치 데이터 패딩 처리"""
        # Paragraph 패딩
        max_paragraph_segments = max(paragraph_lengths)
        padded_paragraph = []
        max_audio_len_paragraph = max(seg.size(0) for segs in paragraph_audios_list for seg in segs)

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
        padded_word = []
        max_audio_len_word = max(win.size(0) for wins in word_audios_list for win in wins)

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
        ddk_audios_batch = []
        max_audio_len_ddk = max(audio.size(0) for ddk in ddk_audios for audio in ddk)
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
        mpt_audios_batch = []
        max_audio_len_mpt = max(audio.size(0) for mpt in mpt_audios for audio in mpt)
        for mpt in mpt_audios:
            padded_mpt_list = []
            for audio in mpt:
                if audio.size(0) < max_audio_len_mpt:
                    pad_len = max_audio_len_mpt - audio.size(0)
                    audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                padded_mpt_list.append(audio)
            mpt_audios_batch.append(torch.stack(padded_mpt_list))
        mpt_audios_batch = torch.stack(mpt_audios_batch).to(device)

        return padded_paragraph, padded_word, ddk_audios_batch, mpt_audios_batch

    def _calculate_task_importance(
        self,
        baseline_metrics: Dict,
        loto_results: Dict
    ) -> Dict:
        """
        태스크 중요도 계산 (성능 하락폭 기반)

        Args:
            baseline_metrics: 전체 태스크 사용 시 성능
            loto_results: LOTO 결과

        Returns:
            태스크별 중요도
        """
        importance = {}

        for task_name in self.task_names:
            # Macro accuracy 하락폭
            macro_drop = baseline_metrics['macro_accuracy'] - loto_results[task_name]['macro_accuracy']

            # Micro accuracy 하락폭
            micro_drop = baseline_metrics['micro_accuracy'] - loto_results[task_name]['micro_accuracy']

            # F1 score 하락폭
            f1_drop = baseline_metrics['f1'] - loto_results[task_name]['f1']

            importance[task_name] = {
                'macro_accuracy_drop': float(macro_drop),
                'micro_accuracy_drop': float(micro_drop),
                'f1_drop': float(f1_drop),
                'avg_drop': float((macro_drop + micro_drop + f1_drop) / 3)
            }

        # 중요도 순으로 정렬
        sorted_tasks = sorted(
            importance.items(),
            key=lambda x: x[1]['avg_drop'],
            reverse=True
        )

        importance['ranking'] = [task for task, _ in sorted_tasks]

        return importance

    @torch.no_grad()
    def analyze_sample_with_perturbation(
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
        단일 샘플에 대한 perturbation 분석
        각 태스크를 제거했을 때 예측 확률 변화 측정

        Args:
            샘플 데이터
            device: 디바이스

        Returns:
            분석 결과
        """
        self.model.to(device)

        # 배치 차원 추가
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        # Baseline 예측 (모든 태스크 사용)
        logits_baseline = self.model(
            paragraph_audios_batch, paragraph_lengths,
            word_audios_batch, word_lengths,
            ddk_audios_batch, mpt_audios_batch
        )
        probs_baseline = torch.softmax(logits_baseline, dim=-1).squeeze(0).cpu().numpy()
        pred_baseline = int(np.argmax(probs_baseline))

        # 각 태스크 제거 시 예측
        task_removal_results = {}
        for task_to_remove in self.task_names:
            logits = self.model.forward_with_task_mask(
                paragraph_audios_batch, paragraph_lengths,
                word_audios_batch, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                mask_tasks=[task_to_remove]
            )
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            pred = int(np.argmax(probs))

            # 확률 변화 계산
            prob_change = probs - probs_baseline

            task_removal_results[task_to_remove] = {
                'probabilities': probs.tolist(),
                'prediction': pred,
                'prob_change': prob_change.tolist(),
                'prediction_changed': pred != pred_baseline
            }

        result = {
            'baseline': {
                'probabilities': probs_baseline.tolist(),
                'prediction': pred_baseline,
                'confidence': float(probs_baseline[pred_baseline])
            },
            'task_removal': task_removal_results
        }

        return result
