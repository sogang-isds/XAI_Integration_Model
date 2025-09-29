#!/usr/bin/env python3
"""
화자별 심각도 예측 성능 평가 스크립트 (다수결 투표 방법)

기존 세그먼트 단위 모델의 예측 결과를 화자 단위로 집계하여 성능을 평가합니다.
각 화자의 6개 세그먼트 예측을 다수결 투표로 통합합니다.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
import os
import json
from argparse import ArgumentParser

from whisper_paragraph_model import ParagraphWhisperModel
from dataset import ParagraphDataset
from common import AUDIO_DATA_HOME


class SpeakerLevelEvaluator:
    """화자별 성능 평가를 위한 클래스"""

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.model.eval()

        # 화자별 예측 결과 저장
        self.speaker_predictions = defaultdict(list)  # {speaker_id: [(pred, true, prob), ...]}
        self.segment_predictions = []  # 세그먼트별 결과 (기존 방식과 비교용)

    def collect_predictions(self, test_dataloader):
        """테스트 데이터로부터 모든 예측 결과를 수집"""
        print("세그먼트별 예측 결과 수집 중...")

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_dataloader):
                # 배치에서 샘플 하나씩 처리 (test는 batch_size=1)
                audio, y = batch
                audio = audio.to(self.device)
                y = y.to(self.device)

                # 예측 수행
                logits = self.model(audio)
                probs = F.softmax(logits, dim=-1)
                pred = torch.argmax(logits, dim=-1)

                # 결과 저장 (CPU로 이동)
                pred_np = pred.cpu().numpy()[0]
                true_np = y.cpu().numpy()[0]
                prob_np = probs.cpu().numpy()[0]

                # 화자 ID 가져오기 (데이터셋에서)
                sample = test_dataloader.dataset.samples[batch_idx]
                speaker_id = sample['speaker_id']

                # 화자별 결과 저장
                self.speaker_predictions[speaker_id].append({
                    'pred': pred_np,
                    'true': true_np,
                    'probs': prob_np,
                    'segment_idx': batch_idx
                })

                # 세그먼트별 결과 저장 (기존 방식 비교용)
                self.segment_predictions.append({
                    'pred': pred_np,
                    'true': true_np,
                    'speaker_id': speaker_id
                })

                if (batch_idx + 1) % 100 == 0:
                    print(f"처리된 세그먼트: {batch_idx + 1}")

        print(f"총 {len(self.segment_predictions)}개 세그먼트, {len(self.speaker_predictions)}명 화자")

    def majority_vote_prediction(self, speaker_id):
        """특정 화자에 대한 다수결 투표 예측"""
        predictions = self.speaker_predictions[speaker_id]

        if not predictions:
            return None, None

        # 모든 예측값 수집
        preds = [p['pred'] for p in predictions]
        true_labels = [p['true'] for p in predictions]

        # 진실 라벨은 모두 동일해야 함 (같은 화자)
        assert len(set(true_labels)) == 1, f"화자 {speaker_id}의 라벨이 일관되지 않음: {set(true_labels)}"
        true_label = true_labels[0]

        # 다수결 투표
        vote_counts = Counter(preds)
        majority_pred = vote_counts.most_common(1)[0][0]

        return majority_pred, true_label

    def probability_average_prediction(self, speaker_id):
        """특정 화자에 대한 확률 평균 예측"""
        predictions = self.speaker_predictions[speaker_id]

        if not predictions:
            return None, None

        # 확률값 평균 계산
        probs_list = [p['probs'] for p in predictions]
        avg_probs = np.mean(probs_list, axis=0)
        avg_pred = np.argmax(avg_probs)

        # 진실 라벨
        true_label = predictions[0]['true']

        return avg_pred, true_label, avg_probs

    def evaluate_speaker_level(self, method='majority_vote'):
        """화자별 성능 평가"""
        print(f"\n=== 화자별 성능 평가 ({method}) ===")

        speaker_results = []

        for speaker_id in self.speaker_predictions.keys():
            if method == 'majority_vote':
                pred, true = self.majority_vote_prediction(speaker_id)
                confidence = None
            elif method == 'probability_average':
                pred, true, probs = self.probability_average_prediction(speaker_id)
                confidence = np.max(probs)
            else:
                raise ValueError(f"Unknown method: {method}")

            if pred is not None:
                speaker_results.append({
                    'speaker_id': speaker_id,
                    'pred': pred,
                    'true': true,
                    'confidence': confidence,
                    'num_segments': len(self.speaker_predictions[speaker_id])
                })

        # 성능 계산
        y_true = [r['true'] for r in speaker_results]
        y_pred = [r['pred'] for r in speaker_results]

        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_micro = f1_score(y_true, y_pred, average='micro')

        print(f"화자별 정확도: {accuracy:.4f}")
        print(f"화자별 F1 (Macro): {f1_macro:.4f}")
        print(f"화자별 F1 (Micro): {f1_micro:.4f}")

        return speaker_results, {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_micro': f1_micro}

    def evaluate_segment_level(self):
        """세그먼트별 성능 평가 (기존 방식)"""
        print("\n=== 세그먼트별 성능 평가 (기존 방식) ===")

        y_true = [p['true'] for p in self.segment_predictions]
        y_pred = [p['pred'] for p in self.segment_predictions]

        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_micro = f1_score(y_true, y_pred, average='micro')

        print(f"세그먼트별 정확도: {accuracy:.4f}")
        print(f"세그먼트별 F1 (Macro): {f1_macro:.4f}")
        print(f"세그먼트별 F1 (Micro): {f1_micro:.4f}")

        return {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_micro': f1_micro}

    def analyze_speaker_consistency(self):
        """화자별 예측 일관성 분석"""
        print("\n=== 화자별 예측 일관성 분석 ===")

        consistency_stats = []

        for speaker_id, predictions in self.speaker_predictions.items():
            preds = [p['pred'] for p in predictions]
            true_label = predictions[0]['true']

            # 예측 일관성 (같은 예측의 비율)
            most_common_pred, most_common_count = Counter(preds).most_common(1)[0]
            consistency_ratio = most_common_count / len(preds)

            # 정확도 (개별 세그먼트)
            correct_segments = sum(1 for p in preds if p == true_label)
            segment_accuracy = correct_segments / len(preds)

            consistency_stats.append({
                'speaker_id': speaker_id,
                'true_label': true_label,
                'most_common_pred': most_common_pred,
                'consistency_ratio': consistency_ratio,
                'segment_accuracy': segment_accuracy,
                'num_segments': len(preds),
                'predictions': preds
            })

        # 통계 출력
        consistency_ratios = [s['consistency_ratio'] for s in consistency_stats]
        segment_accuracies = [s['segment_accuracy'] for s in consistency_stats]

        print(f"평균 예측 일관성: {np.mean(consistency_ratios):.4f} ± {np.std(consistency_ratios):.4f}")
        print(f"평균 세그먼트 정확도: {np.mean(segment_accuracies):.4f} ± {np.std(segment_accuracies):.4f}")

        # 일관성이 낮은 화자들 출력
        low_consistency = [s for s in consistency_stats if s['consistency_ratio'] < 0.5]
        if low_consistency:
            print(f"\n일관성이 낮은 화자 ({len(low_consistency)}명):")
            for s in sorted(low_consistency, key=lambda x: x['consistency_ratio']):
                print(f"  화자 {s['speaker_id']}: 일관성 {s['consistency_ratio']:.2f}, "
                      f"진실 {s['true_label']}, 예측 {s['predictions']}")

        return consistency_stats

    def plot_comparison(self, speaker_results, segment_metrics, save_dir="speaker_evaluation"):
        """세그먼트별 vs 화자별 성능 비교 시각화"""
        os.makedirs(save_dir, exist_ok=True)

        # 1. 화자별 혼동행렬
        y_true = [r['true'] for r in speaker_results]
        y_pred = [r['pred'] for r in speaker_results]

        cm_speaker = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(12, 5))

        # 화자별 혼동행렬
        plt.subplot(1, 2, 1)
        sns.heatmap(cm_speaker, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
                    yticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'])
        plt.title("Speaker-Level Confusion Matrix (Majority Vote)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")

        # 세그먼트별 혼동행렬
        y_true_seg = [p['true'] for p in self.segment_predictions]
        y_pred_seg = [p['pred'] for p in self.segment_predictions]
        cm_segment = confusion_matrix(y_true_seg, y_pred_seg)

        plt.subplot(1, 2, 2)
        sns.heatmap(cm_segment, annot=True, fmt='d', cmap='Oranges',
                    xticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
                    yticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'])
        plt.title("Segment-Level Confusion Matrix (Original Method)")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "confusion_matrices_comparison.png"), dpi=300, bbox_inches='tight')
        plt.show()

        # 2. 성능 메트릭 비교
        speaker_metrics = self.evaluate_speaker_level('majority_vote')[1]

        metrics_comparison = {
            'Accuracy': [segment_metrics['accuracy'], speaker_metrics['accuracy']],
            'F1 Macro': [segment_metrics['f1_macro'], speaker_metrics['f1_macro']],
            'F1 Micro': [segment_metrics['f1_micro'], speaker_metrics['f1_micro']]
        }

        plt.figure(figsize=(10, 6))
        x = np.arange(len(metrics_comparison))
        width = 0.35

        segment_values = [metrics_comparison[metric][0] for metric in metrics_comparison]
        speaker_values = [metrics_comparison[metric][1] for metric in metrics_comparison]

        plt.bar(x - width/2, segment_values, width, label='Segment-Level', color='orange', alpha=0.7)
        plt.bar(x + width/2, speaker_values, width, label='Speaker-Level (Majority)', color='blue', alpha=0.7)

        plt.xlabel('Metrics')
        plt.ylabel('Performance')
        plt.title('Segment-Level vs Speaker-Level Performance Comparison')
        plt.xticks(x, list(metrics_comparison.keys()))
        plt.legend()
        plt.ylim(0, 1)

        # 값 표시
        for i, (seg_val, spk_val) in enumerate(zip(segment_values, speaker_values)):
            plt.text(i - width/2, seg_val + 0.01, f'{seg_val:.3f}', ha='center', va='bottom')
            plt.text(i + width/2, spk_val + 0.01, f'{spk_val:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "performance_comparison.png"), dpi=300, bbox_inches='tight')
        plt.show()

        print(f"\nVisualization results saved in {save_dir}/ directory.")


def main():
    parser = ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, required=True, help='체크포인트 파일 경로')
    parser.add_argument('--device', type=str, default='cuda', help='디바이스 (cuda/cpu)')
    parser.add_argument('--batch_size', type=int, default=1, help='배치 크기 (테스트용)')
    parser.add_argument('--save_dir', type=str, default='speaker_evaluation', help='결과 저장 디렉토리')

    args = parser.parse_args()

    print("=== 화자별 심각도 예측 성능 평가 ===")
    print(f"체크포인트: {args.ckpt_path}")
    print(f"디바이스: {args.device}")

    # 모델 로딩
    print("\n모델 로딩 중...")

    # 모델 구조를 먼저 생성
    from argparse import Namespace
    model_args = Namespace(
        n_classes=3,
        lr=1e-4,
        batch_size=8
    )
    model = ParagraphWhisperModel(args=model_args)

    # setup("test")를 호출하여 더미 class_weights 생성 (whisper_paragraph_model.py와 동일)
    model.setup("test")

    # 체크포인트 로딩 (이제 setup("test")로 인해 모든 키가 존재)
    print("체크포인트 로딩 중...")
    checkpoint = torch.load(args.ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'])
    print("✅ 모델 가중치 로딩 완료")

    model = model.to(args.device)
    model.eval()

    # 테스트 데이터셋 설정
    print("테스트 데이터셋 로딩 중...")
    segments_base = os.path.join(AUDIO_DATA_HOME, "split/006_segments")
    metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")
    test_json = os.path.join(segments_base, "test_006_segments_complete.json")

    test_dataset = ParagraphDataset(test_json, metadata_path, segments_base)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    print(f"테스트 데이터: {len(test_dataset)}개 세그먼트")

    # 평가 수행
    evaluator = SpeakerLevelEvaluator(model, args.device)

    # 1. 예측 결과 수집
    evaluator.collect_predictions(test_dataloader)

    # 2. 세그먼트별 성능 (기존 방식)
    segment_metrics = evaluator.evaluate_segment_level()

    # 3. 화자별 성능 (다수결 투표)
    speaker_results, speaker_metrics = evaluator.evaluate_speaker_level('majority_vote')

    # 4. 화자별 성능 (확률 평균)
    _, speaker_metrics_prob = evaluator.evaluate_speaker_level('probability_average')

    # 5. 예측 일관성 분석
    consistency_stats = evaluator.analyze_speaker_consistency()

    # 6. 시각화 및 비교
    evaluator.plot_comparison(speaker_results, segment_metrics, args.save_dir)

    # 7. 결과 요약 출력
    print("\n" + "="*60)
    print("최종 성능 비교 요약")
    print("="*60)
    print(f"{'방법':<20} {'정확도':<10} {'F1 Macro':<10} {'F1 Micro':<10}")
    print("-"*60)
    print(f"{'세그먼트별':<20} {segment_metrics['accuracy']:<10.4f} {segment_metrics['f1_macro']:<10.4f} {segment_metrics['f1_micro']:<10.4f}")
    print(f"{'화자별(다수결)':<20} {speaker_metrics['accuracy']:<10.4f} {speaker_metrics['f1_macro']:<10.4f} {speaker_metrics['f1_micro']:<10.4f}")
    print(f"{'화자별(확률평균)':<20} {speaker_metrics_prob['accuracy']:<10.4f} {speaker_metrics_prob['f1_macro']:<10.4f} {speaker_metrics_prob['f1_micro']:<10.4f}")

    # 결과 저장 (numpy types을 일반 Python types으로 변환)
    def convert_numpy_types(obj):
        """numpy 타입을 JSON 직렬화 가능한 타입으로 변환"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        return obj

    os.makedirs(args.save_dir, exist_ok=True)
    results = {
        'segment_metrics': segment_metrics,
        'speaker_metrics_majority': speaker_metrics,
        'speaker_metrics_probability': speaker_metrics_prob,
        'consistency_stats': convert_numpy_types(consistency_stats),
        'speaker_results': convert_numpy_types(speaker_results)
    }

    with open(os.path.join(args.save_dir, 'evaluation_results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n결과가 {args.save_dir}/evaluation_results.json 에 저장되었습니다.")


if __name__ == "__main__":
    main()