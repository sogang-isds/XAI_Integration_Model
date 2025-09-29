#!/usr/bin/env python3
"""
고급 화자별 심각도 예측 평가 스크립트

다양한 집계 전략을 통한 화자별 성능 평가:
1. 어텐션 기반 집계 (Attention-based Aggregation)
2. 가중 평균 (Confidence-weighted Average)
3. 시퀀셜 모델링 (Sequential Modeling)
"""

import torch
import torch.nn as nn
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


class AttentionAggregator(nn.Module):
    """어텐션 기반 집계 모듈"""

    def __init__(self, feature_dim=256, num_classes=3):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, segment_features):
        """
        Args:
            segment_features: [num_segments, feature_dim] - 한 화자의 세그먼트 특징들
        Returns:
            logits: [num_classes] - 화자 수준 예측
            attention_weights: [num_segments] - 어텐션 가중치
        """
        # 어텐션 가중치 계산
        attention_scores = self.attention(segment_features)  # [num_segments, 1]
        attention_weights = F.softmax(attention_scores.squeeze(-1), dim=0)  # [num_segments]

        # 가중 평균으로 화자 수준 특징 생성
        speaker_feature = torch.sum(segment_features * attention_weights.unsqueeze(-1), dim=0)  # [feature_dim]

        # 최종 분류
        logits = self.classifier(speaker_feature)  # [num_classes]

        return logits, attention_weights


class SequentialAggregator(nn.Module):
    """시퀀셜 모델링 집계 모듈"""

    def __init__(self, feature_dim=256, hidden_dim=128, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, segment_features):
        """
        Args:
            segment_features: [num_segments, feature_dim] - 한 화자의 세그먼트 특징들
        Returns:
            logits: [num_classes] - 화자 수준 예측
        """
        # LSTM 입력: [1, num_segments, feature_dim]
        lstm_input = segment_features.unsqueeze(0)
        lstm_out, (hidden, _) = self.lstm(lstm_input)

        # 마지막 hidden state 사용 (양방향이므로 forward + backward)
        final_hidden = torch.cat([hidden[-2], hidden[-1]], dim=-1)  # [1, hidden_dim*2]

        # 최종 분류
        logits = self.classifier(final_hidden.squeeze(0))  # [num_classes]

        return logits


class AdvancedSpeakerLevelEvaluator:
    """고급 화자별 성능 평가를 위한 클래스"""

    def __init__(self, base_model, device='cuda'):
        self.base_model = base_model
        self.device = device
        self.base_model.eval()

        # 집계 모델들
        self.attention_aggregator = AttentionAggregator().to(device)
        self.sequential_aggregator = SequentialAggregator().to(device)

        # 화자별 데이터 저장 (각 split별로)
        self.train_speaker_data = defaultdict(list)
        self.valid_speaker_data = defaultdict(list)
        self.test_speaker_data = defaultdict(list)

    def extract_features_and_predictions(self, dataloader, split_name):
        """데이터로부터 특징과 예측 결과를 추출"""
        print(f"{split_name} 데이터에서 특징 추출 및 예측 수행 중...")

        # split에 따른 데이터 저장소 선택
        if split_name == 'train':
            speaker_data = self.train_speaker_data
        elif split_name == 'valid':
            speaker_data = self.valid_speaker_data
        else:  # test
            speaker_data = self.test_speaker_data

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                audio, y = batch
                audio = audio.to(self.device)
                y = y.to(self.device)

                # 기본 모델의 특징 추출 (분류기 이전 단계)
                batch_size = audio.size(0)
                audio_list = []
                for i in range(batch_size):
                    audio_sample = audio[i].squeeze().cpu().numpy()
                    audio_list.append(audio_sample)

                # Whisper 특징 추출
                inputs = self.base_model.feature_extractor(
                    audio_list,
                    return_tensors="pt",
                    sampling_rate=16000,
                    padding="max_length",
                    max_length=30 * 16000,
                    truncation=True
                )
                input_features = inputs.input_features.to(self.device)

                # Whisper encoder + post processing까지 (분류기 직전)
                whisper_output = self.base_model.whisper_model.encoder(input_features).last_hidden_state
                features = self.base_model.post_whisper_layer(whisper_output)  # [batch_size, 256]

                # 최종 예측
                logits = self.base_model.classifier(features)
                probs = F.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=-1)

                # 결과 저장
                for i in range(batch_size):
                    sample = dataloader.dataset.samples[batch_idx * batch_size + i]
                    speaker_id = sample['speaker_id']
                    segment = sample['segment']

                    speaker_data[speaker_id].append({
                        'feature': features[i].cpu(),  # [256]
                        'pred': preds[i].cpu().item(),
                        'true': y[i].cpu().item(),
                        'probs': probs[i].cpu(),  # [3]
                        'confidence': torch.max(probs[i]).cpu().item(),
                        'start_time': segment['start_time'],  # 시간 정보 추가
                        'segment_id': segment['segment_id']  # 세그먼트 ID 추가
                    })

                if (batch_idx + 1) % 100 == 0:
                    print(f"처리된 배치: {batch_idx + 1}")

        print(f"{split_name}: 총 {len(speaker_data)}명 화자의 특징 추출 완료")

        # 각 화자별로 세그먼트를 seg ID 순서대로 정렬
        print(f"{split_name} 데이터의 화자별 세그먼트를 seg ID 순서대로 정렬 중...")
        self._sort_segments_by_time(speaker_data, split_name)

    def _sort_segments_by_time(self, speaker_data, split_name):
        """화자별 세그먼트를 seg ID 순서대로 정렬"""
        sorted_count = 0

        for speaker_id, segments in speaker_data.items():
            # segment_id 기준으로 정렬 (seg01, seg02, seg03, seg04, seg05, seg06)
            original_order = [seg['segment_id'] for seg in segments]
            sorted_segments = sorted(segments, key=lambda x: x['segment_id'])
            sorted_order = [seg['segment_id'] for seg in sorted_segments]

            # 순서가 바뀐 화자들 체크
            if original_order != sorted_order:
                sorted_count += 1
                if split_name == 'test':  # 테스트에서만 출력 (로그 간소화)
                    print(f"화자 {speaker_id}: {original_order} → {sorted_order}")

            # 정렬된 세그먼트로 업데이트
            speaker_data[speaker_id] = sorted_segments

        print(f"{split_name}: 총 {len(speaker_data)}명 중 {sorted_count}명의 화자에서 순서 정렬됨")

    def train_aggregators(self):
        """집계 모델들을 train 데이터로 훈련하고 valid 데이터로 검증"""
        print("\n집계 모델 훈련 중...")

        # 훈련 데이터 준비
        attention_optimizer = torch.optim.Adam(self.attention_aggregator.parameters(), lr=1e-3)
        sequential_optimizer = torch.optim.Adam(self.sequential_aggregator.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        self.attention_aggregator.train()
        self.sequential_aggregator.train()

        # 훈련 (20 에포크)
        for epoch in range(20):
            # === 훈련 단계 ===
            total_attention_loss = 0
            total_sequential_loss = 0
            num_train_speakers = 0

            for speaker_id, segments in self.train_speaker_data.items():
                if len(segments) < 6:  # 세그먼트가 부족한 화자는 제외
                    continue

                # 특징과 라벨 추출
                features = torch.stack([seg['feature'] for seg in segments]).to(self.device)  # [6, 256]
                true_label = torch.tensor(segments[0]['true']).to(self.device)

                # 어텐션 모델 훈련
                attention_optimizer.zero_grad()
                attention_logits, _ = self.attention_aggregator(features)
                attention_loss = criterion(attention_logits.unsqueeze(0), true_label.unsqueeze(0))
                attention_loss.backward()
                attention_optimizer.step()
                total_attention_loss += attention_loss.item()

                # 시퀀셜 모델 훈련
                sequential_optimizer.zero_grad()
                sequential_logits = self.sequential_aggregator(features)
                sequential_loss = criterion(sequential_logits.unsqueeze(0), true_label.unsqueeze(0))
                sequential_loss.backward()
                sequential_optimizer.step()
                total_sequential_loss += sequential_loss.item()

                num_train_speakers += 1

            # === 검증 단계 ===
            if (epoch + 1) % 5 == 0:
                self.attention_aggregator.eval()
                self.sequential_aggregator.eval()

                valid_attention_loss = 0
                valid_sequential_loss = 0
                num_valid_speakers = 0

                with torch.no_grad():
                    for speaker_id, segments in self.valid_speaker_data.items():
                        if len(segments) < 6:
                            continue

                        features = torch.stack([seg['feature'] for seg in segments]).to(self.device)
                        true_label = torch.tensor(segments[0]['true']).to(self.device)

                        attention_logits, _ = self.attention_aggregator(features)
                        attention_loss = criterion(attention_logits.unsqueeze(0), true_label.unsqueeze(0))
                        valid_attention_loss += attention_loss.item()

                        sequential_logits = self.sequential_aggregator(features)
                        sequential_loss = criterion(sequential_logits.unsqueeze(0), true_label.unsqueeze(0))
                        valid_sequential_loss += sequential_loss.item()

                        num_valid_speakers += 1

                if num_train_speakers > 0 and num_valid_speakers > 0:
                    print(f"Epoch {epoch + 1}:")
                    print(f"  Train - Attention: {total_attention_loss/num_train_speakers:.4f}, "
                          f"Sequential: {total_sequential_loss/num_train_speakers:.4f}")
                    print(f"  Valid - Attention: {valid_attention_loss/num_valid_speakers:.4f}, "
                          f"Sequential: {valid_sequential_loss/num_valid_speakers:.4f}")

                self.attention_aggregator.train()
                self.sequential_aggregator.train()

        self.attention_aggregator.eval()
        self.sequential_aggregator.eval()
        print("집계 모델 훈련 완료")

    def evaluate_confidence_weighted_average(self):
        """신뢰도 기반 가중 평균 평가 (테스트 데이터만 사용)"""
        print("\n=== 신뢰도 기반 가중 평균 평가 ===")

        speaker_results = []

        for speaker_id, segments in self.test_speaker_data.items():
            if len(segments) == 0:
                continue

            # 각 세그먼트의 확률과 신뢰도
            probs_list = [seg['probs'] for seg in segments]
            confidences = [seg['confidence'] for seg in segments]
            true_label = segments[0]['true']

            # 신뢰도를 가중치로 사용한 가중 평균
            probs_tensor = torch.stack(probs_list)  # [num_segments, 3]
            weights = torch.tensor(confidences)  # [num_segments]
            weights = weights / weights.sum()  # 정규화

            weighted_probs = torch.sum(probs_tensor * weights.unsqueeze(-1), dim=0)  # [3]
            pred = torch.argmax(weighted_probs).item()

            speaker_results.append({
                'speaker_id': speaker_id,
                'pred': pred,
                'true': true_label,
                'confidence': torch.max(weighted_probs).item(),
                'num_segments': len(segments)
            })

        # 성능 계산
        y_true = [r['true'] for r in speaker_results]
        y_pred = [r['pred'] for r in speaker_results]

        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_micro = f1_score(y_true, y_pred, average='micro')

        print(f"신뢰도 가중 평균 정확도: {accuracy:.4f}")
        print(f"신뢰도 가중 평균 F1 (Macro): {f1_macro:.4f}")
        print(f"신뢰도 가중 평균 F1 (Micro): {f1_micro:.4f}")

        return speaker_results, {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_micro': f1_micro}

    def evaluate_attention_aggregation(self):
        """어텐션 기반 집계 평가 (테스트 데이터만 사용)"""
        print("\n=== 어텐션 기반 집계 평가 ===")

        speaker_results = []
        attention_weights_analysis = []

        with torch.no_grad():
            for speaker_id, segments in self.test_speaker_data.items():
                if len(segments) < 6:  # 세그먼트 수가 부족한 경우 제외
                    continue

                features = torch.stack([seg['feature'] for seg in segments]).to(self.device)  # [6, 256]
                true_label = segments[0]['true']

                # 어텐션 기반 예측
                logits, attention_weights = self.attention_aggregator(features)
                pred = torch.argmax(logits).item()
                confidence = torch.max(F.softmax(logits, dim=-1)).item()

                speaker_results.append({
                    'speaker_id': speaker_id,
                    'pred': pred,
                    'true': true_label,
                    'confidence': confidence,
                    'num_segments': len(segments)
                })

                # 어텐션 가중치 분석
                attention_weights_analysis.append({
                    'speaker_id': speaker_id,
                    'attention_weights': attention_weights.cpu().numpy(),
                    'segment_confidences': [seg['confidence'] for seg in segments]
                })

        # 성능 계산
        y_true = [r['true'] for r in speaker_results]
        y_pred = [r['pred'] for r in speaker_results]

        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_micro = f1_score(y_true, y_pred, average='micro')

        print(f"어텐션 집계 정확도: {accuracy:.4f}")
        print(f"어텐션 집계 F1 (Macro): {f1_macro:.4f}")
        print(f"어텐션 집계 F1 (Micro): {f1_micro:.4f}")

        return speaker_results, {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_micro': f1_micro}, attention_weights_analysis

    def evaluate_sequential_modeling(self):
        """시퀀셜 모델링 평가 (테스트 데이터만 사용)"""
        print("\n=== 시퀀셜 모델링 평가 ===")

        speaker_results = []

        with torch.no_grad():
            for speaker_id, segments in self.test_speaker_data.items():
                if len(segments) < 6:  # 세그먼트 수가 부족한 경우 제외
                    continue

                features = torch.stack([seg['feature'] for seg in segments]).to(self.device)  # [6, 256]
                true_label = segments[0]['true']

                # 시퀀셜 모델 예측
                logits = self.sequential_aggregator(features)
                pred = torch.argmax(logits).item()
                confidence = torch.max(F.softmax(logits, dim=-1)).item()

                speaker_results.append({
                    'speaker_id': speaker_id,
                    'pred': pred,
                    'true': true_label,
                    'confidence': confidence,
                    'num_segments': len(segments)
                })

        # 성능 계산
        y_true = [r['true'] for r in speaker_results]
        y_pred = [r['pred'] for r in speaker_results]

        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_micro = f1_score(y_true, y_pred, average='micro')

        print(f"시퀀셜 모델링 정확도: {accuracy:.4f}")
        print(f"시퀀셜 모델링 F1 (Macro): {f1_macro:.4f}")
        print(f"시퀀셜 모델링 F1 (Micro): {f1_micro:.4f}")

        return speaker_results, {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_micro': f1_micro}

    def visualize_attention_analysis(self, attention_weights_analysis, save_dir):
        """어텐션 가중치 분석 시각화"""
        print("\n어텐션 분석 시각화 중...")

        # 어텐션 가중치 히트맵
        plt.figure(figsize=(12, 8))

        # 몇 개의 화자 샘플에 대해 어텐션 가중치 시각화
        sample_speakers = attention_weights_analysis[:10]  # 처음 10명만

        attention_matrix = []
        speaker_labels = []

        for data in sample_speakers:
            attention_matrix.append(data['attention_weights'])
            speaker_labels.append(data['speaker_id'])

        attention_matrix = np.array(attention_matrix)

        plt.subplot(2, 2, 1)
        sns.heatmap(attention_matrix,
                   xticklabels=[f'Seg{i+1}' for i in range(6)],
                   yticklabels=speaker_labels,
                   annot=True, fmt='.3f', cmap='Blues')
        plt.title('Attention Weights per Speaker')
        plt.xlabel('Segment')
        plt.ylabel('Speaker')

        # 어텐션 가중치 분포
        plt.subplot(2, 2, 2)
        all_weights = attention_matrix.flatten()
        plt.hist(all_weights, bins=30, alpha=0.7, color='blue')
        plt.title('Distribution of Attention Weights')
        plt.xlabel('Attention Weight')
        plt.ylabel('Frequency')

        # 세그먼트별 평균 어텐션
        plt.subplot(2, 2, 3)
        avg_attention_per_segment = np.mean(attention_matrix, axis=0)
        plt.bar(range(6), avg_attention_per_segment)
        plt.title('Average Attention per Segment')
        plt.xlabel('Segment')
        plt.ylabel('Average Attention Weight')
        plt.xticks(range(6), [f'Seg{i+1}' for i in range(6)])

        # 어텐션과 신뢰도의 상관관계
        plt.subplot(2, 2, 4)
        attention_confidences = []
        segment_confidences = []

        for data in sample_speakers:
            for i, (att_weight, conf) in enumerate(zip(data['attention_weights'], data['segment_confidences'])):
                attention_confidences.append(att_weight)
                segment_confidences.append(conf)

        plt.scatter(segment_confidences, attention_confidences, alpha=0.6)
        plt.title('Attention vs Segment Confidence')
        plt.xlabel('Segment Confidence')
        plt.ylabel('Attention Weight')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "attention_analysis.png"), dpi=300, bbox_inches='tight')
        plt.show()

    def plot_comprehensive_comparison(self, all_results, save_dir):
        """모든 전략의 종합 비교 시각화"""
        print("종합 성능 비교 시각화 중...")

        methods = list(all_results.keys())
        metrics = ['accuracy', 'f1_macro', 'f1_micro']

        plt.figure(figsize=(15, 5))

        # 메트릭별 비교
        for i, metric in enumerate(metrics):
            plt.subplot(1, 3, i+1)
            values = [all_results[method][metric] for method in methods]
            bars = plt.bar(methods, values, alpha=0.7)
            plt.title(f'{metric.replace("_", " ").title()} Comparison')
            plt.ylabel('Performance')
            plt.xticks(rotation=45)
            plt.ylim(0, 1)

            # 값 표시
            for bar, value in zip(bars, values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "comprehensive_comparison.png"), dpi=300, bbox_inches='tight')
        plt.show()


def main():
    parser = ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, required=True, help='체크포인트 파일 경로')
    parser.add_argument('--device', type=str, default='cuda', help='디바이스 (cuda/cpu)')
    parser.add_argument('--save_dir', type=str, default='advanced_speaker_evaluation', help='결과 저장 디렉토리')

    args = parser.parse_args()

    print("=== 고급 화자별 심각도 예측 성능 평가 ===")
    print(f"체크포인트: {args.ckpt_path}")
    print(f"디바이스: {args.device}")

    # 모델 로딩
    print("\n모델 로딩 중...")
    from argparse import Namespace
    model_args = Namespace(n_classes=3, lr=1e-4, batch_size=8)
    model = ParagraphWhisperModel(args=model_args)
    model.setup("test")

    checkpoint = torch.load(args.ckpt_path, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(args.device)
    model.eval()
    print("✅ 모델 가중치 로딩 완료")

    # 데이터셋 설정
    print("데이터셋 로딩 중...")
    segments_base = os.path.join(AUDIO_DATA_HOME, "split/006_segments")
    metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

    # Train, Valid, Test 데이터셋 로드
    train_json = os.path.join(segments_base, "train_006_segments_complete.json")
    valid_json = os.path.join(segments_base, "valid_006_segments_complete.json")
    test_json = os.path.join(segments_base, "test_006_segments_complete.json")

    train_dataset = ParagraphDataset(train_json, metadata_path, segments_base)
    valid_dataset = ParagraphDataset(valid_json, metadata_path, segments_base)
    test_dataset = ParagraphDataset(test_json, metadata_path, segments_base)

    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=4)
    valid_dataloader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=4)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=4)

    print(f"Train: {len(train_dataset)}개, Valid: {len(valid_dataset)}개, Test: {len(test_dataset)}개 세그먼트")

    # 평가 수행
    evaluator = AdvancedSpeakerLevelEvaluator(model, args.device)

    # 1. 모든 데이터에서 특징 추출 및 기본 예측
    evaluator.extract_features_and_predictions(train_dataloader, 'train')
    evaluator.extract_features_and_predictions(valid_dataloader, 'valid')
    evaluator.extract_features_and_predictions(test_dataloader, 'test')

    # 2. 집계 모델 훈련 (train 데이터로 학습, valid 데이터로 검증)
    evaluator.train_aggregators()

    # 3. 다양한 전략 평가
    all_results = {}

    # 신뢰도 기반 가중 평균
    _, confidence_metrics = evaluator.evaluate_confidence_weighted_average()
    all_results['Confidence Weighted'] = confidence_metrics

    # 어텐션 기반 집계
    _, attention_metrics, attention_analysis = evaluator.evaluate_attention_aggregation()
    all_results['Attention Aggregation'] = attention_metrics

    # 시퀀셜 모델링
    _, sequential_metrics = evaluator.evaluate_sequential_modeling()
    all_results['Sequential Modeling'] = sequential_metrics

    # 4. 시각화
    os.makedirs(args.save_dir, exist_ok=True)
    evaluator.visualize_attention_analysis(attention_analysis, args.save_dir)
    evaluator.plot_comprehensive_comparison(all_results, args.save_dir)

    # 5. 결과 요약 출력
    print("\n" + "="*80)
    print("고급 전략 성능 비교 요약")
    print("="*80)
    print(f"{'전략':<25} {'정확도':<10} {'F1 Macro':<10} {'F1 Micro':<10}")
    print("-"*80)
    for strategy, metrics in all_results.items():
        print(f"{strategy:<25} {metrics['accuracy']:<10.4f} {metrics['f1_macro']:<10.4f} {metrics['f1_micro']:<10.4f}")

    # 결과 저장
    with open(os.path.join(args.save_dir, 'advanced_evaluation_results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n고급 평가 결과가 {args.save_dir}/ 디렉토리에 저장되었습니다.")


if __name__ == "__main__":
    main()