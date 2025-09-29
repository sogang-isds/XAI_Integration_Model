#!/usr/bin/env python3
"""
개선된 화자별 심각도 예측 평가 스크립트

과적합 문제 해결을 위한 개선사항:
1. 더 강한 정규화 (높은 dropout, L2 regularization)
2. 학습률 스케줄러 및 early stopping
3. 배치 정규화 추가
4. 모델 단순화
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
import os
import json
from argparse import ArgumentParser

from whisper_paragraph_model import ParagraphWhisperModel
from dataset import ParagraphDataset
from common import AUDIO_DATA_HOME


class ImprovedAttentionAggregator(nn.Module):
    """개선된 어텐션 기반 집계 모듈 (정규화 강화)"""

    def __init__(self, feature_dim=256, num_classes=3):
        super().__init__()
        # 더 단순한 어텐션 구조 (LayerNorm 사용)
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.5),  # 높은 dropout
            nn.Linear(64, 1)
        )

        # 더 단순한 분류기
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, segment_features):
        # 어텐션 가중치 계산
        attention_scores = self.attention(segment_features)
        attention_weights = F.softmax(attention_scores.squeeze(-1), dim=0)

        # 가중 평균으로 화자 수준 특징 생성
        speaker_feature = torch.sum(segment_features * attention_weights.unsqueeze(-1), dim=0)

        # 최종 분류
        logits = self.classifier(speaker_feature.unsqueeze(0)).squeeze(0)

        return logits, attention_weights


class ImprovedSequentialAggregator(nn.Module):
    """개선된 시퀀셜 모델링 집계 모듈 (정규화 강화)"""

    def __init__(self, feature_dim=256, hidden_dim=64, num_classes=3):  # 더 작은 hidden_dim
        super().__init__()
        self.lstm = nn.LSTM(feature_dim, hidden_dim, batch_first=True, bidirectional=True)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),  # 더 작은 레이어
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, segment_features):
        # LSTM 입력
        lstm_input = segment_features.unsqueeze(0)
        lstm_out, (hidden, _) = self.lstm(lstm_input)

        # 마지막 hidden state 사용
        final_hidden = torch.cat([hidden[-2], hidden[-1]], dim=-1)

        # 최종 분류
        logits = self.classifier(final_hidden.squeeze(0))

        return logits


class ImprovedSpeakerLevelEvaluator:
    """개선된 화자별 성능 평가를 위한 클래스"""

    def __init__(self, base_model, device='cuda'):
        self.base_model = base_model
        self.device = device
        self.base_model.eval()

        # 개선된 집계 모델들
        self.attention_aggregator = ImprovedAttentionAggregator().to(device)
        self.sequential_aggregator = ImprovedSequentialAggregator().to(device)

        # 화자별 데이터 저장
        self.train_speaker_data = defaultdict(list)
        self.valid_speaker_data = defaultdict(list)
        self.test_speaker_data = defaultdict(list)

    def extract_features_and_predictions(self, dataloader, split_name):
        """데이터로부터 특징과 예측 결과를 추출"""
        print(f"{split_name} 데이터에서 특징 추출 및 예측 수행 중...")

        if split_name == 'train':
            speaker_data = self.train_speaker_data
        elif split_name == 'valid':
            speaker_data = self.valid_speaker_data
        else:
            speaker_data = self.test_speaker_data

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                audio, y = batch
                audio = audio.to(self.device)
                y = y.to(self.device)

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

                whisper_output = self.base_model.whisper_model.encoder(input_features).last_hidden_state
                features = self.base_model.post_whisper_layer(whisper_output)

                logits = self.base_model.classifier(features)
                probs = F.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=-1)

                # 결과 저장
                for i in range(batch_size):
                    sample = dataloader.dataset.samples[batch_idx * batch_size + i]
                    speaker_id = sample['speaker_id']
                    segment = sample['segment']

                    speaker_data[speaker_id].append({
                        'feature': features[i].cpu(),
                        'pred': preds[i].cpu().item(),
                        'true': y[i].cpu().item(),
                        'probs': probs[i].cpu(),
                        'confidence': torch.max(probs[i]).cpu().item(),
                        'segment_id': segment['segment_id']
                    })

                if (batch_idx + 1) % 100 == 0:
                    print(f"처리된 배치: {batch_idx + 1}")

        print(f"{split_name}: 총 {len(speaker_data)}명 화자의 특징 추출 완료")

        # seg ID 순서로 정렬
        self._sort_segments_by_id(speaker_data, split_name)

    def _sort_segments_by_id(self, speaker_data, split_name):
        """화자별 세그먼트를 seg ID 순서대로 정렬"""
        for speaker_id, segments in speaker_data.items():
            sorted_segments = sorted(segments, key=lambda x: x['segment_id'])
            speaker_data[speaker_id] = sorted_segments

    def train_aggregators_improved(self):
        """개선된 집계 모델 훈련 (정규화 및 early stopping)"""
        print("\n개선된 집계 모델 훈련 중...")

        # 옵티마이저와 스케줄러 설정
        attention_optimizer = torch.optim.Adam(
            self.attention_aggregator.parameters(),
            lr=1e-4,  # 더 낮은 학습률
            weight_decay=1e-4  # L2 regularization
        )
        sequential_optimizer = torch.optim.Adam(
            self.sequential_aggregator.parameters(),
            lr=1e-4,
            weight_decay=1e-4
        )

        # 학습률 스케줄러
        attention_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            attention_optimizer, mode='min', factor=0.5, patience=3
        )
        sequential_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            sequential_optimizer, mode='min', factor=0.5, patience=3
        )

        criterion = nn.CrossEntropyLoss()

        # Early stopping 설정
        best_attention_loss = float('inf')
        best_sequential_loss = float('inf')
        patience_counter_attention = 0
        patience_counter_sequential = 0
        patience = 5

        for epoch in range(50):  # 더 많은 에포크
            # === 훈련 단계 ===
            self.attention_aggregator.train()
            self.sequential_aggregator.train()

            total_attention_loss = 0
            total_sequential_loss = 0
            num_train_speakers = 0

            for speaker_id, segments in self.train_speaker_data.items():
                if len(segments) < 6:
                    continue

                features = torch.stack([seg['feature'] for seg in segments]).to(self.device)
                true_label = torch.tensor(segments[0]['true']).to(self.device)

                # 어텐션 모델 훈련
                attention_optimizer.zero_grad()
                attention_logits, _ = self.attention_aggregator(features)
                attention_loss = criterion(attention_logits.unsqueeze(0), true_label.unsqueeze(0))
                attention_loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.attention_aggregator.parameters(), max_norm=1.0)
                attention_optimizer.step()
                total_attention_loss += attention_loss.item()

                # 시퀀셜 모델 훈련
                sequential_optimizer.zero_grad()
                sequential_logits = self.sequential_aggregator(features)
                sequential_loss = criterion(sequential_logits.unsqueeze(0), true_label.unsqueeze(0))
                sequential_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.sequential_aggregator.parameters(), max_norm=1.0)
                sequential_optimizer.step()
                total_sequential_loss += sequential_loss.item()

                num_train_speakers += 1

            # === 검증 단계 ===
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
                avg_train_attention = total_attention_loss / num_train_speakers
                avg_train_sequential = total_sequential_loss / num_train_speakers
                avg_valid_attention = valid_attention_loss / num_valid_speakers
                avg_valid_sequential = valid_sequential_loss / num_valid_speakers

                # 학습률 스케줄러 업데이트
                attention_scheduler.step(avg_valid_attention)
                sequential_scheduler.step(avg_valid_sequential)

                # Early stopping 체크
                if avg_valid_attention < best_attention_loss:
                    best_attention_loss = avg_valid_attention
                    patience_counter_attention = 0
                else:
                    patience_counter_attention += 1

                if avg_valid_sequential < best_sequential_loss:
                    best_sequential_loss = avg_valid_sequential
                    patience_counter_sequential = 0
                else:
                    patience_counter_sequential += 1

                if (epoch + 1) % 5 == 0:
                    print(f"Epoch {epoch + 1}:")
                    print(f"  Train - Attention: {avg_train_attention:.4f}, Sequential: {avg_train_sequential:.4f}")
                    print(f"  Valid - Attention: {avg_valid_attention:.4f}, Sequential: {avg_valid_sequential:.4f}")
                    print(f"  Patience - Attention: {patience_counter_attention}, Sequential: {patience_counter_sequential}")

                # Early stopping 실행
                if patience_counter_attention >= patience and patience_counter_sequential >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        self.attention_aggregator.eval()
        self.sequential_aggregator.eval()
        print("개선된 집계 모델 훈련 완료")

    def evaluate_all_methods(self):
        """모든 집계 방법 평가"""
        all_results = {}

        # 1. 신뢰도 기반 가중 평균
        conf_results, conf_metrics = self.evaluate_confidence_weighted_average()
        all_results['Confidence Weighted'] = conf_metrics

        # 2. 어텐션 집계
        att_results, att_metrics, att_analysis = self.evaluate_attention_aggregation()
        all_results['Attention Aggregation'] = att_metrics

        # 3. 시퀀셜 모델링
        seq_results, seq_metrics = self.evaluate_sequential_modeling()
        all_results['Sequential Modeling'] = seq_metrics

        return all_results

    def evaluate_confidence_weighted_average(self):
        """신뢰도 기반 가중 평균 평가"""
        print("\n=== 신뢰도 기반 가중 평균 평가 ===")

        speaker_results = []
        for speaker_id, segments in self.test_speaker_data.items():
            if len(segments) == 0:
                continue

            probs_list = [seg['probs'] for seg in segments]
            confidences = [seg['confidence'] for seg in segments]
            true_label = segments[0]['true']

            probs_tensor = torch.stack(probs_list)
            weights = torch.tensor(confidences)
            weights = weights / weights.sum()

            weighted_probs = torch.sum(probs_tensor * weights.unsqueeze(-1), dim=0)
            pred = torch.argmax(weighted_probs).item()

            speaker_results.append({
                'speaker_id': speaker_id,
                'pred': pred,
                'true': true_label,
                'confidence': torch.max(weighted_probs).item()
            })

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
        """어텐션 기반 집계 평가"""
        print("\n=== 어텐션 기반 집계 평가 ===")

        speaker_results = []
        attention_weights_analysis = []

        with torch.no_grad():
            for speaker_id, segments in self.test_speaker_data.items():
                if len(segments) < 6:
                    continue

                features = torch.stack([seg['feature'] for seg in segments]).to(self.device)
                true_label = segments[0]['true']

                logits, attention_weights = self.attention_aggregator(features)
                pred = torch.argmax(logits).item()
                confidence = torch.max(F.softmax(logits, dim=-1)).item()

                speaker_results.append({
                    'speaker_id': speaker_id,
                    'pred': pred,
                    'true': true_label,
                    'confidence': confidence
                })

                attention_weights_analysis.append({
                    'speaker_id': speaker_id,
                    'attention_weights': attention_weights.cpu().numpy(),
                    'segment_confidences': [seg['confidence'] for seg in segments]
                })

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
        """시퀀셜 모델링 평가"""
        print("\n=== 시퀀셜 모델링 평가 ===")

        speaker_results = []

        with torch.no_grad():
            for speaker_id, segments in self.test_speaker_data.items():
                if len(segments) < 6:
                    continue

                features = torch.stack([seg['feature'] for seg in segments]).to(self.device)
                true_label = segments[0]['true']

                logits = self.sequential_aggregator(features)
                pred = torch.argmax(logits).item()
                confidence = torch.max(F.softmax(logits, dim=-1)).item()

                speaker_results.append({
                    'speaker_id': speaker_id,
                    'pred': pred,
                    'true': true_label,
                    'confidence': confidence
                })

        y_true = [r['true'] for r in speaker_results]
        y_pred = [r['pred'] for r in speaker_results]

        accuracy = accuracy_score(y_true, y_pred)
        f1_macro = f1_score(y_true, y_pred, average='macro')
        f1_micro = f1_score(y_true, y_pred, average='micro')

        print(f"시퀀셜 모델링 정확도: {accuracy:.4f}")
        print(f"시퀀셜 모델링 F1 (Macro): {f1_macro:.4f}")
        print(f"시퀀셜 모델링 F1 (Micro): {f1_micro:.4f}")

        return speaker_results, {'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_micro': f1_micro}


def main():
    parser = ArgumentParser()
    parser.add_argument('--ckpt_path', type=str, required=True, help='체크포인트 파일 경로')
    parser.add_argument('--device', type=str, default='cuda', help='디바이스 (cuda/cpu)')
    parser.add_argument('--save_dir', type=str, default='improved_speaker_evaluation', help='결과 저장 디렉토리')

    args = parser.parse_args()

    print("=== 개선된 화자별 심각도 예측 성능 평가 ===")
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
    evaluator = ImprovedSpeakerLevelEvaluator(model, args.device)

    # 1. 특징 추출
    evaluator.extract_features_and_predictions(train_dataloader, 'train')
    evaluator.extract_features_and_predictions(valid_dataloader, 'valid')
    evaluator.extract_features_and_predictions(test_dataloader, 'test')

    # 2. 개선된 집계 모델 훈련
    evaluator.train_aggregators_improved()

    # 3. 평가
    all_results = evaluator.evaluate_all_methods()

    # 4. 결과 요약 출력
    print("\n" + "="*80)
    print("개선된 화자별 성능 비교 요약")
    print("="*80)
    print(f"{'전략':<25} {'정확도':<10} {'F1 Macro':<10} {'F1 Micro':<10}")
    print("-"*80)
    for strategy, metrics in all_results.items():
        print(f"{strategy:<25} {metrics['accuracy']:<10.4f} {metrics['f1_macro']:<10.4f} {metrics['f1_micro']:<10.4f}")

    # 결과 저장
    os.makedirs(args.save_dir, exist_ok=True)
    with open(os.path.join(args.save_dir, 'improved_evaluation_results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n개선된 평가 결과가 {args.save_dir}/ 디렉토리에 저장되었습니다.")


if __name__ == "__main__":
    main()