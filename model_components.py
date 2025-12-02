"""
공통 모델 컴포넌트
다양한 태스크에서 재사용 가능한 모델 레이어 및 컴포넌트들을 모아놓은 모듈
"""

# Standard library
import os

# External libraries
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchmetrics
from sklearn.utils.class_weight import compute_class_weight
from torch.nn.utils.rnn import pad_sequence
from transformers import WhisperFeatureExtractor, WhisperModel

# Internal modules
from training_utils import is_rank_zero, save_test_results


class WhisperPostProcessLayer(nn.Module):
    """Whisper 출력을 후처리하는 레이어"""

    def __init__(self, input_dim, output_dim=128, dropout_rate=0.3):
        super(WhisperPostProcessLayer, self).__init__()

        self.linear = nn.Linear(input_dim, output_dim)
        # LayerNorm이 BatchNorm보다 멀티 GPU 환경에서 안정적
        self.layer_norm = nn.LayerNorm(output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, whisper_features):
        """
        Args:
            whisper_features: Whisper encoder output, shape (B, T, D)
        Returns:
            pooled_features: Global mean pooled features, shape (B, output_dim)
        """
        # Linear projection: B, T, D -> B, T, output_dim
        x = self.linear(whisper_features)

        # LayerNorm (더 안정적이고 DDP에 적합)
        x = self.layer_norm(x)  # B, T, output_dim

        # Activation and dropout
        x = self.relu(x)  # B, T, output_dim
        x = self.dropout(x)  # B, T, output_dim

        # Global mean pooling
        pooled = torch.mean(x, dim=1)  # B, T, output_dim -> B, output_dim

        return pooled


class AttentionPooling(nn.Module):
    """
    세그먼트 임베딩들을 Attention 메커니즘으로 통합하는 레이어
    각 세그먼트의 중요도를 학습하여 가중 평균을 계산
    """

    def __init__(self, input_dim, hidden_dim=128):
        super(AttentionPooling, self).__init__()

        # Attention score 계산을 위한 레이어
        self.attention_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, embeddings, lengths=None):
        """
        Args:
            embeddings: 세그먼트 임베딩, shape (B, N, D)
                       B: batch size, N: 세그먼트 수, D: 임베딩 차원
            lengths: 각 샘플의 실제 세그먼트 수, shape (B,)
        Returns:
            pooled: Attention pooled features, shape (B, D)
            attention_weights: Attention 가중치, shape (B, N)
        """
        # Attention scores 계산: (B, N, D) -> (B, N, 1) -> (B, N)
        attention_scores = self.attention_layer(embeddings).squeeze(-1)

        # 패딩된 부분을 마스킹 (길이가 제공된 경우)
        if lengths is not None:
            # 마스크 생성: (B, N)
            batch_size, max_len = attention_scores.size()
            mask = torch.arange(max_len, device=embeddings.device).unsqueeze(0) < lengths.unsqueeze(1)
            # 패딩 부분에 매우 작은 값 할당 (float16 호환: -65504가 최소값)
            attention_scores = attention_scores.masked_fill(~mask, -1e4)

        # Softmax로 정규화: (B, N)
        attention_weights = torch.softmax(attention_scores, dim=1)

        # 가중 평균: (B, N, 1) * (B, N, D) -> (B, D)
        pooled = torch.sum(attention_weights.unsqueeze(-1) * embeddings, dim=1)

        return pooled, attention_weights


class DualPooling(nn.Module):
    """
    Attention Pooling + Mean Pooling 결합 레이어
    음향적 특성 보존을 위해 두 가지 풀링 방식을 결합

    - Attention Pooling: 분류에 중요한 특성 강조
    - Mean Pooling: 전체 음향적 특성 보존 (발화 속도, 음질, 억양 등)
    """

    def __init__(self, input_dim=256, hidden_dim=128, output_dim=256, dropout_rate=0.1):
        """
        Args:
            input_dim: 입력 임베딩 차원
            hidden_dim: Attention 레이어의 hidden 차원
            output_dim: 출력 임베딩 차원
            dropout_rate: Dropout 비율
        """
        super(DualPooling, self).__init__()

        # Attention Pooling
        self.attention_pooling = AttentionPooling(input_dim, hidden_dim)

        # Projection layer (Attention + Mean 결합 후 차원 축소)
        # input_dim * 2 (Attention + Mean) -> output_dim
        self.projection = nn.Sequential(
            nn.Linear(input_dim * 2, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

    def forward(self, embeddings, lengths=None):
        """
        Args:
            embeddings: 세그먼트 임베딩, shape (B, N, D)
                       B: batch size, N: 세그먼트 수, D: 임베딩 차원
            lengths: 각 샘플의 실제 세그먼트 수, shape (B,)
        Returns:
            output: Dual pooled features, shape (B, output_dim)
            attention_weights: Attention 가중치, shape (B, N)
        """
        # Attention Pooling: 분류에 중요한 특성 강조
        attn_pooled, attention_weights = self.attention_pooling(embeddings, lengths)

        # Mean Pooling: 전체 음향 특성 보존 (마스킹 적용)
        if lengths is not None:
            # 마스크 생성: (B, N)
            batch_size, max_len, embed_dim = embeddings.size()
            mask = torch.arange(max_len, device=embeddings.device).unsqueeze(0) < lengths.unsqueeze(1)
            # 마스킹 적용
            masked_embeddings = embeddings * mask.unsqueeze(-1).float()
            # 실제 세그먼트 수로 나누어 평균 계산
            mean_pooled = masked_embeddings.sum(dim=1) / lengths.unsqueeze(-1).float().clamp(min=1)
        else:
            mean_pooled = embeddings.mean(dim=1)

        # Attention + Mean 결합
        combined = torch.cat([attn_pooled, mean_pooled], dim=-1)  # (B, input_dim * 2)

        # Projection
        output = self.projection(combined)  # (B, output_dim)

        return output, attention_weights


class BaseWhisperModel(pl.LightningModule):
    """
    Whisper 기반 모델의 기본 클래스
    다양한 태스크에서 상속받아 사용할 수 있도록 공통 기능 구현
    """

    def __init__(self, args=None):
        super().__init__()

        self.save_hyperparameters(args)

        self.n_classes = self.hparams.n_classes
        self.lr = self.hparams.lr
        self.batch_size = self.hparams.batch_size

        # Whisper 모델 및 전처리기 설정
        self.whisper_model = WhisperModel.from_pretrained("openai/whisper-small")

        # Whisper encoder만 사용하므로 decoder 파라미터는 비활성화
        for param in self.whisper_model.decoder.parameters():
            param.requires_grad = False

        # Whisper encoder만 train 모드로 설정 (fine-tuning을 위해)
        self.whisper_model.encoder.train()
        self.whisper_model.decoder.eval()

        self.feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
        whisper_hidden_size = self.whisper_model.config.d_model

        # 단일 후처리 레이어 (모든 모델에서 공통 사용)
        self.post_whisper_layer = WhisperPostProcessLayer(
            input_dim=whisper_hidden_size,
            output_dim=256,
            dropout_rate=0.3
        )

        # 분류기 (LayerNorm 사용으로 DDP 호환성 향상)
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, self.n_classes)
        )

        # 손실 함수 설정 (class weight는 setup에서 계산)
        self.loss_fn = nn.CrossEntropyLoss()

        # TorchMetrics 설정
        metrics = torchmetrics.MetricCollection({
            'micro_acc': torchmetrics.Accuracy(task="multiclass", num_classes=self.n_classes, average='micro'),
            'macro_acc': torchmetrics.Accuracy(task="multiclass", num_classes=self.n_classes, average='macro'),
            'macro_f1': torchmetrics.F1Score(task="multiclass", num_classes=self.n_classes, average='macro'),
            'micro_f1': torchmetrics.F1Score(task="multiclass", num_classes=self.n_classes, average='micro')
        })
        self.train_metrics = metrics.clone(prefix='train_')
        self.val_metrics = metrics.clone(prefix='val_')
        self.test_metrics = metrics.clone(prefix='test_')

        self.validation_step_outputs = []
        self.test_step_outputs = []

    def setup_class_weights(self, train_labels):
        """클래스 가중치 설정 - 서브클래스에서 호출"""
        class_weights_val = torch.tensor(compute_class_weight(
            class_weight='balanced',
            classes=np.unique(train_labels),
            y=train_labels
        ), dtype=torch.float32)

        # DDP 환경에서 안전하게 클래스 가중치 등록
        if not hasattr(self, 'class_weights'):
            self.register_buffer('class_weights', class_weights_val)

        # 손실 함수를 클래스 가중치와 함께 초기화
        self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')
        if is_rank_zero():
            print(f"Class weights: {self.class_weights}")

    def forward(self, audio_input):
        # DDP 환경에서 안전한 처리를 위해 CPU에서 전처리 후 GPU로 이동
        batch_size = audio_input.size(0)

        # 배치 전체를 한 번에 CPU로 전송 (최적화: 개별 전송 대신 배치 단위)
        audio_numpy = audio_input.squeeze().cpu().numpy()
        # numpy 배열을 리스트로 변환 (feature_extractor 입력 형식)
        audio_list = list(audio_numpy)

        # Feature extraction (Whisper는 30초 고정 길이를 기대함)
        inputs = self.feature_extractor(
            audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",  # 30초까지 패딩
            max_length=30 * 16000,  # 30초 * 16kHz
            truncation=True
        )
        input_features = inputs.input_features.to(self.device)

        # Whisper encoder
        whisper_output = self.whisper_model.encoder(input_features).last_hidden_state
        features = self.post_whisper_layer(whisper_output)
        out = self.classifier(features)
        return out

    def _shared_step(self, batch):
        audio, y = batch
        audio = pad_sequence(audio, batch_first=True, padding_value=0)
        logits = self(audio)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)
        return loss, y, preds

    def training_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        batch_size = y.size(0)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.train_metrics.update(preds, y)
        return loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute(), on_step=False, on_epoch=True, sync_dist=True)
        # train_loss_epoch를 명시적으로 로깅 (DDP 호환성을 위해)
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        batch_size = y.size(0)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=batch_size)
        self.val_metrics.update(preds, y)
        self.validation_step_outputs.append({"y": y, "preds": preds})
        return {"val_loss": loss, "y": y, "preds": preds}

    def on_validation_epoch_end(self):
        # 검증 메트릭 계산 및 로깅 (val_metrics에 이미 macro_acc, micro_acc 포함)
        val_metrics_result = self.val_metrics.compute()
        self.log_dict(val_metrics_result, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        # 다음 검증을 위해 메트릭 및 출력 초기화
        self.validation_step_outputs.clear()
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.test_metrics.update(preds, y)

        # 파일명 정보 가져오기 - 서브클래스에서 구현
        wav_file = self.get_wav_file_from_batch(batch_idx)

        self.test_step_outputs.append({"y": y, "preds": preds, "wav_file": wav_file})
        return {"test_loss": loss, "y": y, "preds": preds}

    def get_wav_file_from_batch(self, batch_idx):
        """
        배치 인덱스에서 WAV 파일명을 가져오는 메서드
        서브클래스에서 구현해야 함
        """
        raise NotImplementedError("서브클래스에서 구현해야 합니다")

    def on_test_epoch_end(self):
        # 테스트 메트릭 계산 및 로깅
        test_metrics_result = self.test_metrics.compute()
        self.log_dict(test_metrics_result, on_step=False, on_epoch=True, sync_dist=True)

        all_y = torch.cat([x["y"] for x in self.test_step_outputs])
        all_preds = torch.cat([x["preds"] for x in self.test_step_outputs])
        all_wav_files = [x["wav_file"] for x in self.test_step_outputs]

        true_y = all_y.detach().cpu().numpy()
        pred_y = all_preds.detach().cpu().numpy()

        # DDP 환경에서는 rank 0에서만 모든 출력, 시각화, 저장 실행
        if not is_rank_zero():
            # rank 0이 아닌 경우 종료
            self.test_step_outputs.clear()
            return

        # 디버깅 정보 출력
        print(f"테스트 단계에서 처리된 총 샘플 수: {len(true_y)}")
        print(f"테스트 단계 클래스별 분포:")
        import numpy as np
        unique, counts = np.unique(true_y, return_counts=True)
        for cls, count in zip(unique, counts):
            cls_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
            print(f"  {cls}({cls_names[cls]}): {count} samples")

        # test_metrics에서 이미 계산된 값 사용 (중복 계산 방지)
        macro_acc = test_metrics_result['test_macro_acc']
        micro_acc = test_metrics_result['test_micro_acc']
        macro_f1 = test_metrics_result['test_macro_f1']
        micro_f1 = test_metrics_result['test_micro_f1']

        # 성능 지표 출력 (프로젝트 규칙 #5)
        # Speaker Fusion 모델 및 MultiTask Fusion 모델인 경우 "화자별"로 표시
        has_speaker_fusion = hasattr(self, 'attention_pooling') or \
                            hasattr(self, 'paragraph_attention_pooling') or \
                            hasattr(self, 'ddk_attention_pooling') or \
                            hasattr(self, 'mpt_attention_pooling')
        aggregation_level = "화자별" if has_speaker_fusion else "파일별"
        print(f"\n{'='*60}")
        print(f"📊 테스트 성능 평가 ({aggregation_level})")
        print(f"{'='*60}")
        print(f"Test Macro Acc: {macro_acc:.4f}, Test Micro Acc: {micro_acc:.4f}")
        print(f"Test Macro F1: {macro_f1:.4f}, Test Micro F1: {micro_f1:.4f}")

        # Confusion Matrix 출력
        from sklearn.metrics import confusion_matrix
        cf = confusion_matrix(true_y, pred_y)
        print(f"\n--- Confusion Matrix ---")
        print("Labels: 0=NORMAL, 1=MILD-MODERATE, 2=SEVERE")
        print("Rows: True Label, Columns: Predicted Label")
        print(cf)

        # 클래스별 정확도
        class_accuracies = cf.diagonal() / cf.sum(axis=1)
        class_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
        print(f"\n--- 클래스별 정확도 ---")
        for i, (name, acc) in enumerate(zip(class_names, class_accuracies)):
            print(f"{name}: {acc:.4f} ({cf.diagonal()[i]}/{cf.sum(axis=1)[i]})")
        print(f"{'='*60}\n")

        # 틀린 샘플들만 출력
        misclassified_indices = np.where(true_y != pred_y)[0]
        if len(misclassified_indices) > 0:
            print(f"\n{'='*60}")
            print(f"❌ 오분류된 샘플 ({aggregation_level})")
            print(f"{'='*60}")
            print(f"총 {len(misclassified_indices)}개의 샘플이 오분류되었습니다.\n")

            # 테이블 헤더
            print(f"{'No.':<5} {'화자/파일 ID':<20} {'정답':<20} {'예측':<20}")
            print(f"{'-'*70}")

            for idx, i in enumerate(misclassified_indices, 1):
                wav_file = all_wav_files[i]
                # 화자 ID 또는 파일명 추출
                filename = os.path.basename(wav_file)
                speaker_id = filename.split('_')[0] if '_' in filename else filename

                true_label = class_names[true_y[i]]
                pred_label = class_names[pred_y[i]]

                print(f"{idx:<5} {speaker_id:<20} {true_label:<20} {pred_label:<20}")

            print(f"{'='*60}\n")
        else:
            print(f"\n✅ 모든 샘플이 정확하게 분류되었습니다!\n")

        # 화자별 Voting 수행
        # 세그먼트/윈도우 단위 추론 또는 Multi-file 추론인 경우 화자별 voting 수행
        is_segment_level = any('_seg' in os.path.basename(wav_file) or '_win' in os.path.basename(wav_file) for wav_file in all_wav_files[:min(5, len(all_wav_files))])

        # DDK/MPT Single File 모델: 여러 태스크 파일을 화자별로 묶어서 voting
        # 예: Task_002/SPK013_002_1.wav, Task_003/SPK013_003_1.wav -> SPK013로 그룹화
        is_multi_file = any('Task_' in wav_file for wav_file in all_wav_files[:min(5, len(all_wav_files))])

        if is_segment_level or is_multi_file:
            from collections import Counter
            speaker_predictions = {}  # {speaker_id: {'true': label, 'preds': [pred1, pred2, ...]}}

            for wav_file, true_label, pred_label in zip(all_wav_files, true_y, pred_y):
                # wav 파일명에서 speaker_id 추출
                # Segment 형식 (문단읽기): test/SPK020/SPK020_006_1/SPK020_006_1_seg01.wav -> SPK020
                # Window 형식 (단어읽기): test/SPK016/SPK016_009_1/SPK016_009_1_win01.wav -> SPK016
                # Multi-file 형식: Task_002/wav/SPK013_1/SPK013_002_1.wav -> SPK013
                filename = os.path.basename(wav_file)  # SPK020_006_1_seg01.wav, SPK016_009_1_win01.wav, 또는 SPK013_002_1.wav
                speaker_id = filename.split('_')[0]  # SPK020, SPK016, 또는 SPK013

                if speaker_id not in speaker_predictions:
                    speaker_predictions[speaker_id] = {
                        'true': true_label,
                        'preds': []
                    }
                speaker_predictions[speaker_id]['preds'].append(pred_label)

            # 화자별로 Majority Voting 수행
            speaker_true_labels = []
            speaker_voted_labels = []

            for speaker_id in sorted(speaker_predictions.keys()):
                data = speaker_predictions[speaker_id]
                true_label = data['true']
                preds = data['preds']

                # Majority voting (동점 시 더 심각한 클래스 선택)
                vote_counter = Counter(preds)
                max_votes = max(vote_counter.values())

                # 최대 투표수를 가진 클래스들 중 가장 심각한 클래스 선택
                # SEVERE(2) > MILD-MODERATE(1) > NORMAL(0)
                candidates = [label for label, count in vote_counter.items() if count == max_votes]
                voted_label = max(candidates)  # 숫자가 클수록 더 심각함

                speaker_true_labels.append(true_label)
                speaker_voted_labels.append(voted_label)

            speaker_true_labels = np.array(speaker_true_labels)
            speaker_voted_labels = np.array(speaker_voted_labels)

            # 화자별 성능 계산
            from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
            speaker_micro_acc = accuracy_score(speaker_true_labels, speaker_voted_labels)
            speaker_macro_acc = balanced_accuracy_score(speaker_true_labels, speaker_voted_labels)
            speaker_macro_f1 = f1_score(speaker_true_labels, speaker_voted_labels, average='macro')
            speaker_micro_f1 = f1_score(speaker_true_labels, speaker_voted_labels, average='micro')

            # 화자별 Confusion Matrix 계산
            speaker_cf = confusion_matrix(speaker_true_labels, speaker_voted_labels)

            print(f"\n{'='*60}")
            print(f"📊 테스트 성능 평가 (화자별 Voting)")
            print(f"{'='*60}")
            print(f"총 화자 수: {len(speaker_predictions)}")
            print(f"Speaker Macro Acc: {speaker_macro_acc:.4f}, Speaker Micro Acc: {speaker_micro_acc:.4f}")
            print(f"Speaker Macro F1: {speaker_macro_f1:.4f}, Speaker Micro F1: {speaker_micro_f1:.4f}")
            print(f"\n--- Speaker-level Confusion Matrix ---")
            print("Labels: 0=NORMAL, 1=MILD-MODERATE, 2=SEVERE")
            print("Rows: True Label, Columns: Predicted Label")
            print(speaker_cf)

            # 클래스별 정확도 (화자 단위)
            speaker_class_accuracies = speaker_cf.diagonal() / speaker_cf.sum(axis=1)
            class_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
            print(f"\n--- 화자별 클래스별 정확도 ---")
            for i, (name, acc) in enumerate(zip(class_names, speaker_class_accuracies)):
                print(f"{name}: {acc:.4f} ({speaker_cf.diagonal()[i]}/{speaker_cf.sum(axis=1)[i]})")
            print(f"{'='*60}\n")

            # 화자별 Voting에서 틀린 샘플들만 출력
            speaker_ids_list = sorted(speaker_predictions.keys())
            misclassified_speaker_indices = np.where(speaker_true_labels != speaker_voted_labels)[0]

            if len(misclassified_speaker_indices) > 0:
                print(f"\n{'='*60}")
                print(f"❌ 오분류된 화자 (Voting 결과)")
                print(f"{'='*60}")
                print(f"총 {len(misclassified_speaker_indices)}명의 화자가 오분류되었습니다.\n")

                # 테이블 헤더
                print(f"{'No.':<5} {'화자 ID':<15} {'정답':<20} {'예측':<20} {'세그먼트 수':<12}")
                print(f"{'-'*75}")

                for idx, i in enumerate(misclassified_speaker_indices, 1):
                    speaker_id = speaker_ids_list[i]
                    true_label = class_names[speaker_true_labels[i]]
                    pred_label = class_names[speaker_voted_labels[i]]
                    num_segments = len(speaker_predictions[speaker_id]['preds'])

                    print(f"{idx:<5} {speaker_id:<15} {true_label:<20} {pred_label:<20} {num_segments:<12}")

                print(f"{'='*60}\n")
            else:
                print(f"\n✅ 모든 화자가 정확하게 분류되었습니다!\n")

            # 화자별 결과를 모델에 저장
            self.last_test_speaker_results = {
                'speaker_ids': sorted(speaker_predictions.keys()),
                'speaker_true_labels': speaker_true_labels,
                'speaker_voted_labels': speaker_voted_labels,
                'speaker_macro_acc': speaker_macro_acc,
                'speaker_micro_acc': speaker_micro_acc,
                'speaker_macro_f1': speaker_macro_f1,
                'speaker_micro_f1': speaker_micro_f1
            }

        # 모델에 confusion matrix 정보 저장 (test_all_checkpoints에서 사용)
        self.last_test_confusion_matrix = cf
        self.last_test_true_y = true_y
        self.last_test_pred_y = pred_y

        # 체크포인트 경로 추출
        ckpt_path = self.get_checkpoint_path()

        # experiment_id 추출 - 체크포인트 경로에서 가져오기
        experiment_id = getattr(self.hparams, 'experiment_id', None)
        if experiment_id is None and ckpt_path:
            # 체크포인트 경로에서 experiment_id 추출
            # 예: checkpoints/single_task/paragraph/ddp_test1/exp_20250930_173024/file.ckpt
            ckpt_dir = os.path.dirname(ckpt_path)
            experiment_id = os.path.basename(ckpt_dir)
            print(f"체크포인트 경로에서 추출된 experiment_id: {experiment_id}")

        # 결과 저장
        # 스크립트 경로 추출 (main 모듈의 __file__ 속성)
        script_path = None
        import sys
        if hasattr(sys.modules['__main__'], '__file__'):
            script_path = sys.modules['__main__'].__file__

        save_test_results(
            true_y=true_y,
            pred_y=pred_y,
            all_wav_files=all_wav_files,
            macro_acc=macro_acc,
            micro_acc=micro_acc,
            task_code=getattr(self.hparams, 'task_code', '006'),
            is_multi_task=getattr(self.hparams, 'is_multi_task', False),
            model_architecture=getattr(self.hparams, 'model_architecture', 'whisper'),
            experiment_id=experiment_id,
            ckpt_path=ckpt_path,
            script_path=script_path,
            speaker_results=self.last_test_speaker_results if hasattr(self, 'last_test_speaker_results') else None
        )

        # 다음 테스트를 위해 메트릭 및 출력 초기화
        self.test_step_outputs.clear()
        self.test_metrics.reset()

    def get_checkpoint_path(self):
        """체크포인트 경로를 가져오는 메서드"""
        ckpt_path = None

        # 1. trainer에서 체크포인트 경로 확인
        if hasattr(self, 'trainer') and hasattr(self.trainer, 'ckpt_path') and self.trainer.ckpt_path:
            ckpt_path = self.trainer.ckpt_path
            print(f"체크포인트 경로 (trainer): {ckpt_path}")

        # 2. hparams에서 체크포인트 경로 확인
        elif hasattr(self.hparams, 'ckpt_path') and self.hparams.ckpt_path:
            ckpt_path = self.hparams.ckpt_path
            print(f"체크포인트 경로 (hparams): {ckpt_path}")

        # 3. command line arguments에서 체크포인트 경로 확인
        else:
            import sys
            for i, arg in enumerate(sys.argv):
                if arg == '--ckpt_path' and i + 1 < len(sys.argv):
                    ckpt_path = sys.argv[i + 1]
                    print(f"체크포인트 경로 (command line): {ckpt_path}")
                    break

        # 4. 체크포인트 경로를 찾지 못한 경우
        if not ckpt_path:
            print("경고: 체크포인트 경로를 찾을 수 없습니다. 기본값을 사용합니다.")

        return ckpt_path

    def load_pretrained_weights(self, ckpt_path, freeze_encoder=True):
        """
        사전학습된 Single File 모델에서 Whisper Encoder 가중치를 로드

        Args:
            ckpt_path: 사전학습된 체크포인트 경로
            freeze_encoder: True이면 Encoder 파라미터 동결
        """
        if is_rank_zero():
            print(f"\n{'='*60}")
            print(f"🔄 사전학습된 모델 로딩 중...")
            print(f"{'='*60}")
            print(f"체크포인트 경로: {ckpt_path}")

        # 체크포인트 로드
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        state_dict = checkpoint['state_dict']

        # Whisper Encoder + Post-processing layer 가중치만 추출
        pretrained_weights = {}
        for key, value in state_dict.items():
            # whisper_model.encoder, post_whisper_layer 가중치만 로드
            if key.startswith('whisper_model.encoder.') or key.startswith('post_whisper_layer.'):
                pretrained_weights[key] = value

        # 현재 모델에 가중치 로드
        missing_keys, unexpected_keys = self.load_state_dict(pretrained_weights, strict=False)

        if is_rank_zero():
            print(f"\n✅ 사전학습 가중치 로딩 완료")
            print(f"   - 로딩된 파라미터: {len(pretrained_weights)} 개")
            print(f"   - Whisper Encoder: {sum(1 for k in pretrained_weights if 'encoder' in k)} 개")
            print(f"   - Post-processing Layer: {sum(1 for k in pretrained_weights if 'post_whisper_layer' in k)} 개")

        # 파라미터 동결은 모든 rank에서 실행되어야 함 (DDP 호환성)
        if freeze_encoder:
            if is_rank_zero():
                print(f"\n🔒 Whisper Encoder 파라미터 동결")

            # Encoder 동결
            for name, param in self.whisper_model.encoder.named_parameters():
                param.requires_grad = False

            # Post-processing layer도 동결
            for name, param in self.post_whisper_layer.named_parameters():
                param.requires_grad = False

            # 학습 가능한 파라미터 수 출력 (rank 0만)
            if is_rank_zero():
                trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in self.parameters())
                print(f"\n📊 모델 파라미터 통계:")
                print(f"   - 전체 파라미터: {total_params:,}")
                print(f"   - 학습 가능 파라미터: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
        else:
            if is_rank_zero():
                print(f"\n🔓 Whisper Encoder 파라미터 학습 가능 (Fine-tuning)")

        if is_rank_zero():
            print(f"{'='*60}\n")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)