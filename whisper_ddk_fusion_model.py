import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from transformers import WhisperModel, WhisperFeatureExtractor
import torchmetrics
from torchmetrics.classification import MulticlassAccuracy

from argparse import ArgumentParser
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from common import AUDIO_DATA_HOME
import os
import json


class WhisperPostProcessLayer(nn.Module):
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


class DDKDataset(torch.utils.data.Dataset):
    def __init__(self, json_path, metadata_path, base_audio_path):
        """
        DDK 태스크(002-005)용 데이터셋
        json_path: all_files JSON 파일 경로
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        """
        # all_files 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path

        # DDK 태스크별 데이터 추출
        self.samples = []
        ddk_tasks = ['task_002', 'task_003', 'task_004', 'task_005']

        # 모든 화자의 DDK 태스크 데이터를 수집
        speaker_task_data = {}

        for task in ddk_tasks:
            if task in data['by_task']:
                for file_info in data['by_task'][task]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_task_data:
                        speaker_task_data[speaker_id] = {}
                    speaker_task_data[speaker_id][task] = file_info

        # 4개 태스크가 모두 있는 화자만 샘플로 추가
        for speaker_id, tasks in speaker_task_data.items():
            if len(tasks) == 4:  # 4개 태스크 모두 있는 경우만
                # 태스크 순서 맞춤 (task_002, task_003, task_004, task_005)
                task_files = []
                severity = None

                for task in ddk_tasks:
                    if task in tasks:
                        task_info = tasks[task]
                        wav_path = os.path.join(base_audio_path, task_info['wav'])
                        task_files.append(wav_path)
                        if severity is None:
                            severity = task_info['severity']

                if len(task_files) == 4:
                    self.samples.append({
                        'speaker_id': speaker_id,
                        'task_002_path': task_files[0],
                        'task_003_path': task_files[1],
                        'task_004_path': task_files[2],
                        'task_005_path': task_files[3],
                        'severity': severity
                    })

        print(f"DDK 데이터셋 로드 완료: {len(self.samples)}개 샘플")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 4개 DDK 태스크 오디오 로드
        audios = []
        task_paths = [
            sample['task_002_path'],
            sample['task_003_path'],
            sample['task_004_path'],
            sample['task_005_path']
        ]

        for path in task_paths:
            audio = self._load_audio(path)
            audios.append(audio)

        return audios, sample['severity']

    def _load_audio(self, wav_path):
        """오디오 파일 로드 및 전처리"""
        import torchaudio
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            audio, sr = torchaudio.load(wav_path, format=None)

        # 샘플링 레이트 변환
        if sr != 16000:
            audio = torchaudio.functional.resample(audio, orig_freq=sr, new_freq=16000)

        # 모노 변환
        if audio.dim() > 1 and audio.size(0) > 1:
            audio = audio.mean(0)
        elif audio.dim() > 1:
            audio = audio.squeeze(0)

        return audio


class DDKWhisperFusionModel(pl.LightningModule):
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

        # 4개 DDK 태스크 각각에 대한 후처리 레이어
        self.post_whisper_layer_002 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=256, dropout_rate=0.3)
        self.post_whisper_layer_003 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=256, dropout_rate=0.3)
        self.post_whisper_layer_004 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=256, dropout_rate=0.3)
        self.post_whisper_layer_005 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=256, dropout_rate=0.3)

        # 4개 태스크 특징을 결합하는 융합 레이어
        self.fusion_layer = nn.Sequential(
            nn.Linear(256 * 4, 512),  # 4개 태스크 특징 결합
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(p=0.3)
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
            'accuracy': torchmetrics.Accuracy(task="multiclass", num_classes=self.n_classes, average='micro'),
            'macro_accuracy': torchmetrics.Accuracy(task="multiclass", num_classes=self.n_classes, average='macro'),
            'macro_f1': torchmetrics.F1Score(task="multiclass", num_classes=self.n_classes, average='macro'),
            'micro_f1': torchmetrics.F1Score(task="multiclass", num_classes=self.n_classes, average='micro')
        })
        self.train_metrics = metrics.clone(prefix='train/')
        self.val_metrics = metrics.clone(prefix='val/')
        self.test_metrics = metrics.clone(prefix='test/')
        self.macro_avg_metric = MulticlassAccuracy(num_classes=self.n_classes, average='macro')
        self.micro_avg_metric = MulticlassAccuracy(num_classes=self.n_classes, average='micro')

        self.validation_step_outputs = []
        self.test_step_outputs = []

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성 (complete speakers 사용)
        complete_files_base = os.path.join(AUDIO_DATA_HOME, "split/complete_files")
        metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋 (complete speakers 사용)
            train_json = os.path.join(complete_files_base, "train_complete_files_v1.9.2.json")
            valid_json = os.path.join(complete_files_base, "valid_complete_files_v1.9.2.json")

            self.train_dataset = DDKDataset(train_json, metadata_path, AUDIO_DATA_HOME)
            self.valid_dataset = DDKDataset(valid_json, metadata_path, AUDIO_DATA_HOME)

            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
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
            print(f"Class weights: {self.class_weights}")

        if stage == "test" or stage is None:
            # 테스트용 데이터셋 (complete speakers 사용)
            test_json = os.path.join(complete_files_base, "test_complete_files_v1.9.2.json")
            self.test_dataset = DDKDataset(test_json, metadata_path, AUDIO_DATA_HOME)

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=4, shuffle=True, pin_memory=True, collate_fn=self._collate_fn)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, num_workers=4, shuffle=False, pin_memory=True, collate_fn=self._collate_fn)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=1, num_workers=4, shuffle=False, pin_memory=True, collate_fn=self._collate_fn)

    def _collate_fn(self, batch):
        """배치 처리를 위한 collate 함수"""
        audios_batch = [[] for _ in range(4)]  # 4개 태스크용
        labels = []

        for audios, label in batch:
            for i, audio in enumerate(audios):
                audios_batch[i].append(audio)
            labels.append(label)

        # 각 태스크별로 패딩
        padded_audios = []
        for task_audios in audios_batch:
            padded = pad_sequence(task_audios, batch_first=True, padding_value=0)
            padded_audios.append(padded)

        return padded_audios, torch.tensor(labels, dtype=torch.long)

    def forward(self, audio_inputs):
        """
        Args:
            audio_inputs: 4개 DDK 태스크 오디오 리스트 [task_002, task_003, task_004, task_005]
        """
        features = []
        post_layers = [
            self.post_whisper_layer_002,
            self.post_whisper_layer_003,
            self.post_whisper_layer_004,
            self.post_whisper_layer_005
        ]

        # 각 DDK 태스크별로 Whisper 특징 추출
        for i, (audio_input, post_layer) in enumerate(zip(audio_inputs, post_layers)):
            batch_size = audio_input.size(0)

            # 배치별로 처리하여 메모리 효율성 향상
            audio_list = []
            for j in range(batch_size):
                audio_sample = audio_input[j].squeeze().cpu().numpy()
                audio_list.append(audio_sample)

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
            task_features = post_layer(whisper_output)
            features.append(task_features)

        # 4개 태스크 특징 결합
        combined_features = torch.cat(features, dim=1)  # [B, 256*4]

        # 융합 레이어를 통한 특징 융합
        fused_features = self.fusion_layer(combined_features)

        # 분류
        out = self.classifier(fused_features)
        return out

    def _shared_step(self, batch):
        audio_inputs, y = batch
        logits = self(audio_inputs)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)
        return loss, y, preds

    def training_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.train_metrics.update(preds, y)
        return loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute(), on_step=False, on_epoch=True, sync_dist=True)

    def validation_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.val_metrics.update(preds, y)
        self.validation_step_outputs.append({"y": y, "preds": preds})
        return {"val_loss": loss, "y": y, "preds": preds}

    def on_validation_epoch_end(self):
        self.log_dict(self.val_metrics.compute(), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

        all_y = torch.cat([x["y"] for x in self.validation_step_outputs])
        all_preds = torch.cat([x["preds"] for x in self.validation_step_outputs])
        self.log("val/macro_acc", self.macro_avg_metric(all_preds, all_y), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val/micro_acc", self.micro_avg_metric(all_preds, all_y), on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.validation_step_outputs.clear()

    def test_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.test_metrics.update(preds, y)
        self.test_step_outputs.append({"y": y, "preds": preds})
        return {"test_loss": loss, "y": y, "preds": preds}

    def on_test_epoch_end(self):
        self.log_dict(self.test_metrics.compute(), on_step=False, on_epoch=True, sync_dist=True)

        all_y = torch.cat([x["y"] for x in self.test_step_outputs])
        all_preds = torch.cat([x["preds"] for x in self.test_step_outputs])

        true_y = all_y.detach().cpu().numpy()
        pred_y = all_preds.detach().cpu().numpy()

        macro_acc = self.macro_avg_metric(all_preds, all_y)
        micro_acc = self.micro_avg_metric(all_preds, all_y)

        print(f"Test Macro Accuracy: {macro_acc:.4f}")
        print(f"Test Micro Accuracy: {micro_acc:.4f}")
        print(f"Test F1 Score: {f1_score(true_y, pred_y, average='macro'):.4f}")

        # Confusion Matrix 출력 (텍스트)
        cf = confusion_matrix(true_y, pred_y)
        print("\n--- Confusion Matrix ---")
        print("Labels: 0=NORMAL, 1=MILD-MODERATE, 2=SEVERE")
        print("Rows: True Label, Columns: Predicted Label")
        print(cf)

        # 클래스별 정확도
        class_accuracies = cf.diagonal() / cf.sum(axis=1)
        class_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
        print(f"\n--- 클래스별 정확도 ---")
        for i, (name, acc) in enumerate(zip(class_names, class_accuracies)):
            print(f"{name}: {acc:.4f} ({cf.diagonal()[i]}/{cf.sum(axis=1)[i]})")

        # Confusion Matrix 시각화
        _, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cf, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
                    yticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'])
        plt.title(f"Balanced Accuracy: {macro_acc*100:.2f}%, Accuracy: {micro_acc*100:.2f}%")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()

        # 파일로 저장하고 출력
        task_name = "ddk_fusion"  # DDK 융합 태스크

        # 체크포인트 경로에서 에포크와 성능 정보 추출
        ckpt_info = "unknown"
        if hasattr(self, 'trainer') and hasattr(self.trainer, 'ckpt_path') and self.trainer.ckpt_path:
            ckpt_path = self.trainer.ckpt_path
        elif 'ckpt_path' in self.hparams and self.hparams.ckpt_path:
            ckpt_path = self.hparams.ckpt_path
        else:
            # args에서 체크포인트 경로 가져오기
            import sys
            for i, arg in enumerate(sys.argv):
                if arg == '--ckpt_path' and i + 1 < len(sys.argv):
                    ckpt_path = sys.argv[i + 1]
                    break
            else:
                ckpt_path = None

        if ckpt_path:
            # 체크포인트 파일명에서 정보 추출
            import re
            epoch_match = re.search(r'epoch=(\d+)', ckpt_path)
            acc_match = re.search(r'macro_accuracy=([0-9.]+)', ckpt_path)

            if epoch_match and acc_match:
                epoch = epoch_match.group(1)
                accuracy = acc_match.group(1)
                ckpt_info = f"epoch{epoch}_acc{accuracy}"
            else:
                # 대체 방법: 파일명에서 직접 추출
                ckpt_filename = os.path.basename(ckpt_path)
                ckpt_info = ckpt_filename.replace('.ckpt', '').replace('=', '').replace('/', '_').replace('.', '')

        # 폴더 생성 및 파일명 구성
        save_dir = f"test_cm/{task_name}"
        os.makedirs(save_dir, exist_ok=True)

        filename = f"test_confusion_matrix_{ckpt_info}.png"
        save_path = os.path.join(save_dir, filename)

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n--- Confusion Matrix 저장됨: {save_path} ---")
        plt.show()

        self.test_step_outputs.clear()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--n_classes', type=int, default=3)

    # DDK 태스크용 파라미터
    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file for testing')

    args = parser.parse_args()

    model = DDKWhisperFusionModel(args=args)

    # checkpoints 디렉토리가 없으면 생성
    os.makedirs("checkpoints", exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/",
        filename="ddk_fusion_whisper_{epoch:02d}_{val/macro_accuracy:.4f}",
        save_top_k=5,
        monitor="val/macro_accuracy",
        mode="max",
    )

    # PyTorch 성능 최적화 설정 (Tensor Cores 활용)
    torch.set_float32_matmul_precision('medium')

    # DDP 전략 설정 (최적화된 설정)
    if args.n_gpu > 1:
        ddp_strategy = DDPStrategy(
            find_unused_parameters=False,  # 모든 파라미터가 사용되므로 False로 성능 최적화
            static_graph=True  # 그래프 구조가 고정적이므로 True로 성능 최적화
        )
        sync_batchnorm = True
    else:
        ddp_strategy = "auto"
        sync_batchnorm = False

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=args.n_gpu,
        callbacks=[checkpoint_callback],
        precision="16-mixed",
        enable_progress_bar=True,
        enable_model_summary=True,
        # DDP 관련 설정 (unused parameters 허용)
        strategy=ddp_strategy,
        sync_batchnorm=sync_batchnorm,
        # 멀티 GPU 환경에서 안정성을 위한 설정
        gradient_clip_val=1.0,
        accumulate_grad_batches=1,
        # 로깅 설정
        log_every_n_steps=10,
        enable_checkpointing=True
    )

    if args.is_train:
        trainer.fit(model)
        trainer.test(model)
    else:
        # 테스트 모드에서 체크포인트 경로가 지정된 경우 해당 체크포인트로 테스트
        if args.ckpt_path:
            trainer.test(model, ckpt_path=args.ckpt_path)
        else:
            print("Warning: No checkpoint path provided for testing. Using untrained model.")
            trainer.test(model)