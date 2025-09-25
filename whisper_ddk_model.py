import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
import torchaudio.transforms as T
from torchaudio.transforms import MelSpectrogram, AmplitudeToDB
from torchvision import models
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from transformers import WhisperModel, WhisperFeatureExtractor
import torchmetrics # ⭐️ 1. TorchMetrics를 메인으로 사용하도록 임포트
from torchmetrics.classification import  MulticlassAccuracy

from argparse import ArgumentParser
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from math import ceil

# ⭐️ 참고: 사용하지 않는 라이브러리(wandb, pdb 등)는 정리하는 것이 좋습니다.
# from common import APP_ROOT
from dataset import DDKDataset

# class CombinedOrdinalLoss(nn.Module):
#     def __init__(self, n_classes, class_weights=None, ordinal_weight=0.5):
#         super().__init__()
#         self.ordinal_weight = ordinal_weight
#         self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)
#         # 클래스 인덱스를 나타내는 텐서를 미리 만들어 둡니다. 예: [0, 1, 2]
#         self.register_buffer('class_indices', torch.arange(n_classes, dtype=torch.float32))

#     def forward(self, logits, targets):
#         # 1. 기본 분류 손실 (CrossEntropy)
#         ce_loss = self.ce_loss(logits, targets)

#         # 2. 순서 손실 (Ordinal Penalty)
#         # softmax 확률을 사용하여 예측 클래스의 '기대값'을 계산합니다. (미분 가능)
#         probs = F.softmax(logits, dim=1)
#         predicted_indices = torch.sum(probs * self.class_indices, dim=1)
        
#         # 예측 기대값과 실제 정답 인덱스 간의 MSE(평균 제곱 오차)를 계산하여 거리 페널티를 부여합니다.
#         ordinal_loss = F.mse_loss(predicted_indices, targets.float())

#         # 3. 두 손실을 가중합하여 최종 손실을 계산합니다.
#         combined_loss = (1 - self.ordinal_weight) * ce_loss + self.ordinal_weight * ordinal_loss
#         return combined_loss


class WhisperPostProcessLayer(nn.Module):
    def __init__(self, input_dim, output_dim=128, dropout_rate=0.3):
        super(WhisperPostProcessLayer, self).__init__()
        
        self.linear = nn.Linear(input_dim, output_dim)
        self.batch_norm = nn.BatchNorm1d(output_dim)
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
        
        # BatchNorm (need to transpose for BatchNorm1d)
        x = x.transpose(1, 2)  # B, T, output_dim -> B, output_dim, T
        x = self.batch_norm(x)  # B, output_dim, T
        x = x.transpose(1, 2)  # B, output_dim, T -> B, T, output_dim
        
        # Activation and dropout
        x = self.relu(x)  # B, T, output_dim
        x = self.dropout(x)  # B, T, output_dim
        
        # Global mean pooling
        pooled = torch.mean(x, dim=1)  # B, T, output_dim -> B, output_dim
        
        return pooled

class SMRFeatureFusionLayer(nn.Module):
    def __init__(self, input_dim = 128, output_dim=128, dropout_rate=0.3):
        super(SMRFeatureFusionLayer, self).__init__()
        self.concat_layer = nn.Linear(input_dim, output_dim)
        self.fusion_layer = nn.Linear(input_dim*3, output_dim)
        self.batch_norm = nn.BatchNorm1d(output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, smr_feature1, smr_feature2, smr_feature3):
        """
        Args:
            smr_features: Concatenated SMR features from multiple sources, shape (B, input_dim)
        Returns:
            fused_features: Processed and fused features, shape (B, output_dim)
        """
        # Linear projection: B, input_dim -> B, output_dim
        x1 = smr_feature1 + smr_feature2 + smr_feature3 # B, input_dim
        x2 = torch.cat([smr_feature1, smr_feature2, smr_feature3], dim=-1) # B, input_dim*3
        z1 = self.concat_layer(x1) # B, output_dim
        z2 = self.fusion_layer(x2) # B, output_dim
        z1 = self.relu(z1)
        z2 = self.relu(z2)
        z1 = self.dropout(z1)
        z2 = self.dropout(z2)
        z1 = self.batch_norm(z1)
        z2 = self.batch_norm(z2)
        z = z1 + z2 # B, output_dim        
        z += x1 # Residual connection # B, output_dim

        return z

class DDKWhisperModel(pl.LightningModule):
    def __init__(self, args=None):
        super().__init__()
        self.save_hyperparameters(args)

        self.n_classes = self.hparams.n_classes
        self.lr = self.hparams.lr
        self.batch_size = self.hparams.batch_size
        self.n_gpu = self.hparams.n_gpu

        # --- Whisper 모델 및 전처리기 설정 ---
        self.whisper_model = WhisperModel.from_pretrained("openai/whisper-small")
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
        whisper_hidden_size = self.whisper_model.config.d_model
        
        # --- 모델 아키텍처 ---
        self.post_whisper_process_layer1 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=128, dropout_rate=0.3)
        self.post_whisper_process_layer2 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=128, dropout_rate=0.3)
        self.post_whisper_process_layer3 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=128, dropout_rate=0.3)
        self.post_whisper_process_layer4 = WhisperPostProcessLayer(input_dim=whisper_hidden_size, output_dim=128, dropout_rate=0.3)
        self.post_whisper_batchnorm1 = nn.BatchNorm1d(128)

        self.feature_fusion_layer = SMRFeatureFusionLayer(input_dim=128, output_dim=128, dropout_rate=0.3)
    
        self.final_layer = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),    
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, 3)
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.batch_norm = nn.BatchNorm1d(128)
        # --- 손실 함수 설정 ---
        # ⭐️ 권장: class_weight는 데이터셋이 로드된 후에 계산하는 것이 더 안정적입니다.
        # 여기서는 기존 로직을 유지하되, 이 텐서가 올바른 device로 이동하는지 확인해야 합니다.
        # Lightning이 자동으로 처리해주지만, register_buffer를 사용하면 더 명시적입니다.
        class_weights_val = torch.tensor(compute_class_weight(class_weight='balanced',
                                                              classes=np.unique(np.load(self.hparams.numpy_path)),
                                                              y=np.load(self.hparams.numpy_path)), dtype=torch.float32)
        self.register_buffer('class_weights', class_weights_val)
        self.loss_fn = nn.CrossEntropyLoss(weight=class_weights_val,reduction='mean')

        # ⭐️ 2. [핵심 수정] TorchMetrics를 사용하여 메트릭 관리
        # 수동으로 리스트에 결과를 저장하고 epoch_end에서 계산하는 방식은 DDP에서 오류를 유발하고 비효율적입니다.
        # TorchMetrics는 분산 환경에서 모든 디바이스의 결과를 자동으로 동기화하고 계산해줍니다.
        metrics = torchmetrics.MetricCollection({
            'accuracy': torchmetrics.Accuracy(task="multiclass", num_classes=self.n_classes, average='micro'),
            'macro_accuracy': torchmetrics.Accuracy(task="multiclass", num_classes=self.n_classes, average='macro'),
            'macro_f1': torchmetrics.F1Score(task="multiclass", num_classes=self.n_classes, average='macro'),
            'micro_f1': torchmetrics.F1Score(task="multiclass", num_classes=self.n_classes, average='micro')
        })
        self.train_metrics = metrics.clone(prefix='train/')
        self.val_metrics = metrics.clone(prefix='val/')
        self.test_metrics = metrics.clone(prefix='test/')
        self.macro_avg_metric = MulticlassAccuracy(num_classes=self.n_classes,average='macro')
        self.micro_avg_metric = MulticlassAccuracy(num_classes=self.n_classes,average='micro')
    # ⭐️ 3. [삭제] 더 이상 수동으로 결과를 저장할 필요가 없으므로 리스트들을 제거합니다.
        self.validation_step_outputs = []
        self.test_step_outputs = []
    # self.state = []
    # self.test_step_output = []

    def setup(self, stage: str):
        # ⭐️ 권장: 데이터셋 관련 설정은 setup hook에서 하는 것이 좋습니다.
        # __init__은 모델 구조만 정의하고, 데이터 관련 로직은 여기서 처리합니다.
        self.train_dataset = DDKDataset(self.hparams.train_csv_path)
        self.valid_dataset = DDKDataset(self.hparams.valid_csv_path)
        self.test_dataset = DDKDataset(self.hparams.test_csv_path)

    def train_dataloader(self):
        # ⭐️ 권장: num_workers를 0보다 큰 값으로 설정하면 데이터 로딩 성능이 크게 향상됩니다.
        # CPU 코어 수 등을 고려하여 os.cpu_count() 등으로 설정할 수 있습니다.
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=4, shuffle=True, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, num_workers=4, shuffle=False, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=1, num_workers=4, shuffle=False, pin_memory=True)

    def forward(self, audio_input1, audio_input2, audio_input3, audio_input4):
        input_features1 = self.feature_extractor(audio_input1.squeeze(1).tolist(), return_tensors="pt", sampling_rate=16000).input_features.to(self.device)
        input_features2 = self.feature_extractor(audio_input2.squeeze(1).tolist(), return_tensors="pt", sampling_rate=16000).input_features.to(self.device)
        input_features3 = self.feature_extractor(audio_input3.squeeze(1).tolist(), return_tensors="pt", sampling_rate=16000).input_features.to(self.device)
        input_features4 = self.feature_extractor(audio_input4.squeeze(1).tolist(), return_tensors="pt", sampling_rate=16000).input_features.to(self.device)
        
        whisper_output1 = self.whisper_model.encoder(input_features1).last_hidden_state
        whisper_output2 = self.whisper_model.encoder(input_features2).last_hidden_state
        whisper_output3 = self.whisper_model.encoder(input_features3).last_hidden_state
        whisper_output4 = self.whisper_model.encoder(input_features4).last_hidden_state
        
        whisper_feature1 = self.post_whisper_process_layer1(whisper_output1)
        whisper_feature2 = self.post_whisper_process_layer2(whisper_output2)
        whisper_feature3 = self.post_whisper_process_layer3(whisper_output3)
        
        smr_feature = self.feature_fusion_layer(whisper_feature1, whisper_feature2, whisper_feature3)
        
        amr_feature = self.post_whisper_process_layer4(whisper_output4)
        
        combined_feature = torch.cat((smr_feature, amr_feature), dim=-1)
        
        out = self.final_layer(combined_feature)
        
        return out

    def _shared_step(self, batch):
        audio1, audio2, audio3, audio4, y = batch
        audio1 = pad_sequence(audio1, batch_first=True, padding_value=0)
        audio2 = pad_sequence(audio2, batch_first=True, padding_value=0)
        audio3 = pad_sequence(audio3, batch_first=True, padding_value=0)
        audio4 = pad_sequence(audio4, batch_first=True, padding_value=0)
        logits = self(audio1, audio2, audio3, audio4)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)
        return loss, y, preds

    def training_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        # ⭐️ 4. [핵심 수정] 메트릭 객체를 업데이트합니다.
        self.train_metrics.update(preds, y)
        return loss # ⭐️ 권장: training_step에서는 loss만 반환하는 것이 가장 깔끔합니다.

    def on_train_epoch_end(self):
        # ⭐️ 5. [핵심 수정] epoch이 끝날 때 누적된 메트릭을 계산하고 로그합니다.
        self.log_dict(self.train_metrics.compute(), on_step=False, on_epoch=True)
        # self.train_metrics.reset() # .compute() 호출 시 자동으로 리셋됩니다.

    def validation_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        ret = {'val_loss': loss, 'preds' : preds, 'true' : y}
        self.validation_step_outputs.append(ret)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        # ⭐️ 6. [핵심 수정] validation_step에서도 메트릭 객체만 업데이트합니다.
        self.val_metrics.update(preds, y)
        # 수동으로 리스트에 append할 필요가 없습니다.

    def on_validation_epoch_end(self):
        outputs = self.validation_step_outputs
        if len(outputs) == 0:
            return

        # DDP 환경에서 all_gather를 사용할 때 flatten 처리
        if self.trainer.world_size > 1:
            gathered_outputs = self.all_gather(outputs)
            # gathered_outputs는 [world_size, batch_size, ...] 형태
            flat_outputs = []
            for rank_outputs in gathered_outputs:
                flat_outputs.extend(rank_outputs)
            outputs = flat_outputs

        all_preds = torch.cat([x['preds'] for x in outputs])
        all_true = torch.cat([x['true'] for x in outputs])
        avg_loss = torch.stack([x['val_loss'] for x in outputs]).mean()

        # torchmetrics 계산 (이 부분은 보통 형태에 너그러워 에러가 나지 않습니다)
        macro_avg_acc = self.macro_avg_metric(all_preds, all_true)
        micro_avg_acc = self.micro_avg_metric(all_preds, all_true)
        
        # ⭐️ [수정] sklearn.metrics에 전달하기 전 .flatten()을 호출하여 1D 배열로 만듭니다.
        true_np = all_true.cpu().numpy().flatten()
        preds_np = all_preds.cpu().numpy().flatten()
        
        macro_f1 = f1_score(true_np, preds_np, average='macro')
        micro_f1 = f1_score(true_np, preds_np, average='micro')

        # Confusion Matrix 계산
        cm = confusion_matrix(true_np, preds_np)

        # 로그 기록
        self.log("val/loss", avg_loss, prog_bar=True, on_epoch=True)
        self.log("val/macro_acc", macro_avg_acc, prog_bar=True, on_epoch=True)
        self.log("val/micro_acc", micro_avg_acc, prog_bar=True, on_epoch=True)
        self.log("val/micro_f1", micro_f1, prog_bar=True, on_epoch=True)
        self.log("val/macro_f1", macro_f1, prog_bar=True, on_epoch=True)

        # Validation 결과 출력 (테스트 모드일 때만)
        if not self.training:
            print("\n--- Validation Results ---")
            print(f"Validation Macro Accuracy: {macro_avg_acc:.4f}")
            print(f"Validation Micro Accuracy: {micro_avg_acc:.4f}")
            print(f"Validation Macro F1 Score: {macro_f1:.4f}")
            print(f"Validation Micro F1 Score: {micro_f1:.4f}")

            print("\n--- Validation Confusion Matrix ---")
            print(cm)

        if self.trainer.is_global_zero:
            current_epoch = self.current_epoch
            savename = f"./cm_logs/val_confusion_matrix_epoch{current_epoch}.png"
            self.cm_view(true_np, preds_np, subset="Validation", savename=savename)
            
        self.validation_step_outputs.clear()


    def test_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.log("test/loss", loss)
        self.test_metrics.update(preds, y)
        self.test_step_outputs.append({'preds': preds, 'true': y})
        # ⭐️ 9. [개선] test 시에는 모든 예측과 정답을 모아서 CM을 그려야 하므로 반환합니다.
        return {'preds': preds, 'true': y}

    def on_test_epoch_end(self):
        outputs = self.test_step_outputs
        if len(outputs) == 0:
            return

        # DDP 환경에서 all_gather를 사용할 때 flatten 처리
        if self.trainer.world_size > 1:
            gathered_outputs = self.all_gather(outputs)
            # gathered_outputs는 [world_size, batch_size, ...] 형태
            flat_outputs = []
            for rank_outputs in gathered_outputs:
                flat_outputs.extend(rank_outputs)
            outputs = flat_outputs

        all_preds = torch.cat([x['preds'] for x in outputs])
        all_true = torch.cat([x['true'] for x in outputs])

        macro_avg_acc = self.macro_avg_metric(all_preds, all_true)
        micro_avg_acc = self.micro_avg_metric(all_preds, all_true)
        true_np = all_true.cpu().numpy().flatten()
        preds_np = all_preds.cpu().numpy().flatten()
        macro_f1 = f1_score(true_np, preds_np, average='macro')
        micro_f1 = f1_score(true_np, preds_np, average='micro')

        # Confusion Matrix 계산
        cm = confusion_matrix(true_np, preds_np)

        print("\n--- Test Results ---")
        print(f"Test Macro Accuracy: {macro_avg_acc:.4f}")
        print(f"Test Micro Accuracy: {micro_avg_acc:.4f}")
        print(f"Test Macro F1 Score: {macro_f1:.4f}")
        print(f"Test Micro F1 Score: {micro_f1:.4f}")

        print("\n--- Confusion Matrix ---")
        print(cm)
        
        # test_cm 디렉토리가 없으면 생성
        import os
        os.makedirs("test_cm", exist_ok=True)
        self.cm_view(true_np, preds_np, subset="Test", savename="test_cm/test_confusion_matrix.png")

        self.test_step_outputs.clear()
        # ⭐️ 10. [핵심 수정] Test 단계에서도 torchmetrics를 사용해 최종 성능을 계산합니다.
        # test_metrics_computed = self.test_metrics.compute()
        # print("\n--- Test Results ---")
        # for key, value in test_metrics_computed.items():
        #     print(f"{key}: {value.item():.4f}")
        
        # ⭐️ 11. [개선] 모든 `test_step`의 출력을 `trainer.test`가 자동으로 모아주므로,
        # Confusion Matrix를 그리기 위해 이 값을 사용합니다. (Lightning 2.0+ 기준)
        # 하지만 이전 버전 호환성을 위해 `all_gather`를 사용하는 것이 더 안정적일 수 있습니다.
        # 이 코드에서는 torchmetrics로 이미 계산했으므로 추가 계산은 불필요합니다.
        # Confusion Matrix는 여전히 유용하므로, 모든 예측/정답을 모아서 그려야 합니다.
        # 이 예제에서는 시각화 로직은 그대로 두되, 메트릭 출력은 torchmetrics 결과를 사용합니다.
        # preds = torch.cat([x['preds'] for x in outputs])
        # true = torch.cat([x['true'] for x in outputs])
        # self.cm_view(true.cpu().numpy(), pred.cpu().numpy(), subset="Test set", savename="test_confusion_matrix.png")


    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.01)
        # ⭐️ 권장: 스케줄러 설정이 복잡하다면 Lightning의 자동 최적화 기능을 활용할 수 있습니다.
        # 여기서는 기존 설정을 유지합니다.
        steps_per_epoch = len(self.train_dataloader())
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.lr, epochs=self.trainer.max_epochs, steps_per_epoch=steps_per_epoch)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
    
    # ⭐️ 12. [정리] 불필요한 프로퍼티나 복잡한 함수는 제거하여 가독성을 높입니다.
    # num_training_steps 프로퍼티는 스케줄러 설정 시 자동으로 계산되므로 명시적으로 필요하지 않습니다.

    def cm_view(self, true_y, pred_y, subset="Validation", savename="confusion_matrix.png"):
        # ⭐️ 권장: 이 함수는 순수하게 시각화만 담당하도록 단순화하는 것이 좋습니다.
        # 메트릭 계산은 torchmetrics가 담당합니다.

        # 폴더가 없으면 생성
        import os
        save_dir = os.path.dirname(savename)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)

        cf = confusion_matrix(true_y, pred_y)
        macro_avg_acc = self.macro_avg_metric(torch.tensor(pred_y).cuda(),torch.tensor(true_y).cuda())
        micro_avg_acc = self.micro_avg_metric(torch.tensor(pred_y).cuda(),torch.tensor(true_y).cuda())
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cf, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=range(self.n_classes), yticklabels=range(self.n_classes))
        plt.title(f"balanced_accuracy: {macro_avg_acc*100:.2f}%,  accuracy: {micro_avg_acc*100:.2f}%",fontsize=8)
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig(savename)
        plt.close(fig)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--n_gpu', type=int, default=4) # 사용될 GPU 수
    parser.add_argument('--n_classes', type=int, default=3)
    parser.add_argument("--numpy_path", type=str, default="data/train_severity.npy")
    parser.add_argument('--train_csv_path', type=str, default="data/v1.9.2/train_complete.csv")
    parser.add_argument('--valid_csv_path', type=str, default="data/v1.9.2/valid_complete.csv")
    parser.add_argument('--test_csv_path', type=str, default="data/v1.9.2/test_complete.csv")
    parser.add_argument('--is_train', action = 'store_true', default=False)
    args = parser.parse_args()

    model = DDKWhisperModel(args=args)

    # checkpoints 디렉토리가 없으면 생성
    import os
    os.makedirs("checkpoints", exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/",
        filename="whisper_{epoch:02d}_{macro_acc:.4f}",
        save_top_k=5,
        monitor="val/macro_acc", # ⭐️ TorchMetrics에서 로그한 이름과 일치시킵니다.
        mode="max",
    )
    
    # ⭐️ devices 인자에 GPU 수를 직접 전달하는 것이 더 명확합니다.
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=[0,1,2,3,4,5,6,7], # 사용할 GPU 번호 리스트
        callbacks=[checkpoint_callback],
        # ⭐️ 권장: strategy='ddp'를 명시적으로 지정하면 좋습니다. (보통은 auto로 잘 동작합니다)
        strategy='ddp_find_unused_parameters_true', # DDP 사용 시 특정 레이어가 사용되지 않을 때 발생하는 오류 방지
        # log_every_n_steps=10
    )
    
    # ⭐️ 13. [개선] is_train 플래그 대신 trainer의 fit, test 메서드를 직접 호출하는 것이 표준적인 방식입니다.
    # 스크립트 실행 시 원하는 동작을 선택하도록 인자를 추가할 수 있습니다.
    # 예: python your_script.py --action train
    if args.is_train:
        print("Training the model...")
        trainer.fit(model)
    else:
        trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator="gpu",
        devices=[0], # 사용할 GPU 번호 리스트
        callbacks=[checkpoint_callback],
        # ⭐️ 권장: strategy='ddp'를 명시적으로 지정하면 좋습니다. (보통은 auto로 잘 동작합니다)
        strategy='ddp_find_unused_parameters_true', # DDP 사용 시 특정 레이어가 사용되지 않을 때 발생하는 오류 방지
        # log_every_n_steps=10
    )
        print("\nTesting the model...")
        # Validation 성능 평가
        print("Evaluating on validation dataset...")
        trainer.validate(model, ckpt_path="checkpoints/whisper_epoch=84_macro_acc=0.0000.ckpt")

        # Test 성능 평가
        print("Evaluating on test dataset...")
        trainer.test(model, ckpt_path="checkpoints/whisper_epoch=84_macro_acc=0.0000.ckpt") # 가장 좋은 체크포인트로 테스트