import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import os
import sys

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from argparse import ArgumentParser
from dataset import MultiTaskFusionDataset
from common import AUDIO_DATA_HOME
from training_utils import (
    is_rank_zero, create_checkpoint_directory, find_checkpoints_in_directory,
    test_all_checkpoints, DetailedModelCheckpoint
)
from model_components import BaseWhisperModel, AttentionPooling


class MultiTaskSpeakerFusionHierarchicalModel(BaseWhisperModel):
    """
    Multi-Task Speaker Fusion 모델 with Hierarchical Fusion
    (Paragraph + DDK + MPT)

    아키텍처:
    1. Paragraph segments -> Whisper Encoder -> Attention Pooling -> Paragraph Embedding [256]
    2. DDK tasks (4개) -> Whisper Encoder -> Attention Pooling -> DDK Embedding [256]
    3. MPT tasks (3개) -> Whisper Encoder -> Attention Pooling -> MPT Embedding [256]

    4. Hierarchical Fusion:
       Level 1 (Task-Level Fusion):
         - DDK [256] + MPT [256] -> Fusion Layer -> Task Fused [256]

       Level 2 (Semantic-Level Fusion):
         - Paragraph [256] + Task Fused [256] -> Fusion Layer -> Final Fused [256]

       Classification:
         - Final Fused [256] -> Classifier -> Logits [n_classes]

    개선 사항:
    - 유사한 태스크(DDK, MPT)를 먼저 융합하여 task-level 정보 추출
    - 의미적 태스크(Paragraph)와 task-level 정보를 다시 융합
    - 각 레벨의 융합에 Attention 메커니즘 적용
    - 계층적 구조로 정보의 추상화 수준 분리
    """

    def __init__(self, args=None):
        super().__init__(args)

        # Paragraph용 Attention Pooling
        self.paragraph_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )
        # DDK용 Attention Pooling
        self.ddk_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )
        # MPT용 Attention Pooling
        self.mpt_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )
        # === Level 1: Task-Level Fusion (DDK + MPT) ===
        self.task_level_fusion = torch.nn.Sequential(
            torch.nn.Linear(512, 256),  # Concatenate DDK + MPT
            torch.nn.LayerNorm(256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )
        # Task-Level Attention: DDK와 MPT에 대한 가중치 학습
        self.task_level_attention = torch.nn.Sequential(
            torch.nn.Linear(512, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 2),  # DDK, MPT에 대한 attention weight
            torch.nn.Softmax(dim=-1)
        )
        # === Level 2: Semantic-Level Fusion (Paragraph + Task Fused) ===
        self.semantic_level_fusion = torch.nn.Sequential(
            torch.nn.Linear(512, 256),  # Concatenate Paragraph + Task Fused
            torch.nn.LayerNorm(256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )
        # Semantic-Level Attention: Paragraph와 Task Fused에 대한 가중치 학습
        self.semantic_level_attention = torch.nn.Sequential(
            torch.nn.Linear(512, 128),
            torch.nn.Tanh(),
            torch.nn.Linear(128, 2),  # Paragraph, Task Fused에 대한 attention weight
            torch.nn.Softmax(dim=-1)
        )
        # Classifier는 BaseWhisperModel에서 이미 정의됨 (input_dim=256)

        # 테스트용 화자 ID 저장
        self.test_speaker_ids = []

        # 사전학습된 모델 가중치 로드
        if hasattr(args, 'pretrained_paragraph_ckpt') and args.pretrained_paragraph_ckpt:
            self.load_pretrained_paragraph_weights(args.pretrained_paragraph_ckpt)

        if hasattr(args, 'pretrained_ddk_ckpt') and args.pretrained_ddk_ckpt:
            self.load_pretrained_ddk_weights(args.pretrained_ddk_ckpt)

        if hasattr(args, 'pretrained_mpt_ckpt') and args.pretrained_mpt_ckpt:
            self.load_pretrained_mpt_weights(args.pretrained_mpt_ckpt)

        # Encoder freeze 설정
        if hasattr(args, 'freeze_encoder') and args.freeze_encoder:
            self.freeze_whisper_encoder()

    def load_pretrained_paragraph_weights(self, ckpt_path):
        """Paragraph Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained Paragraph weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu')
        state_dict = checkpoint['state_dict']

        # Paragraph Attention Pooling 가중치 로드
        paragraph_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in paragraph_attention_keys:
            new_key = key.replace('attention_pooling', 'paragraph_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def load_pretrained_ddk_weights(self, ckpt_path):
        """DDK Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained DDK weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu')
        state_dict = checkpoint['state_dict']

        # DDK Attention Pooling 가중치 로드
        ddk_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in ddk_attention_keys:
            new_key = key.replace('attention_pooling', 'ddk_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def load_pretrained_mpt_weights(self, ckpt_path):
        """MPT Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained MPT weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu')
        state_dict = checkpoint['state_dict']

        # MPT Attention Pooling 가중치 로드
        mpt_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in mpt_attention_keys:
            new_key = key.replace('attention_pooling', 'mpt_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def freeze_whisper_encoder(self):
        """Whisper Encoder와 post-processing layer 동결"""
        if is_rank_zero():
            print("\n❄️  Freezing Whisper Encoder and post-processing layer")

        for param in self.whisper_model.encoder.parameters():
            param.requires_grad = False

        for param in self.post_whisper_layer.parameters():
            param.requires_grad = False

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성
        split_base = os.path.join(AUDIO_DATA_HOME, "split")
        metadata_path = os.path.join(split_base, "speaker_metadata_v1.9.2.json")

        # Paragraph segments 경로
        paragraph_segments_base = os.path.join(split_base, "006_segments")

        # DDK complete_files 경로
        complete_files_dir = os.path.join(split_base, "complete_files")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋
            train_paragraph_json = os.path.join(paragraph_segments_base, "train_006_segments_complete.json")
            train_complete_files_json = os.path.join(complete_files_dir, "train_complete_files_v1.9.2.json")

            valid_paragraph_json = os.path.join(paragraph_segments_base, "valid_006_segments_complete.json")
            valid_complete_files_json = os.path.join(complete_files_dir, "valid_complete_files_v1.9.2.json")

            self.train_dataset = MultiTaskFusionDataset(
                train_paragraph_json, train_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_segments=self.hparams.max_segments
            )
            self.valid_dataset = MultiTaskFusionDataset(
                valid_paragraph_json, valid_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_segments=self.hparams.max_segments
            )
            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
            self.setup_class_weights(train_labels)

        if stage == "test" or stage is None:
            # 테스트용 데이터셋
            test_paragraph_json = os.path.join(paragraph_segments_base, "test_006_segments_complete.json")
            test_complete_files_json = os.path.join(complete_files_dir, "test_complete_files_v1.9.2.json")

            self.test_dataset = MultiTaskFusionDataset(
                test_paragraph_json, test_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_segments=self.hparams.max_segments
            )
            # 테스트 데이터셋 통계 출력
            print(f"[Test Dataset] 로딩된 총 화자 수: {len(self.test_dataset.samples)}")

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

    def forward(self, paragraph_audios_list, paragraph_lengths, ddk_audios_batch, mpt_audios_batch):
        """
        Args:
            paragraph_audios_list: 패딩된 Paragraph 세그먼트 리스트 (B, N_para, T)
            paragraph_lengths: 각 화자의 실제 Paragraph 세그먼트 수 (B,)
            ddk_audios_batch: DDK 태스크 오디오 배치 (B, 4, T)
            mpt_audios_batch: MPT 태스크 오디오 배치 (B, 3, T)
        Returns:
            logits: 분류 결과 (B, n_classes)
        """
        batch_size = len(paragraph_lengths)

        # === 1. Paragraph 처리 ===
        max_paragraph_segments = paragraph_audios_list.size(1)
        paragraph_all_segments = paragraph_audios_list.reshape(
            batch_size * max_paragraph_segments, -1
        )
        # Feature extraction - Paragraph
        paragraph_audio_list = []
        for i in range(batch_size * max_paragraph_segments):
            audio_sample = paragraph_all_segments[i].squeeze().cpu().numpy()
            paragraph_audio_list.append(audio_sample)

        paragraph_inputs = self.feature_extractor(
            paragraph_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        paragraph_input_features = paragraph_inputs.input_features.to(self.device)

        # Whisper encoder - Paragraph
        paragraph_whisper_output = self.whisper_model.encoder(paragraph_input_features).last_hidden_state

        # Post-processing - Paragraph: (B*N_para, T, D) -> (B*N_para, 256)
        paragraph_embeddings = self.post_whisper_layer(paragraph_whisper_output)

        # Reshape to (B, N_para, 256)
        paragraph_embeddings = paragraph_embeddings.reshape(batch_size, max_paragraph_segments, -1)

        # Attention Pooling - Paragraph: (B, N_para, 256) -> (B, 256)
        paragraph_embedding, _ = self.paragraph_attention_pooling(paragraph_embeddings, paragraph_lengths)

        # === 2. DDK 처리 ===
        num_ddk_tasks = 4
        ddk_all_tasks = ddk_audios_batch.reshape(batch_size * num_ddk_tasks, -1)

        # Feature extraction - DDK
        ddk_audio_list = []
        for i in range(batch_size * num_ddk_tasks):
            audio_sample = ddk_all_tasks[i].squeeze().cpu().numpy()
            ddk_audio_list.append(audio_sample)

        ddk_inputs = self.feature_extractor(
            ddk_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        ddk_input_features = ddk_inputs.input_features.to(self.device)

        # Whisper encoder - DDK
        ddk_whisper_output = self.whisper_model.encoder(ddk_input_features).last_hidden_state

        # Post-processing - DDK: (B*4, T, D) -> (B*4, 256)
        ddk_embeddings = self.post_whisper_layer(ddk_whisper_output)

        # Reshape to (B, 4, 256)
        ddk_embeddings = ddk_embeddings.reshape(batch_size, num_ddk_tasks, -1)

        # Attention Pooling - DDK: (B, 4, 256) -> (B, 256)
        ddk_lengths = torch.tensor([4] * batch_size, device=self.device)
        ddk_embedding, _ = self.ddk_attention_pooling(ddk_embeddings, ddk_lengths)

        # === 3. MPT 처리 ===
        num_mpt_tasks = 3
        mpt_all_tasks = mpt_audios_batch.reshape(batch_size * num_mpt_tasks, -1)

        # Feature extraction - MPT
        mpt_audio_list = []
        for i in range(batch_size * num_mpt_tasks):
            audio_sample = mpt_all_tasks[i].squeeze().cpu().numpy()
            mpt_audio_list.append(audio_sample)

        mpt_inputs = self.feature_extractor(
            mpt_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        mpt_input_features = mpt_inputs.input_features.to(self.device)

        # Whisper encoder - MPT
        mpt_whisper_output = self.whisper_model.encoder(mpt_input_features).last_hidden_state

        # Post-processing - MPT: (B*3, T, D) -> (B*3, 256)
        mpt_embeddings = self.post_whisper_layer(mpt_whisper_output)

        # Reshape to (B, 3, 256)
        mpt_embeddings = mpt_embeddings.reshape(batch_size, num_mpt_tasks, -1)

        # Attention Pooling - MPT: (B, 3, 256) -> (B, 256)
        mpt_lengths = torch.tensor([3] * batch_size, device=self.device)
        mpt_embedding, _ = self.mpt_attention_pooling(mpt_embeddings, mpt_lengths)

        # === 4. Level 1: Task-Level Fusion (DDK + MPT) ===
        # Concatenate DDK and MPT: (B, 512)
        task_concat = torch.cat([ddk_embedding, mpt_embedding], dim=-1)

        # Task-level attention weights
        task_attention_weights = self.task_level_attention(task_concat)  # (B, 2)

        # Weighted task embeddings
        ddk_weighted = task_attention_weights[:, 0:1] * ddk_embedding  # (B, 256)
        mpt_weighted = task_attention_weights[:, 1:2] * mpt_embedding  # (B, 256)

        # Concatenate weighted embeddings
        task_weighted_concat = torch.cat([ddk_weighted, mpt_weighted], dim=-1)  # (B, 512)

        # Task-level fusion
        task_fused_embedding = self.task_level_fusion(task_weighted_concat)  # (B, 256)

        # === 5. Level 2: Semantic-Level Fusion (Paragraph + Task Fused) ===
        # Concatenate Paragraph and Task Fused: (B, 512)
        semantic_concat = torch.cat([paragraph_embedding, task_fused_embedding], dim=-1)

        # Semantic-level attention weights
        semantic_attention_weights = self.semantic_level_attention(semantic_concat)  # (B, 2)

        # Weighted semantic embeddings
        paragraph_weighted = semantic_attention_weights[:, 0:1] * paragraph_embedding  # (B, 256)
        task_fused_weighted = semantic_attention_weights[:, 1:2] * task_fused_embedding  # (B, 256)

        # Concatenate weighted embeddings
        semantic_weighted_concat = torch.cat([paragraph_weighted, task_fused_weighted], dim=-1)  # (B, 512)

        # Semantic-level fusion
        final_fused_embedding = self.semantic_level_fusion(semantic_weighted_concat)  # (B, 256)

        # Attention weights 출력 (디버깅용)
        if self.training and is_rank_zero():
            if not hasattr(self, '_step_counter'):
                self._step_counter = 0
            self._step_counter += 1
            if self._step_counter % 100 == 0:
                print(f"\n📊 Task-Level Attention: DDK={task_attention_weights[0, 0].item():.4f}, MPT={task_attention_weights[0, 1].item():.4f}")
                print(f"📊 Semantic-Level Attention: Paragraph={semantic_attention_weights[0, 0].item():.4f}, Task Fused={semantic_attention_weights[0, 1].item():.4f}")

        # Classification
        logits = self.classifier(final_fused_embedding)

        return logits

    def _shared_step(self, batch):
        paragraph_audios_list, ddk_audios_batch, mpt_audios_batch, y, speaker_ids = batch

        # 각 화자의 실제 Paragraph 세그먼트 수 계산
        paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=self.device)

        # 패딩 처리: 배치 내 최대 세그먼트 수에 맞춰 패딩
        max_segments = max(paragraph_lengths)
        padded_segments = []

        for segs in paragraph_audios_list:
            if len(segs) < max_segments:
                padding_count = max_segments - len(segs)
                zero_seg = torch.zeros_like(segs[0])
                segs = segs + [zero_seg] * padding_count

            stacked = torch.stack(segs, dim=0)
            padded_segments.append(stacked)

        # 배치 스택: (B, N_para, T)
        paragraph_audios_tensor = torch.stack(padded_segments, dim=0).to(self.device)

        # DDK와 MPT는 이미 텐서 형태
        ddk_audios_batch = ddk_audios_batch.to(self.device)
        mpt_audios_batch = mpt_audios_batch.to(self.device)

        logits = self(paragraph_audios_tensor, paragraph_lengths, ddk_audios_batch, mpt_audios_batch)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)

        return loss, y, preds

    def on_validation_epoch_end(self):
        """Validation epoch 종료 시 Attention 가중치 출력"""
        super().on_validation_epoch_end()

        # Attention 가중치는 배치별로 다르므로 여기서는 출력하지 않음

    def get_wav_file_from_batch(self, batch_idx):
        """배치 인덱스에서 화자 ID를 가져오는 메서드"""
        sample = self.test_dataset.samples[batch_idx]
        return sample['speaker_id']

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=4,
            shuffle=True,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            num_workers=4,
            shuffle=False,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    def _collate_fn(self, batch):
        """
        배치 내 화자들의 Paragraph 세그먼트, DDK 태스크, MPT 태스크를 처리하는 collate 함수
        """
        paragraph_audios_list = []
        ddk_audios_list = []
        mpt_audios_list = []
        labels = []
        speaker_ids = []

        for paragraph_audios, ddk_audios, mpt_audios, label, speaker_id in batch:
            paragraph_audios_list.append(paragraph_audios)
            ddk_audios_list.append(ddk_audios)
            mpt_audios_list.append(mpt_audios)
            labels.append(label)
            speaker_ids.append(speaker_id)

        # DDK와 MPT는 배치로 스택
        ddk_audios_batch = torch.stack(ddk_audios_list, dim=0)
        mpt_audios_batch = torch.stack(mpt_audios_list, dim=0)
        labels = torch.stack(labels)

        return paragraph_audios_list, ddk_audios_batch, mpt_audios_batch, labels, speaker_ids


if __name__ == "__main__":

    """
    사용 예시:

    # 1. 사전학습 모델 없이 처음부터 학습 (비추천)
    python training/speaker_fusion/whisper_multitask_speaker_fusion_hierarchical.py --is_train --model_architecture multitask_hierarchical --max_segments 10

    # 2. 사전학습된 Paragraph, DDK, MPT 모델에서 가중치 로딩 + Encoder 동결 (권장)
    CUDA_VISIBLE_DEVICES=3 python training/speaker_fusion/whisper_multitask_speaker_fusion_hierarchical.py \
        --is_train \
        --model_architecture multitask_hierarchical_freeze \
        --max_segments 10 \
        --pretrained_paragraph_ckpt checkpoints/speaker_fusion/paragraph/speaker_fusion_freeze/exp_20251001_011100/speaker_fusion_freeze-epoch=04-val_macro_acc=0.8064.ckpt \
        --pretrained_ddk_ckpt checkpoints/speaker_fusion/task_ddk/ddk_speaker_fusion_freeze/exp_20251001_012605/ddk_speaker_fusion_freeze-epoch=04-val_macro_acc=0.7830.ckpt \
        --pretrained_mpt_ckpt checkpoints/speaker_fusion/task_mpt/mpt_speaker_fusion_freeze/exp_20251001_022838/mpt_speaker_fusion_freeze-epoch=02-val_macro_acc=0.7688.ckpt \
        --freeze_encoder \
        --lr 1e-4 \
        --batch_size 8 \
        --max_epochs 10 \
        --n_gpu 1

    # 3. 사전학습된 모델 로딩 + Encoder도 함께 Fine-tuning
    python training/speaker_fusion/whisper_multitask_speaker_fusion_hierarchical.py \
        --is_train \
        --model_architecture multitask_hierarchical_finetune \
        --max_segments 10 \
        --pretrained_paragraph_ckpt checkpoints/speaker_fusion/paragraph/speaker_fusion/exp_xxx/model.ckpt \
        --pretrained_ddk_ckpt checkpoints/speaker_fusion/ddk/ddk_speaker_fusion/exp_xxx/model.ckpt \
        --pretrained_mpt_ckpt checkpoints/speaker_fusion/mpt/mpt_speaker_fusion/exp_xxx/model.ckpt

    # 4. 특정 체크포인트로 테스트
    python training/speaker_fusion/whisper_multitask_speaker_fusion_hierarchical.py --ckpt_path checkpoints/speaker_fusion/multitask/multitask_hierarchical/exp_xxx/model.ckpt --max_segments 10

    # 5. 모든 체크포인트 성능 비교 테스트
    python training/speaker_fusion/whisper_multitask_speaker_fusion_hierarchical.py --test_all_checkpoints --checkpoint_dir checkpoints/speaker_fusion/multitask/multitask_hierarchical/exp_xxx/ --max_segments 10

    결과 저장 구조:
    checkpoints/
    └── speaker_fusion/
        └── multitask/
            ├── multitask_fusion/          # 기존 모델
            ├── multitask_adaptive/        # Task-Adaptive Weights 모델
            ├── multitask_residual/        # Residual Fusion 모델
            └── multitask_hierarchical/    # Hierarchical Fusion 모델 (NEW)
                ├── exp_20251001_120000/
                └── exp_20251001_130000/

    test_results/
    └── speaker_fusion/
        └── multitask/
            ├── multitask_fusion/          # 기존 모델 결과
            ├── multitask_adaptive/        # Task-Adaptive Weights 모델 결과
            ├── multitask_residual/        # Residual Fusion 모델 결과
            └── multitask_hierarchical/    # Hierarchical Fusion 모델 결과 (NEW)
                ├── exp_20251001_120000/
                └── exp_20251001_130000/
    """
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--n_classes', type=int, default=3)

    # Multi-Task Fusion 파라미터
    parser.add_argument('--max_segments', type=int, default=None, help='Maximum number of paragraph segments per speaker (None = use all)')
    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file for testing')

    # 사전학습 모델 로딩 파라미터
    parser.add_argument('--pretrained_paragraph_ckpt', type=str, default=None, help='Path to pretrained paragraph speaker fusion model checkpoint')
    parser.add_argument('--pretrained_ddk_ckpt', type=str, default=None, help='Path to pretrained DDK speaker fusion model checkpoint')
    parser.add_argument('--pretrained_mpt_ckpt', type=str, default=None, help='Path to pretrained MPT speaker fusion model checkpoint')
    parser.add_argument('--freeze_encoder', action='store_true', help='Freeze Whisper Encoder and post-processing layer (only train fusion layers)')

    # 실험 조직화를 위한 파라미터들
    parser.add_argument('--is_multi_task', action='store_true', default=True, help='Whether this is a multi-task experiment')
    parser.add_argument('--model_architecture', type=str, default='multitask_hierarchical', help='Model architecture name for folder organization')
    parser.add_argument('--experiment_id', type=str, default=None, help='Unique experiment ID. If not provided, timestamp-based ID will be generated')
    parser.add_argument('--test_all_checkpoints', action='store_true', default=False, help='Test all checkpoints in the checkpoint directory for performance comparison')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory containing checkpoints to test (required when using --test_all_checkpoints)')

    args = parser.parse_args()

    model = MultiTaskSpeakerFusionHierarchicalModel(args=args)

    # PyTorch 성능 최적화 설정
    torch.set_float32_matmul_precision('medium')

    # DDP 전략 설정
    if args.n_gpu > 1:
        ddp_strategy = DDPStrategy(
            find_unused_parameters=False,
            static_graph=True
        )
        sync_batchnorm = True
    else:
        ddp_strategy = "auto"
        sync_batchnorm = False

    # 학습 모드일 때만 체크포인트 디렉토리 생성


    if args.is_train:
        # 계층적 체크포인트 디렉토리 생성
        checkpoint_dir, experiment_id = create_checkpoint_directory(
            task_code="multitask",
            is_multi_task=args.is_multi_task,
            model_architecture=args.model_architecture,
            experiment_id=args.experiment_id,
            script_path=__file__
        )
        # 추가 메타데이터 정보
        training_metadata = {
            "script_name": __file__,
            "command_line_args": vars(args),
            "experiment_organization": {
                "task_code": "multitask",
                "is_multi_task": args.is_multi_task,
                "model_architecture": args.model_architecture,
                "experiment_id": experiment_id,
                "checkpoint_directory": checkpoint_dir
            },
            "model_details": {
                "model_type": "Multi-Task Speaker Fusion with Hierarchical Fusion (Paragraph + DDK + MPT)",
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": not args.freeze_encoder,
                "decoder_trainable": False,
                "fusion_method": "Hierarchical Fusion (Level 1: DDK+MPT, Level 2: Paragraph+TaskFused)",
                "max_paragraph_segments": args.max_segments,
                "num_ddk_tasks": 4,
                "num_mpt_tasks": 3,
                "improvement": "계층적 융합으로 task-level과 semantic-level 정보를 분리하여 학습, 각 레벨에 Attention 메커니즘 적용"
            },
            "data_preprocessing": {
                "sampling_rate": 16000,
                "max_audio_length_seconds": 30,
                "padding": "max_length",
                "truncation": True,
                "aggregation_level": "speaker"
            },
            "task_info": {
                "paragraph_task": "006",
                "ddk_tasks": ['002', '003', '004', '005'],
                "mpt_tasks": ['001', '007', '008'],
                "task_type": "Multi-Task (Paragraph + DDK + MPT)"
            }
        }

        # 파일명에 모델 아키텍처 정보 포함
        filename_template = f"{args.model_architecture}-{{epoch:02d}}-{{val_macro_acc:.4f}}"

        checkpoint_callback = DetailedModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=filename_template,
            save_top_k=5,
            monitor="val_macro_acc",
            mode="max",
            save_weights_only=True,
            training_metadata=training_metadata
        )
        # 실제 trainer 생성
        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            accelerator="gpu",
            devices=args.n_gpu,
            callbacks=[checkpoint_callback],
            precision="16-mixed",
            enable_progress_bar=True,
            enable_model_summary=True,
            strategy=ddp_strategy,
            sync_batchnorm=sync_batchnorm,
            gradient_clip_val=1.0,
            accumulate_grad_batches=1,
            log_every_n_steps=10,
            enable_checkpointing=True
        )

    else:
        # 테스트 모드: checkpoint 저장 비활성화


        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            accelerator="gpu",
            devices=args.n_gpu,
            callbacks=[],
            precision="16-mixed",
            enable_progress_bar=True,
            enable_model_summary=True,
            strategy=ddp_strategy,
            sync_batchnorm=sync_batchnorm,
            gradient_clip_val=1.0,
            accumulate_grad_batches=1,
            log_every_n_steps=10,
            enable_checkpointing=False
        )
    try:
        if args.is_train:
            # 학습 실행
            trainer.fit(model)
        else:
            # 테스트 모드
            if args.test_all_checkpoints:
                # 모든 체크포인트 성능 비교 테스트
                if is_rank_zero():
                    print("🔍 모든 체크포인트 성능 비교 테스트 모드")

                # 체크포인트 디렉토리 결정 (테스트 모드에서는 반드시 지정 필요)
                if args.checkpoint_dir:
                    test_checkpoint_dir = args.checkpoint_dir
                    if is_rank_zero():
                        print(f"사용자 지정 체크포인트 디렉토리: {test_checkpoint_dir}")
                else:
                    if is_rank_zero():
                        print("❌ 테스트 모드에서는 --checkpoint_dir 옵션이 필수입니다.")
                        exit(1)

                checkpoint_files = find_checkpoints_in_directory(test_checkpoint_dir)
                if checkpoint_files:
                    test_all_checkpoints(trainer, model, checkpoint_files)
                elif is_rank_zero():
                    print("❌ 테스트할 체크포인트가 없습니다.")
                    print(f"디렉토리 확인: {test_checkpoint_dir}")
            elif args.ckpt_path:
                # 특정 체크포인트로 테스트
                trainer.test(model, ckpt_path=args.ckpt_path)
            else:
                if is_rank_zero():
                    print("Warning: No checkpoint path provided for testing. Using untrained model.")
                trainer.test(model)
    finally:
        pass
