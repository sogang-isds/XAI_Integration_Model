import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import os
import sys

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from argparse import ArgumentParser
from dataset import DDKFusionDataset
from common import AUDIO_DATA_HOME
from training_utils import (
    is_rank_zero, create_checkpoint_directory, find_checkpoints_in_directory,
    test_all_checkpoints, DetailedModelCheckpoint
)
from model_components import BaseWhisperModel, AttentionPooling


class SpeakerFusionDDKModel(BaseWhisperModel):
    """
    화자 단위 DDK Late Fusion 모델
    화자의 4개 DDK 태스크(002-005)를 Attention Pooling으로 통합하여 분류
    """

    def __init__(self, args=None):
        super().__init__(args)

        # Attention Pooling 레이어 추가
        # post_whisper_layer의 output_dim=256을 입력으로 받음
        self.attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )

        # 테스트용 화자 ID 저장
        self.test_speaker_ids = []

        # 사전학습된 Single File 모델 가중치 로드
        if hasattr(args, 'pretrained_single_file_ckpt') and args.pretrained_single_file_ckpt:
            freeze_encoder = getattr(args, 'freeze_encoder', True)
            self.load_pretrained_weights(args.pretrained_single_file_ckpt, freeze_encoder=freeze_encoder)

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성
        split_base = os.path.join(AUDIO_DATA_HOME, "split")
        metadata_path = os.path.join(split_base, "speaker_metadata_v1.9.2.json")
        complete_files_dir = os.path.join(split_base, "complete_files")

        # DDK 4개 태스크
        self.task_codes = ['002', '003', '004', '005']

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋 - DDKFusionDataset 사용 (화자 단위)
            train_json = os.path.join(complete_files_dir, "train_complete_files_v1.9.2.json")
            valid_json = os.path.join(complete_files_dir, "valid_complete_files_v1.9.2.json")

            self.train_dataset = DDKFusionDataset(train_json, metadata_path, AUDIO_DATA_HOME, self.task_codes)
            self.valid_dataset = DDKFusionDataset(valid_json, metadata_path, AUDIO_DATA_HOME, self.task_codes)

            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
            self.setup_class_weights(train_labels)

        if stage == "test" or stage is None:
            # 테스트용 데이터셋 - DDKFusionDataset 사용 (화자 단위)
            test_json = os.path.join(complete_files_dir, "test_complete_files_v1.9.2.json")
            self.test_dataset = DDKFusionDataset(test_json, metadata_path, AUDIO_DATA_HOME, self.task_codes)

            # 테스트 데이터셋 통계 출력
            print(f"[Test Dataset] 로딩된 총 화자 수: {len(self.test_dataset.samples)}")

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')


    def forward(self, task_audios_list, lengths):
        """
        Args:
            task_audios_list: 패딩된 태스크 오디오 리스트 (B, 4, T)
                             B: batch size, 4: DDK 태스크 수, T: 오디오 길이
            lengths: 각 화자의 실제 태스크 수 (B,) - DDK는 항상 4개
        Returns:
            logits: 분류 결과 (B, n_classes)
        """
        batch_size, num_tasks, audio_length = task_audios_list.size()

        # 모든 태스크를 한번에 처리
        # (B, 4, T) -> (B*4, T)
        all_tasks = task_audios_list.reshape(batch_size * num_tasks, audio_length)

        # Feature extraction
        audio_list = []
        for i in range(batch_size * num_tasks):
            audio_sample = all_tasks[i].squeeze().cpu().numpy()
            audio_list.append(audio_sample)

        inputs = self.feature_extractor(
            audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        input_features = inputs.input_features.to(self.device)

        # Whisper encoder
        whisper_output = self.whisper_model.encoder(input_features).last_hidden_state

        # Post-processing: (B*4, T, D) -> (B*4, 256)
        task_embeddings = self.post_whisper_layer(whisper_output)

        # Reshape to (B, 4, 256)
        task_embeddings = task_embeddings.reshape(batch_size, num_tasks, -1)

        # Attention Pooling: (B, 4, 256) -> (B, 256)
        pooled_features, attention_weights = self.attention_pooling(task_embeddings, lengths)

        # Classification
        logits = self.classifier(pooled_features)

        return logits

    def _shared_step(self, batch):
        task_audios, y, speaker_ids = batch

        # task_audios는 이미 (B, 4, T) 형태
        task_audios = task_audios.to(self.device)
        y = y.to(self.device)

        # DDK는 항상 4개 태스크
        lengths = torch.tensor([4] * len(task_audios), device=self.device)

        logits = self(task_audios, lengths)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)

        return loss, y, preds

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
        collate 함수
        DDKFusionDataset은 이미 (4, T) 형태로 반환
        """
        task_audios_list = []
        labels = []
        speaker_ids = []

        for task_audios, label, speaker_id in batch:
            # task_audios는 이미 (4, T) 텐서
            task_audios_list.append(task_audios)
            labels.append(label)
            speaker_ids.append(speaker_id)

        # (B, 4, T) 형태로 스택
        task_audios_batch = torch.stack(task_audios_list, dim=0)
        labels = torch.stack(labels)

        return task_audios_batch, labels, speaker_ids


if __name__ == "__main__":

    """
    사용 예시:

    # 1. 사전학습 모델 없이 처음부터 학습 (비추천)
    python training/speaker_fusion/whisper_ddk_speaker_fusion.py --is_train --model_architecture ddk_speaker_fusion

    # 2. 사전학습된 Single File 모델에서 Encoder 로딩 + Encoder 동결 (권장)
    python training/speaker_fusion/whisper_ddk_speaker_fusion.py \
        --is_train \
        --model_architecture ddk_speaker_fusion \
        --pretrained_single_file_ckpt checkpoints/single_file/task_ddk_all/whisper_small/exp_xxx/whisper_ddk_all-epoch=23-val_macro_acc=0.7677.ckpt \
        --freeze_encoder

    # 3. 사전학습된 모델 로딩 + Encoder도 함께 Fine-tuning
    python training/speaker_fusion/whisper_ddk_speaker_fusion.py \
        --is_train \
        --model_architecture ddk_speaker_fusion_finetune \
        --pretrained_single_file_ckpt checkpoints/single_file/task_ddk_all/whisper_small/exp_xxx/whisper_ddk_all-epoch=23-val_macro_acc=0.7677.ckpt

    # 4. 특정 체크포인트로 테스트
    python training/speaker_fusion/whisper_ddk_speaker_fusion.py --ckpt_path checkpoints/speaker_fusion/ddk/ddk_speaker_fusion/exp_xxx/model.ckpt

    # 5. 모든 체크포인트 성능 비교 테스트
    python training/speaker_fusion/whisper_ddk_speaker_fusion.py --test_all_checkpoints --checkpoint_dir checkpoints/speaker_fusion/ddk/ddk_speaker_fusion/exp_xxx/

    결과 저장 구조:
    checkpoints/
    └── speaker_fusion/
        └── ddk/
            └── ddk_speaker_fusion/
                ├── exp_20250930_120000/
                └── exp_20250930_130000/

    test_results/
    └── speaker_fusion/
        └── ddk/
            └── ddk_speaker_fusion/
                ├── exp_20250930_120000/
                └── exp_20250930_130000/
    """
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--n_classes', type=int, default=3)

    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file for testing')

    # 사전학습 모델 로딩 파라미터
    parser.add_argument('--pretrained_single_file_ckpt', type=str, default=None, help='Path to pretrained single-file model checkpoint')
    parser.add_argument('--freeze_encoder', action='store_true', default=True, help='Freeze Whisper Encoder and post-processing layer (only train fusion layers)')

    # 실험 조직화를 위한 파라미터들
    parser.add_argument('--is_multi_task', action='store_true', default=False, help='Whether this is a multi-task experiment')
    parser.add_argument('--model_architecture', type=str, default='ddk_speaker_fusion', help='Model architecture name for folder organization')
    parser.add_argument('--experiment_id', type=str, default=None, help='Unique experiment ID. If not provided, timestamp-based ID will be generated')
    parser.add_argument('--test_all_checkpoints', action='store_true', default=False, help='Test all checkpoints in the checkpoint directory for performance comparison')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory containing checkpoints to test (required when using --test_all_checkpoints)')

    args = parser.parse_args()

    model = SpeakerFusionDDKModel(args=args)

    # PyTorch 성능 최적화 설정
    torch.set_float32_matmul_precision('medium')

    # DDP 전략 설정
    if args.n_gpu > 1:
        # freeze_encoder 사용 시 일부 파라미터가 사용되지 않을 수 있으므로 find_unused_parameters=True
        freeze_encoder = getattr(args, 'freeze_encoder', False)
        ddp_strategy = DDPStrategy(
            find_unused_parameters=freeze_encoder,  # freeze 시 True
            static_graph=not freeze_encoder  # freeze 시 False
        )
        sync_batchnorm = True
    else:
        ddp_strategy = "auto"
        sync_batchnorm = False

    # 학습 모드일 때만 체크포인트 디렉토리 생성
    if args.is_train:
        # 계층적 체크포인트 디렉토리 생성
        checkpoint_dir, experiment_id = create_checkpoint_directory(
            task_code="ddk",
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
                "task_code": "ddk",
                "is_multi_task": args.is_multi_task,
                "model_architecture": args.model_architecture,
                "experiment_id": experiment_id,
                "checkpoint_directory": checkpoint_dir
            },
            "model_details": {
                "model_type": "Speaker-level DDK Late Fusion with Attention",
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": True,
                "decoder_trainable": False,
                "fusion_method": "Attention Pooling",
                "num_tasks": 4
            },
            "data_preprocessing": {
                "sampling_rate": 16000,
                "max_audio_length_seconds": 30,
                "padding": "max_length",
                "truncation": True,
                "aggregation_level": "speaker"
            },
            "task_info": {
                "task_codes": ['002', '003', '004', '005'],
                "task_type": "DDK"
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
            training_metadata=training_metadata
        )

        # 실제 trainer 생성 (학습 모드)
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

                # 체크포인트 디렉토리 결정
                if args.checkpoint_dir:
                    test_checkpoint_dir = args.checkpoint_dir
                    if is_rank_zero():
                        print(f"사용자 지정 체크포인트 디렉토리: {test_checkpoint_dir}")
                else:
                    test_checkpoint_dir = checkpoint_dir
                    if is_rank_zero():
                        print(f"자동 생성된 체크포인트 디렉토리: {test_checkpoint_dir}")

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