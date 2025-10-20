import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import os
import sys

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from argparse import ArgumentParser
from dataset import SpeakerLevelWordReadingDataset
from common import AUDIO_DATA_HOME
from training_utils import (
    is_rank_zero, create_checkpoint_directory, find_checkpoints_in_directory,
    test_all_checkpoints, DetailedModelCheckpoint
)
from model_components import BaseWhisperModel, AttentionPooling
from torch.nn.utils.rnn import pad_sequence


class WordReadingSpeakerFusionModel(BaseWhisperModel):
    """
    단어읽기 화자 단위 Late Fusion 모델
    화자의 여러 윈도우를 Attention Pooling으로 통합하여 분류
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
        windows_base = os.path.join(AUDIO_DATA_HOME, "split/009_segments")
        metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋
            train_json = os.path.join(windows_base, "train_009_windows_complete.json")
            valid_json = os.path.join(windows_base, "valid_009_windows_complete.json")

            self.train_dataset = SpeakerLevelWordReadingDataset(
                train_json, metadata_path, windows_base,
                max_windows=self.hparams.max_windows
            )
            self.valid_dataset = SpeakerLevelWordReadingDataset(
                valid_json, metadata_path, windows_base,
                max_windows=self.hparams.max_windows
            )

            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
            self.setup_class_weights(train_labels)

        if stage == "test" or stage is None:
            # 테스트용 데이터셋
            test_json = os.path.join(windows_base, "test_009_windows_complete.json")
            self.test_dataset = SpeakerLevelWordReadingDataset(
                test_json, metadata_path, windows_base,
                max_windows=self.hparams.max_windows
            )

            # 테스트 데이터셋 통계 출력
            print(f"[Test Dataset] 로딩된 총 화자 수: {len(self.test_dataset.samples)}")

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

    def forward(self, window_audios_list, lengths):
        """
        Args:
            window_audios_list: 패딩된 윈도우 오디오 리스트 (B, N, T)
                                B: batch size, N: 최대 윈도우 수, T: 오디오 길이
            lengths: 각 화자의 실제 윈도우 수 (B,)
        Returns:
            logits: 분류 결과 (B, n_classes)
        """
        batch_size, max_windows, audio_length = window_audios_list.size()

        # 모든 윈도우를 한번에 처리
        # (B, N, T) -> (B*N, T)
        all_windows = window_audios_list.reshape(batch_size * max_windows, audio_length)

        # Feature extraction
        audio_list = []
        for i in range(batch_size * max_windows):
            audio_sample = all_windows[i].squeeze().cpu().numpy()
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

        # Post-processing: (B*N, T, D) -> (B*N, 256)
        window_embeddings = self.post_whisper_layer(whisper_output)

        # Reshape to (B, N, 256)
        window_embeddings = window_embeddings.reshape(batch_size, max_windows, -1)

        # Attention Pooling: (B, N, 256) -> (B, 256)
        pooled_features, attention_weights = self.attention_pooling(window_embeddings, lengths)

        # Classification
        logits = self.classifier(pooled_features)

        return logits

    def _shared_step(self, batch):
        window_audios_list, y, speaker_ids = batch

        # 각 화자의 실제 윈도우 수 계산
        lengths = torch.tensor([len(wins) for wins in window_audios_list], device=self.device)

        # 패딩 처리: 배치 내 최대 윈도우 수에 맞춰 패딩
        max_windows = max(lengths)
        padded_windows = []

        for wins in window_audios_list:
            # wins는 리스트 형태 [win1, win2, ...]
            # 패딩: 부족한 윈도우는 0으로 채움
            if len(wins) < max_windows:
                padding_count = max_windows - len(wins)
                # 첫 번째 윈도우와 같은 shape의 zero tensor 생성
                zero_win = torch.zeros_like(wins[0])
                wins = wins + [zero_win] * padding_count

            # 스택: (N, T)
            stacked = torch.stack(wins, dim=0)
            padded_windows.append(stacked)

        # 배치 스택: (B, N, T)
        window_audios_tensor = torch.stack(padded_windows, dim=0).to(self.device)

        logits = self(window_audios_tensor, lengths)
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
        배치 내 화자들의 윈도우를 처리하는 collate 함수
        각 화자마다 윈도우 수가 다르므로 리스트로 반환
        """
        window_audios_list = []
        labels = []
        speaker_ids = []

        for window_audios, label, speaker_id in batch:
            window_audios_list.append(window_audios)
            labels.append(label)
            speaker_ids.append(speaker_id)

        labels = torch.stack(labels)

        return window_audios_list, labels, speaker_ids


if __name__ == "__main__":

    """
    사용 예시:

    # 1. 사전학습 모델 없이 처음부터 학습 (비추천)
    python training/speaker_fusion/whisper_word_reading_speaker_fusion.py --is_train --task_code 009 --model_architecture word_speaker_fusion --max_windows 10

    # 2. 사전학습된 Single File 모델에서 Encoder 로딩 + Encoder 동결 (권장)
    python training/speaker_fusion/whisper_word_reading_speaker_fusion.py \
        --is_train \
        --task_code 009 \
        --model_architecture word_speaker_fusion_freeze \
        --max_windows 10 \
        --pretrained_single_file_ckpt checkpoints/single_file/word_reading/whisper_small/exp_xxx/whisper_small-epoch=XX-val_macro_acc=0.XXXX.ckpt \
        --freeze_encoder

    # 3. 사전학습된 모델 로딩 + Encoder도 함께 Fine-tuning
    python training/speaker_fusion/whisper_word_reading_speaker_fusion.py \
        --is_train \
        --task_code 009 \
        --model_architecture word_speaker_fusion_finetune \
        --max_windows 10 \
        --pretrained_single_file_ckpt checkpoints/single_file/word_reading/whisper_small/exp_xxx/whisper_small-epoch=XX-val_macro_acc=0.XXXX.ckpt

    # 4. 특정 체크포인트로 테스트
    python training/speaker_fusion/whisper_word_reading_speaker_fusion.py --task_code 009 --ckpt_path checkpoints/speaker_fusion/word_reading/word_speaker_fusion/exp_xxx/model.ckpt --max_windows 10

    # 5. 모든 체크포인트 성능 비교 테스트
    python training/speaker_fusion/whisper_word_reading_speaker_fusion.py --task_code 009 --test_all_checkpoints --checkpoint_dir checkpoints/speaker_fusion/word_reading/word_speaker_fusion/exp_xxx/ --max_windows 10

    결과 저장 구조:
    checkpoints/
    └── speaker_fusion/
        └── word_reading/
            └── word_speaker_fusion/
                ├── exp_20251021_120000/
                └── exp_20251021_130000/

    test_results/
    └── speaker_fusion/
        └── word_reading/
            └── word_speaker_fusion/
                ├── exp_20251021_120000/
                └── exp_20251021_130000/
    """
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--n_classes', type=int, default=3)

    # 화자 단위 퓨전 파라미터
    parser.add_argument('--max_windows', type=int, default=None, help='Maximum number of windows per speaker (None = use all, recommended: 10)')
    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file for testing')

    # 사전학습 모델 로딩 파라미터
    parser.add_argument('--pretrained_single_file_ckpt', type=str, default=None, help='Path to pretrained single-file model checkpoint')
    parser.add_argument('--freeze_encoder', action='store_true', default=True, help='Freeze Whisper Encoder and post-processing layer (only train fusion layers)')

    # 실험 조직화를 위한 파라미터들
    parser.add_argument('--task_code', type=str, default='009', help='Task code (009 for word reading)')
    parser.add_argument('--is_multi_task', action='store_true', default=False, help='Whether this is a multi-task experiment')
    parser.add_argument('--model_architecture', type=str, default='word_speaker_fusion', help='Model architecture name for folder organization')
    parser.add_argument('--experiment_id', type=str, default=None, help='Unique experiment ID. If not provided, timestamp-based ID will be generated')
    parser.add_argument('--test_all_checkpoints', action='store_true', default=False, help='Test all checkpoints in the checkpoint directory for performance comparison')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory containing checkpoints to test (required when using --test_all_checkpoints)')

    args = parser.parse_args()

    model = WordReadingSpeakerFusionModel(args=args)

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
            task_code=args.task_code,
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
                "task_code": args.task_code,
                "is_multi_task": args.is_multi_task,
                "model_architecture": args.model_architecture,
                "experiment_id": experiment_id,
                "checkpoint_directory": checkpoint_dir
            },
            "model_details": {
                "model_type": "Speaker-level Late Fusion with Attention (Word Reading)",
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": True,
                "decoder_trainable": False,
                "fusion_method": "Attention Pooling",
                "max_windows": args.max_windows
            },
            "data_preprocessing": {
                "sampling_rate": 16000,
                "max_audio_length_seconds": 30,
                "padding": "max_length",
                "truncation": True,
                "aggregation_level": "speaker",
                "window_size": 20.0,
                "window_overlap": 0.5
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
