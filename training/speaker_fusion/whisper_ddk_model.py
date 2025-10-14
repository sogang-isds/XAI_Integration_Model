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
from model_components import BaseWhisperModel


class DDKWhisperModel(BaseWhisperModel):
    def __init__(self, args=None):
        super().__init__(args)

    def forward(self, audio_input):
        """
        DDK 태스크용 forward 메서드
        Args:
            audio_input: [B, 4, T] 형태의 4개 DDK 태스크 오디오
        """
        batch_size = audio_input.size(0)
        features = []

        # 4개 DDK 태스크별로 처리
        post_layers = [
            self.post_whisper_layer_002,
            self.post_whisper_layer_003,
            self.post_whisper_layer_004,
            self.post_whisper_layer_005
        ]

        for task_idx in range(4):
            # 각 태스크별 오디오 추출: [B, T]
            task_audio = audio_input[:, task_idx, :]

            # Feature extraction용 오디오 리스트 준비
            audio_list = []
            for i in range(batch_size):
                audio_sample = task_audio[i].squeeze().cpu().numpy()
                audio_list.append(audio_sample)

            # Whisper feature extraction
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
            task_features = post_layers[task_idx](whisper_output)
            features.append(task_features)

        # 4개 태스크 특징 결합: [B, 256*4]
        combined_features = torch.cat(features, dim=1)

        # 융합 레이어를 통한 특징 융합: [B, 256]
        fused_features = self.fusion_layer(combined_features)

        # 분류: [B, n_classes]
        out = self.classifier(fused_features)
        return out

    def _shared_step(self, batch):
        """DDK용 _shared_step - padding 불필요"""
        audio, y = batch
        logits = self(audio)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)
        return loss, y, preds

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성
        complete_files_base = os.path.join(AUDIO_DATA_HOME, "split/complete_files")
        metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋
            train_json = os.path.join(complete_files_base, "train_complete_files_v1.9.2.json")
            valid_json = os.path.join(complete_files_base, "valid_complete_files_v1.9.2.json")

            self.train_dataset = DDKFusionDataset(train_json, metadata_path, AUDIO_DATA_HOME, task_codes=['002', '003', '004', '005'])
            self.valid_dataset = DDKFusionDataset(valid_json, metadata_path, AUDIO_DATA_HOME, task_codes=['002', '003', '004', '005'])

            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
            self.setup_class_weights(train_labels)

        if stage == "test" or stage is None:
            # 테스트용 데이터셋
            test_json = os.path.join(complete_files_base, "test_complete_files_v1.9.2.json")
            self.test_dataset = DDKFusionDataset(test_json, metadata_path, AUDIO_DATA_HOME, task_codes=['002', '003', '004', '005'])

            # 테스트 데이터셋 통계 출력
            print(f"[Test Dataset] 로딩된 총 샘플 수: {len(self.test_dataset.samples)}")

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

    def get_wav_file_from_batch(self, batch_idx):
        """배치 인덱스에서 WAV 파일명을 가져오는 메서드"""
        sample = self.test_dataset.samples[batch_idx]
        # DDK 태스크는 4개 파일이므로 speaker_id 반환
        return f"{sample['speaker_id']}_DDK"

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=4, shuffle=True, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.valid_dataset, batch_size=self.batch_size, num_workers=4, shuffle=False, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=1, num_workers=4, shuffle=False, pin_memory=True)


if __name__ == "__main__":

    """
    사용 예시:

    # 단일 태스크 (DDK) 학습 - 자동 실험 ID 생성
    python single_task/whisper_ddk_model.py --is_train --task_code ddk --model_architecture whisper_ddk

    # 커스텀 실험 ID로 학습
    python single_task/whisper_ddk_model.py --is_train --task_code ddk --model_architecture whisper_ddk --experiment_id lr_001_bs_16

    # 저장된 모든 체크포인트 성능 비교 테스트
    python single_task/whisper_ddk_model.py --task_code ddk --test_all_checkpoints --checkpoint_dir checkpoints/single_task/ddk/whisper_ddk/exp_lr_high/

    # 특정 체크포인트로 단일 테스트
    python single_task/whisper_ddk_model.py --task_code ddk --ckpt_path checkpoints/single_task/ddk/whisper_ddk/exp_lr_high/whisper_ddk_49_0.8017.ckpt

    결과 저장 구조:
    checkpoints/
    └── single_task/
        └── ddk/
            └── whisper_ddk/
                ├── exp_20241201_143022/    # 자동 생성된 실험 ID
                └── lr_001_bs_16/           # 커스텀 실험 ID

    test_results/
    └── single_task/
        └── ddk/
            └── whisper_ddk/
                ├── exp_20241201_143022/
                └── lr_001_bs_16/
    """
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--n_classes', type=int, default=3)

    # DDK 태스크용 파라미터
    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file for testing')

    # 실험 조직화를 위한 새로운 파라미터들
    parser.add_argument('--task_code', type=str, default='ddk', help='Task code (ddk for DDK fusion)')
    parser.add_argument('--is_multi_task', action='store_true', default=False, help='Whether this is a multi-task experiment')
    parser.add_argument('--model_architecture', type=str, default='whisper_ddk', help='Model architecture name for folder organization')
    parser.add_argument('--experiment_id', type=str, default=None, help='Unique experiment ID. If not provided, timestamp-based ID will be generated')
    parser.add_argument('--test_all_checkpoints', action='store_true', default=False, help='Test all checkpoints in the checkpoint directory for performance comparison')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory containing checkpoints to test (required when using --test_all_checkpoints)')

    args = parser.parse_args()

    model = DDKWhisperModel(args=args)

    # PyTorch 성능 최적화 설정 (Tensor Cores 활용)
    import torch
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

    # 학습 모드일 때만 체크포인트 디렉토리 생성


    if args.is_train:
        # 계층적 체크포인트 디렉토리 생성
        checkpoint_dir, experiment_id = create_checkpoint_directory(
            task_code=args.task_code,
            is_multi_task=args.is_multi_task,
            model_architecture=args.model_architecture,
            experiment_id=args.experiment_id  # 사용자 지정 ID 또는 None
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
            "whisper_model_details": {
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": True,
                "decoder_trainable": False
            },
            "data_preprocessing": {
                "sampling_rate": 16000,
                "max_audio_length_seconds": 30,
                "padding": "max_length",
                "truncation": True
            },
            "task_info": {
                "task_codes": ['002', '003', '004', '005'],
                "task_names": ['DDK_peo', 'DDK_teo', 'DDK_keo', 'DDK_peoteokeo'],
                "fusion_method": "4-file-based"
            }
        }

        # 파일명에 모델 아키텍처 정보 포함
        filename_template = f"{args.model_architecture}-{{epoch:02d}}-{{val_macro_acc:.4f}}"

        checkpoint_callback = DetailedModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=filename_template,
            save_top_k=5,
            monitor="val_macro_acc",  # 슬래시 없는 키로 모니터링
            mode="max",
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
            # DDP 관련 설정
            strategy=ddp_strategy,
            sync_batchnorm=sync_batchnorm,
            # 멀티 GPU 환경에서 안정성을 위한 설정
            gradient_clip_val=1.0,
            accumulate_grad_batches=1,
            # 로깅 설정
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