#!/usr/bin/env python3
"""
기본 학습 예제

이 스크립트는 Multi-Task Shared Encoder 모델을 처음부터 학습하는 방법을 보여줍니다.

사용법:
    python examples/01_basic_training.py
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import TensorBoardLogger
from argparse import Namespace

from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel


def train_from_scratch():
    """처음부터 모델 학습"""

    # 하이퍼파라미터 설정
    args = Namespace(
        # 모델 설정
        n_classes=3,                           # 심각도 클래스 수 (0, 1, 2)
        model_architecture="multitask_shared", # 모델 아키텍처

        # 학습 설정
        lr=1e-4,                               # 학습률
        batch_size=2,                          # 배치 크기
        accumulate_grad_batches=4,             # Gradient accumulation (기본값)
        max_epochs=50,                         # 최대 에폭
        n_gpu=1,                               # GPU 개수

        # 데이터 설정
        max_paragraph_segments=None,           # 문단 최대 세그먼트 (None = 전체)
        max_word_windows=None,                 # 단어 최대 윈도우 (None = 전체)

        # 기타 설정
        is_train=True,                         # 학습 모드
        is_multi_task=True,                    # 멀티태스크 모드
        freeze_encoder=False,                  # Encoder 고정 여부
        test_all_checkpoints=False,
        save_misclassified_samples=False,
        ckpt_path=None,
        checkpoint_dir=None,
    )

    print("="*60)
    print("Multi-Task Shared Encoder 모델 학습 시작")
    print("="*60)
    print(f"학습률: {args.lr}")
    print(f"배치 크기: {args.batch_size}")
    print(f"Gradient Accumulation: {args.accumulate_grad_batches}")
    print(f"Effective Batch Size: {args.batch_size * args.accumulate_grad_batches}")
    print(f"최대 에폭: {args.max_epochs}")
    print(f"GPU 개수: {args.n_gpu}")
    print("="*60)

    # 모델 초기화
    print("\n모델 초기화 중...")
    model = MultiTaskAllTasksSpeakerFusionModel(args)
    print("✓ 모델 초기화 완료")

    # Callbacks 설정
    checkpoint_callback = ModelCheckpoint(
        dirpath='checkpoints/examples/basic_training',
        filename='multitask_shared-{epoch:02d}-{val_macro_acc:.4f}',
        monitor='val_macro_acc',
        mode='max',
        save_top_k=3,
        verbose=True
    )

    early_stop_callback = EarlyStopping(
        monitor='val_macro_acc',
        patience=10,
        mode='max',
        verbose=True
    )

    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    # Logger 설정
    logger = TensorBoardLogger(
        save_dir='logs',
        name='basic_training'
    )

    # DDP 전략 설정 (Multi-GPU일 때만 사용)
    if args.n_gpu > 1:
        ddp_strategy = DDPStrategy(
            find_unused_parameters=True,  # Multi-GPU에서 안정성을 위해 True 사용
        )
        strategy = ddp_strategy
    else:
        strategy = 'auto'

    # Trainer 설정
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator='gpu',
        devices=args.n_gpu,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        precision='16-mixed',
        enable_progress_bar=True,
        enable_model_summary=True,
        strategy=strategy,
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        accumulate_grad_batches=args.accumulate_grad_batches,
        logger=logger,
    )

    # 학습 시작
    print("\n학습 시작...")
    print("TensorBoard 로그: logs/basic_training")
    print("체크포인트 저장 위치: checkpoints/examples/basic_training")
    print("-"*60)

    trainer.fit(model)

    # 학습 완료
    print("\n"+"="*60)
    print("학습 완료!")
    print("="*60)
    print(f"최고 성능: {checkpoint_callback.best_model_score:.4f}")
    print(f"최고 모델: {checkpoint_callback.best_model_path}")

    # 테스트 실행
    print("\n테스트 데이터셋 평가 중...")
    test_results = trainer.test(model, ckpt_path='best')

    print("\n최종 테스트 결과:")
    print(f"  Macro Accuracy: {test_results[0]['test_macro_acc']:.4f}")
    print(f"  Micro Accuracy: {test_results[0]['test_micro_acc']:.4f}")

    return model, trainer


def train_with_custom_settings():
    """커스텀 설정으로 학습 (Gradient Accumulation 예제)"""

    args = Namespace(
        # 모델 설정
        n_classes=3,
        model_architecture="multitask_shared",

        # 학습 설정 (커스텀)
        lr=5e-5,                               # 더 낮은 학습률
        batch_size=1,                          # 배치 크기
        accumulate_grad_batches=8,             # Gradient accumulation (optional)
        max_epochs=100,                        # 더 많은 에폭
        n_gpu=1,                               # GPU 개수

        # 데이터 설정 (제한)
        max_paragraph_segments=10,             # 최대 10개 세그먼트만 사용
        max_word_windows=20,                   # 최대 20개 윈도우만 사용

        # Encoder 고정
        freeze_encoder=True,                   # Whisper Encoder 고정

        # 기타
        is_train=True,
        is_multi_task=True,
        test_all_checkpoints=False,
        save_misclassified_samples=False,
        ckpt_path=None,
        checkpoint_dir=None,
    )

    print("="*60)
    print("커스텀 설정으로 학습")
    print("="*60)
    print(f"학습률: {args.lr}")
    print(f"배치 크기: {args.batch_size} (Gradient Accumulation: {args.accumulate_grad_batches})")
    print(f"Effective Batch Size: {args.batch_size * args.accumulate_grad_batches} ({args.batch_size} x {args.accumulate_grad_batches})")
    print(f"Encoder 고정: {args.freeze_encoder}")
    print(f"문단 세그먼트 제한: {args.max_paragraph_segments}")
    print(f"단어 윈도우 제한: {args.max_word_windows}")
    print("="*60)

    model = MultiTaskAllTasksSpeakerFusionModel(args)

    # DDP 전략 설정 (Multi-GPU일 때만 사용)
    if args.n_gpu > 1:
        ddp_strategy = DDPStrategy(
            find_unused_parameters=True,  # Multi-GPU에서 안정성을 위해 True 사용
        )
        strategy = ddp_strategy
    else:
        strategy = 'auto'

    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator='gpu',
        devices=args.n_gpu,
        precision='16-mixed',
        callbacks=[
            ModelCheckpoint(
                dirpath='checkpoints/examples/custom_training',
                filename='multitask_shared-{epoch:02d}-{val_macro_acc:.4f}',
                monitor='val_macro_acc',
                mode='max',
                save_top_k=5
            ),
            EarlyStopping(
                monitor='val_macro_acc',
                patience=15,
                mode='max'
            )
        ],
        logger=TensorBoardLogger(save_dir='logs', name='custom_training'),
        accumulate_grad_batches=args.accumulate_grad_batches,  # Gradient accumulation (커스텀)
        strategy=strategy,
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    trainer.fit(model)
    trainer.test(model, ckpt_path='best')

    return model, trainer


def resume_training(checkpoint_path):
    """중단된 학습 재개"""

    print(f"체크포인트에서 학습 재개: {checkpoint_path}")

    # 모델 로드
    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        checkpoint_path,
        strict=False
    )

    # Single GPU이므로 strategy='auto' 사용
    # Trainer 설정 (메인 리포지토리와 동일한 설정 사용)
    trainer = pl.Trainer(
        max_epochs=50,
        accelerator='gpu',
        devices=1,
        precision='16-mixed',
        callbacks=[
            ModelCheckpoint(
                dirpath='checkpoints/examples/resumed_training',
                filename='multitask_shared-{epoch:02d}-{val_macro_acc:.4f}',
                monitor='val_macro_acc',
                mode='max',
                save_top_k=3
            )
        ],
        logger=TensorBoardLogger(save_dir='logs', name='resumed_training'),
        strategy='auto',
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        enable_progress_bar=True,
        enable_model_summary=True,
    )

    # 학습 재개
    trainer.fit(model, ckpt_path=checkpoint_path)

    return model, trainer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="학습 예제")
    parser.add_argument('--mode', type=str, default='basic',
                       choices=['basic', 'custom', 'resume'],
                       help='학습 모드')
    parser.add_argument('--resume_ckpt', type=str, default=None,
                       help='재개할 체크포인트 경로')

    args = parser.parse_args()

    # PyTorch 시드 설정 (재현성)
    pl.seed_everything(42)

    if args.mode == 'basic':
        # 기본 학습
        model, trainer = train_from_scratch()

    elif args.mode == 'custom':
        # 커스텀 설정 학습
        model, trainer = train_with_custom_settings()

    elif args.mode == 'resume':
        # 학습 재개
        if args.resume_ckpt is None:
            print("오류: --resume_ckpt 인자가 필요합니다")
            sys.exit(1)
        model, trainer = resume_training(args.resume_ckpt)

    print("\n프로그램 종료")
