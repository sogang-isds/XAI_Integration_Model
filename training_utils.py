"""
공통 학습 유틸리티 함수들
다양한 태스크에서 재사용 가능한 학습 관련 함수들을 모아놓은 모듈
"""

# Standard library
import json
import os
from datetime import datetime

# External libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.distributed as dist
from pytorch_lightning.callbacks import ModelCheckpoint
from sklearn.metrics import confusion_matrix, f1_score

# Internal modules
from common import AUDIO_DATA_HOME


def is_rank_zero():
    """DDP 환경에서 rank 0인지 확인"""
    return int(os.environ.get('LOCAL_RANK', 0)) == 0


def get_rank():
    """현재 프로세스의 rank 반환"""
    return int(os.environ.get('LOCAL_RANK', 0))


def barrier():
    """DDP 환경에서 모든 프로세스 동기화"""
    if dist.is_initialized():
        dist.barrier()


def create_checkpoint_directory(task_code, is_multi_task=False, model_architecture="whisper", experiment_id=None, script_path=None):
    """
    체크포인트 저장을 위한 계층적 디렉토리 구조 생성

    Args:
        task_code (str): 태스크 코드 (예: "006")
        is_multi_task (bool): 멀티 태스크 여부
        model_architecture (str): 모델 아키텍처명
        experiment_id (str, optional): 실험 고유 ID. None이면 타임스탬프 기반으로 생성
        script_path (str, optional): 실행 중인 스크립트의 경로. 제공되면 경로 구조를 반영

    Returns:
        tuple: (생성된 디렉토리 경로, experiment_id)
    """
    # 태스크 타입 매핑
    task_mapping = {
        "001": "mpt_ah",      # MPT 아
        "002": "ddk_puh",     # DDK 퍼
        "003": "ddk_tuh",     # DDK 터
        "004": "ddk_kuh",     # DDK 커
        "005": "ddk_puhtuhkuh", # DDK 퍼터커
        "006": "paragraph",   # 문단읽기
        "007": "mpt_ee",      # MPT 이
        "008": "mpt_oo",      # MPT 우
        "009": "word_reading" # 단어읽기
    }

    # 실험 ID가 없으면 타임스탬프 기반으로 생성
    if experiment_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        experiment_id = f"exp_{timestamp}"

    # 스크립트 경로에서 상대 경로 추출
    relative_path = ""
    if script_path:
        # 프로젝트 루트에서의 상대 경로 계산
        script_abs_path = os.path.abspath(script_path)
        project_root = os.path.abspath(os.getcwd())

        # 스크립트가 프로젝트 내에 있는지 확인
        if script_abs_path.startswith(project_root):
            # 프로젝트 루트 기준 상대 경로
            rel_path = os.path.relpath(os.path.dirname(script_abs_path), project_root)
            # 현재 디렉토리(.)가 아닌 경우만 포함
            if rel_path != ".":
                # training/ 디렉토리 제외
                path_parts = rel_path.split(os.sep)
                if path_parts[0] == "training" and len(path_parts) > 1:
                    relative_path = os.path.join(*path_parts[1:])
                else:
                    relative_path = rel_path

    # 기본 구조: checkpoints/[script_relative_path]/task_type/model_architecture/experiment_id/
    # 단, multi_task_fusion의 경우 task_type 계층 제외: checkpoints/multi_task_fusion/model_architecture/experiment_id/
    base_dir = "checkpoints"
    task_type = task_mapping.get(task_code, f"task_{task_code}")

    if relative_path:
        # multi_task_fusion 스크립트의 경우 task_type 계층 제외 (relative_path에 이미 multi_task_fusion 포함됨)
        if task_code == "multitask":
            checkpoint_dir = os.path.join(base_dir, relative_path, model_architecture, experiment_id)
        else:
            checkpoint_dir = os.path.join(base_dir, relative_path, task_type, model_architecture, experiment_id)
    else:
        # script_path가 없으면 기존 방식 유지
        task_mode = "multi_task" if is_multi_task else "single_task"
        checkpoint_dir = os.path.join(base_dir, task_mode, task_type, model_architecture, experiment_id)

    # DDP 환경에서 rank 0에서만 디렉토리 생성 및 메시지 출력
    if is_rank_zero():
        os.makedirs(checkpoint_dir, exist_ok=True)
        print(f"체크포인트 디렉토리 생성됨: {checkpoint_dir}")

    # 다른 프로세스들이 디렉토리 생성을 기다림
    barrier()

    return checkpoint_dir, experiment_id


def find_checkpoints_in_directory(checkpoint_dir):
    """
    체크포인트 디렉토리에서 모든 .ckpt 파일을 찾아 성능 순으로 정렬하여 반환

    Args:
        checkpoint_dir (str): 체크포인트가 저장된 디렉토리 경로

    Returns:
        list: 성능 순으로 정렬된 체크포인트 파일 경로 리스트
    """
    if not os.path.exists(checkpoint_dir):
        if is_rank_zero():
            print(f"체크포인트 디렉토리가 존재하지 않습니다: {checkpoint_dir}")
        return []

    # .ckpt 파일들 찾기
    checkpoint_files = []
    for file in os.listdir(checkpoint_dir):
        if file.endswith('.ckpt'):
            checkpoint_files.append(os.path.join(checkpoint_dir, file))

    if not checkpoint_files:
        if is_rank_zero():
            print(f"체크포인트 파일이 없습니다: {checkpoint_dir}")
        return []

    # 파일명에서 성능 지표 추출하여 정렬 (높은 성능부터)
    def extract_performance(filepath):
        filename = os.path.basename(filepath)
        # 정규식으로 성능 지표 추출
        # 새로운 형식: model-epoch=00-val_macro_acc=0.7872.ckpt
        # 이전 형식: model_task_epoch_accuracy.ckpt
        import re

        # 새로운 형식 먼저 시도
        match = re.search(r'val_macro_acc=([0-9.]+)\.ckpt$', filename)
        if match:
            return float(match.group(1))

        # 이전 형식 시도
        match = re.search(r'_(\d+)_([0-9.]+)\.ckpt$', filename)
        if match:
            return float(match.group(2))

        return 0.0

    # 성능 기준으로 내림차순 정렬
    checkpoint_files.sort(key=extract_performance, reverse=True)

    if is_rank_zero():
        print(f"발견된 체크포인트 파일 수: {len(checkpoint_files)}")
        for i, ckpt in enumerate(checkpoint_files):
            perf = extract_performance(ckpt)
            print(f"  {i+1}. {os.path.basename(ckpt)} (val_acc: {perf:.4f})")

    return checkpoint_files


def test_all_checkpoints(trainer, model, checkpoint_files):
    """
    모든 체크포인트에 대해 테스트를 실행하고 결과를 비교
    DDP 환경에서는 rank 0에서만 실행

    Args:
        trainer: PyTorch Lightning Trainer
        model: 모델 인스턴스
        checkpoint_files (list): 테스트할 체크포인트 파일 경로 리스트
    """
    # DDP 환경에서는 rank 0에서만 실행
    if not is_rank_zero():
        return

    if not checkpoint_files:
        print("테스트할 체크포인트가 없습니다.")
        return

    print(f"\n{'='*60}")
    print(f"🔍 {len(checkpoint_files)}개 체크포인트 성능 비교 테스트 시작")
    print(f"{'='*60}")

    results_summary = []

    for i, ckpt_path in enumerate(checkpoint_files):
        ckpt_name = os.path.basename(ckpt_path)
        print(f"\n📊 [{i+1}/{len(checkpoint_files)}] 테스트 중: {ckpt_name}")
        print("-" * 50)

        try:
            # 모델의 trainer 객체에 현재 체크포인트 경로 설정
            model.trainer = trainer
            if hasattr(trainer, 'ckpt_path'):
                trainer.ckpt_path = ckpt_path

            # 각 체크포인트로 테스트 실행
            test_results = trainer.test(model, ckpt_path=ckpt_path, verbose=False)

            # 결과 수집 (trainer.logged_metrics에서 가져옴)
            if test_results and len(test_results) > 0:
                metrics = test_results[0]
                macro_acc = metrics.get('test_macro_acc', 0.0)
                micro_acc = metrics.get('test_micro_acc', 0.0)
                macro_f1 = metrics.get('test_macro_f1', 0.0)
                micro_f1 = metrics.get('test_micro_f1', 0.0)

                # Confusion Matrix 데이터 수집
                confusion_matrix_data = None
                if hasattr(model, 'last_test_confusion_matrix'):
                    confusion_matrix_data = model.last_test_confusion_matrix.copy()

                results_summary.append({
                    'checkpoint': ckpt_name,
                    'test_macro_acc': macro_acc,
                    'test_micro_acc': micro_acc,
                    'test_macro_f1': macro_f1,
                    'test_micro_f1': micro_f1,
                    'confusion_matrix': confusion_matrix_data
                })
            else:
                print("❌ 테스트 결과를 가져올 수 없습니다.")

        except Exception as e:
            print(f"❌ 테스트 실패: {str(e)}")
            continue

    # 최종 결과 요약 출력
    print(f"\n{'='*60}")
    print("📋 전체 체크포인트 성능 요약")
    print(f"{'='*60}")

    if results_summary:
        # DataFrame으로 정리하여 출력
        df = pd.DataFrame(results_summary)

        # Test Macro Accuracy 기준으로 내림차순 정렬
        df_sorted = df.sort_values('test_macro_acc', ascending=False).reset_index(drop=True)

        print("\n🏆 성능 순위 (Test Macro Accuracy 기준):")
        # enumerate를 사용하여 순위 계산 (1부터 시작)
        for rank, (_, row) in enumerate(df_sorted.iterrows(), start=1):
            print(f"  {rank}위. {row['checkpoint']}")
            print(f"      Test Macro Acc: {row['test_macro_acc']:.4f}, Test Micro Acc: {row['test_micro_acc']:.4f}")
            print(f"      Test Macro F1: {row['test_macro_f1']:.4f}, Test Micro F1: {row['test_micro_f1']:.4f}")

            # Confusion Matrix 출력
            if row['confusion_matrix'] is not None:
                cf = row['confusion_matrix']
                print(f"      --- Confusion Matrix ---")
                print(f"      Labels: 0=NORMAL, 1=MILD-MODERATE, 2=SEVERE")
                print(f"      Rows: True Label, Columns: Predicted Label")
                for i, cf_row in enumerate(cf):
                    print(f"      {cf_row}")

                # 클래스별 정확도 계산
                class_accuracies = cf.diagonal() / cf.sum(axis=1)
                class_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
                print(f"      --- 클래스별 정확도 ---")
                for i, (name, acc) in enumerate(zip(class_names, class_accuracies)):
                    if i < len(class_accuracies):
                        print(f"      {name}: {acc:.4f} ({cf.diagonal()[i]:.0f}/{cf.sum(axis=1)[i]:.0f})")
            print()  # 빈 줄 추가

        # 최고 성능 체크포인트 정보 (정렬된 DataFrame의 첫 번째 행)
        best_checkpoint = df_sorted.iloc[0]
        print(f"\n🥇 최고 성능 체크포인트: {best_checkpoint['checkpoint']}")
        print(f"   Test Macro Accuracy: {best_checkpoint['test_macro_acc']:.4f}")
        print(f"   Test Micro Accuracy: {best_checkpoint['test_micro_acc']:.4f}")

        # CSV로 결과 저장 (confusion_matrix 컬럼 제외)
        summary_path = os.path.join(os.path.dirname(checkpoint_files[0]), "checkpoint_performance_summary.csv")
        df_to_save = df_sorted.drop(columns=['confusion_matrix'])
        df_to_save.to_csv(summary_path, index=False, encoding='utf-8')
        print(f"\n💾 성능 요약 저장됨: {summary_path}")
    else:
        print("❌ 유효한 테스트 결과가 없습니다.")

    print(f"{'='*60}")
    print("🎉 모든 체크포인트 테스트 완료!")
    print(f"{'='*60}\n")


def save_test_results(true_y, pred_y, all_wav_files, macro_acc, micro_acc,
                     task_code, is_multi_task, model_architecture, experiment_id, ckpt_path=None, script_path=None,
                     speaker_results=None):
    """
    테스트 결과를 시각화하고 CSV로 저장

    Args:
        true_y: 실제 레이블
        pred_y: 예측 레이블
        all_wav_files: WAV 파일명 리스트
        macro_acc: Macro accuracy
        micro_acc: Micro accuracy
        task_code: 태스크 코드
        is_multi_task: 멀티태스크 여부
        model_architecture: 모델 아키텍처
        experiment_id: 실험 ID
        ckpt_path: 체크포인트 경로 (선택사항)
        script_path: 스크립트 경로 (선택사항)
        speaker_results: 화자별 voting 결과 (선택사항)
    """
    # 체크포인트 정보 추출
    epoch_str = "unknown"
    ckpt_info = "unknown"

    if ckpt_path and ckpt_path != "None":
        ckpt_filename = os.path.basename(ckpt_path)
        print(f"사용된 체크포인트 파일: {ckpt_filename}")

        ckpt_info = ckpt_filename.replace('.ckpt', '')
    else:
        print("경고: 체크포인트 경로를 찾을 수 없어 epoch 정보를 알 수 없습니다")
        # 기본값 설정
        ckpt_info = "no_checkpoint"

    # Confusion Matrix 계산 (시각화용)
    cf = confusion_matrix(true_y, pred_y)

    # Confusion Matrix 시각화
    _, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cf, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
                yticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'])
    plt.title(f"File-level\nBalanced Accuracy: {macro_acc*100:.2f}%, Accuracy: {micro_acc*100:.2f}%")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    # 테스트 결과 저장 디렉토리 구조 생성
    task_mapping = {
        "001": "mpt_ah", "002": "ddk_puh", "003": "ddk_tuh", "004": "ddk_kuh",
        "005": "ddk_puhtuhkuh", "006": "paragraph", "007": "mpt_ee",
        "008": "mpt_oo", "009": "word_reading"
    }

    task_type = task_mapping.get(task_code, f"task_{task_code}")

    # experiment_id가 None인 경우 기본값 설정
    if experiment_id is None:
        experiment_id = "unknown_experiment"

    # 스크립트 경로에서 상대 경로 추출
    relative_path = ""
    if script_path:
        script_abs_path = os.path.abspath(script_path)
        project_root = os.path.abspath(os.getcwd())

        if script_abs_path.startswith(project_root):
            rel_path = os.path.relpath(os.path.dirname(script_abs_path), project_root)
            if rel_path != ".":
                # training/ 디렉토리 제외
                path_parts = rel_path.split(os.sep)
                if path_parts[0] == "training" and len(path_parts) > 1:
                    relative_path = os.path.join(*path_parts[1:])
                else:
                    relative_path = rel_path

    # test_results/[script_relative_path]/task_type/model_architecture/experiment_id/
    # 단, multi_task_fusion의 경우 task_type 계층 제외: test_results/multi_task_fusion/model_architecture/experiment_id/
    if relative_path:
        # multi_task_fusion 스크립트의 경우 task_type 계층 제외 (relative_path에 이미 multi_task_fusion 포함됨)
        if task_code == "multitask":
            save_dir = os.path.join("test_results", relative_path, model_architecture, experiment_id)
        else:
            save_dir = os.path.join("test_results", relative_path, task_type, model_architecture, experiment_id)
    else:
        # script_path가 없으면 기존 방식 유지
        task_mode = "multi_task" if is_multi_task else "single_task"
        save_dir = os.path.join("test_results", task_mode, task_type, model_architecture, experiment_id)

    os.makedirs(save_dir, exist_ok=True)

    # Confusion Matrix 이미지 저장
    if ckpt_info and ckpt_info != "unknown":
        filename = f"test_confusion_matrix_{ckpt_info}.png"
        csv_filename = f"test_predictions_{ckpt_info}.csv"
    else:
        filename = "test_confusion_matrix_no_checkpoint.png"
        csv_filename = "test_predictions_no_checkpoint.csv"

    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n--- Confusion Matrix 저장됨: {save_path} ---")
    plt.close()

    # 예측 결과를 CSV로 저장
    csv_save_path = os.path.join(save_dir, csv_filename)

    # DataFrame 생성
    results_df = pd.DataFrame({
        'wav_file': all_wav_files,
        'true_label': true_y,
        'predicted_label': pred_y
    })

    # CSV로 저장
    results_df.to_csv(csv_save_path, index=False, encoding='utf-8')

    # 화자별 voting 결과 저장 (제공된 경우)
    if speaker_results is not None:
        if ckpt_info and ckpt_info != "unknown":
            speaker_csv_filename = f"test_speaker_voting_{ckpt_info}.csv"
            speaker_confusion_filename = f"test_speaker_confusion_matrix_{ckpt_info}.png"
        else:
            speaker_csv_filename = "test_speaker_voting_no_checkpoint.csv"
            speaker_confusion_filename = "test_speaker_confusion_matrix_no_checkpoint.png"

        # 화자별 결과 CSV 저장
        speaker_csv_path = os.path.join(save_dir, speaker_csv_filename)
        speaker_df = pd.DataFrame({
            'speaker_id': speaker_results['speaker_ids'],
            'true_label': speaker_results['speaker_true_labels'],
            'voted_label': speaker_results['speaker_voted_labels']
        })
        speaker_df.to_csv(speaker_csv_path, index=False, encoding='utf-8')

        # 화자별 Confusion Matrix 시각화 및 저장
        speaker_cf = confusion_matrix(speaker_results['speaker_true_labels'],
                                     speaker_results['speaker_voted_labels'])
        _, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(speaker_cf, annot=True, fmt='d', cmap='Greens', ax=ax,
                    xticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
                    yticklabels=['NORMAL', 'MILD-MODERATE', 'SEVERE'])
        plt.title(f"Speaker-level (Voting)\nBalanced Accuracy: {speaker_results['speaker_macro_acc']*100:.2f}%, Accuracy: {speaker_results['speaker_micro_acc']*100:.2f}%")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()

        speaker_confusion_path = os.path.join(save_dir, speaker_confusion_filename)
        plt.savefig(speaker_confusion_path, dpi=300, bbox_inches='tight')
        plt.close()


class DetailedModelCheckpoint(ModelCheckpoint):
    """학습 파라미터와 파일 정보를 메타데이터로 저장하는 커스텀 체크포인트 콜백"""

    def __init__(self, *args, **kwargs):
        # 추가 메타데이터를 위한 파라미터들
        self.training_metadata = kwargs.pop('training_metadata', {})
        super().__init__(*args, **kwargs)
        # 전체 학습 메타데이터를 저장할 통합 JSON 파일 경로
        self.unified_metadata_filepath = None
        self.checkpoints_history = []

    def _save_checkpoint(self, trainer, filepath):
        # 기본 체크포인트 저장
        super()._save_checkpoint(trainer, filepath)

        # 멀티 GPU 환경에서 rank 0 프로세스만 메타데이터 저장
        if trainer.is_global_zero:
            # 통합 메타데이터 파일 경로 설정 (처음 한 번만)
            if self.unified_metadata_filepath is None:
                checkpoint_dir = os.path.dirname(filepath)
                self.unified_metadata_filepath = os.path.join(checkpoint_dir, "training_metadata.json")

            # 현재 시간
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # 학습 파라미터 정보 수집
            hparams = trainer.lightning_module.hparams

            # 현재 에포크와 성능 지표
            current_epoch = trainer.current_epoch

            # 검증 지표들 수집
            logged_metrics = trainer.logged_metrics

            # 현재 체크포인트 정보 (logged_metrics에서 직접 접근)
            checkpoint_info = {
                "checkpoint_file": os.path.basename(filepath),
                "saved_at": current_time,
                "epoch": current_epoch,
                "train_macro_acc": float(logged_metrics.get('train_macro_acc', 0.0)),
                "train_micro_acc": float(logged_metrics.get('train_micro_acc', 0.0)),
                "train_macro_f1": float(logged_metrics.get('train_macro_f1', 0.0)),
                "train_micro_f1": float(logged_metrics.get('train_micro_f1', 0.0)),
                "val_macro_acc": float(logged_metrics.get('val_macro_acc', 0.0)),
                "val_micro_acc": float(logged_metrics.get('val_micro_acc', 0.0)),
                "val_macro_f1": float(logged_metrics.get('val_macro_f1', 0.0)),
                "val_micro_f1": float(logged_metrics.get('val_micro_f1', 0.0)),
                "val_loss": float(logged_metrics.get('val_loss', 0.0)),
            }

            # 체크포인트 히스토리에 추가
            self.checkpoints_history.append(checkpoint_info)

            # 기존 메타데이터 파일이 있으면 읽기
            if os.path.exists(self.unified_metadata_filepath):
                try:
                    with open(self.unified_metadata_filepath, 'r', encoding='utf-8') as f:
                        full_metadata = json.load(f)
                except:
                    full_metadata = {}
            else:
                # 첫 번째 체크포인트일 때 전체 메타데이터 구조 생성
                full_metadata = {
                    "training_info": {
                        "training_started": current_time,
                        "checkpoint_dir": os.path.dirname(filepath)
                    },
                    "training_parameters": {
                        "learning_rate": float(hparams.lr) if hasattr(hparams, 'lr') else None,
                        "batch_size": int(hparams.batch_size) if hasattr(hparams, 'batch_size') else None,
                        "max_epochs": int(hparams.max_epochs) if hasattr(hparams, 'max_epochs') else None,
                        "n_classes": int(hparams.n_classes) if hasattr(hparams, 'n_classes') else None,
                        "n_gpu": int(hparams.n_gpu) if hasattr(hparams, 'n_gpu') else None
                    },
                    "additional_metadata": self.training_metadata,
                    "checkpoints": []
                }

                # 데이터셋 통계 정보 추가 (모델에 따라 다를 수 있음)
                try:
                    if hasattr(trainer.lightning_module, 'train_dataset'):
                        train_size = len(trainer.lightning_module.train_dataset.samples)
                        full_metadata["dataset_info"] = full_metadata.get("dataset_info", {})
                        full_metadata["dataset_info"]["train_dataset_size"] = train_size

                    if hasattr(trainer.lightning_module, 'valid_dataset'):
                        valid_size = len(trainer.lightning_module.valid_dataset.samples)
                        full_metadata["dataset_info"] = full_metadata.get("dataset_info", {})
                        full_metadata["dataset_info"]["validation_dataset_size"] = valid_size

                    # 클래스 분포 정보
                    if hasattr(trainer.lightning_module, 'class_weights'):
                        class_weights = trainer.lightning_module.class_weights.cpu().numpy().tolist()
                        full_metadata["dataset_info"] = full_metadata.get("dataset_info", {})
                        full_metadata["dataset_info"]["class_weights"] = class_weights
                except Exception as e:
                    full_metadata["dataset_info"] = full_metadata.get("dataset_info", {})
                    full_metadata["dataset_info"]["statistics_error"] = str(e)

            # 체크포인트 리스트 업데이트
            full_metadata["checkpoints"] = self.checkpoints_history
            full_metadata["training_info"]["last_updated"] = current_time
            full_metadata["training_info"]["total_checkpoints_saved"] = len(self.checkpoints_history)

            # 최고 성능 체크포인트 정보 추가
            if self.checkpoints_history:
                best_checkpoint = max(self.checkpoints_history, key=lambda x: x['val_macro_acc'])
                full_metadata["best_checkpoint"] = best_checkpoint

            # JSON 파일로 저장
            with open(self.unified_metadata_filepath, 'w', encoding='utf-8') as f:
                json.dump(full_metadata, f, indent=2, ensure_ascii=False)

            if is_rank_zero():
                print(f"학습 메타데이터 업데이트됨: {self.unified_metadata_filepath}")