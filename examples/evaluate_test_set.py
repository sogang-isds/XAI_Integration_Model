#!/usr/bin/env python3
"""
테스트 세트 전체 성능 평가 스크립트

03_file_inference.py의 추론 로직을 직접 재사용하여 전체 테스트 데이터셋에 대한
모델 성능을 평가합니다.

사용법:
    python examples/evaluate_test_set.py --ckpt_path checkpoints/best_model.ckpt
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# examples 디렉토리도 추가 (03_file_inference import를 위해)
sys.path.insert(0, str(project_root / "examples"))

import torch
import json
from argparse import ArgumentParser
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import numpy as np
from tqdm import tqdm

from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel

# 03_file_inference.py의 함수들을 직접 import (importlib 사용)
import importlib.util
spec = importlib.util.spec_from_file_location(
    "file_inference_03",
    project_root / "examples" / "03_file_inference.py"
)
file_inference_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(file_inference_module)

# 함수 가져오기
load_audio_files = file_inference_module.load_audio_files
predict_speaker = file_inference_module.predict_speaker


# 태스크 매핑
TASK_MAPPING = {
    'task_001': 'mpt_ah',
    'task_002': 'ddk_puh',
    'task_003': 'ddk_tuh',
    'task_004': 'ddk_kuh',
    'task_005': 'ddk_pataka',
    'task_006': 'paragraph',
    'task_007': 'mpt_ee',
    'task_008': 'mpt_oo',
    'task_009': 'word',
}

SEVERITY_MAP = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}


def load_test_metadata(data_root: Path):
    """
    테스트 데이터셋 메타데이터 로드

    Returns:
        화자별로 정리된 딕셔너리 {speaker_id: {'severity': ..., 'tasks': {...}}}
    """
    metadata_path = data_root / "split/complete_files/test_complete_files_v1.9.2.json"

    with open(metadata_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 화자별로 파일 정리
    speakers = {}

    for task_key, task_data in data['by_task'].items():
        task_name = TASK_MAPPING[task_key]

        for file_info in task_data['files']:
            speaker_id = file_info['speaker_id']

            if speaker_id not in speakers:
                speakers[speaker_id] = {
                    'speaker_id': speaker_id,
                    'severity': file_info['severity'],
                    'severity_label': file_info['severity_label'],
                    'gender': file_info['gender'],
                    'gender_label': file_info['gender_label'],
                    'age': file_info['age'],
                    'tasks': {}  # 03_file_inference.py와 동일한 구조
                }

            # 파일 경로 저장 (절대 경로)
            wav_path = data_root / file_info['wav']
            speakers[speaker_id]['tasks'][task_name] = str(wav_path)

    return speakers


def calculate_metrics(y_true, y_pred, y_probs):
    """
    성능 지표 계산

    Args:
        y_true: Ground truth 레이블
        y_pred: 예측 레이블
        y_probs: 예측 확률 (N, 3)

    Returns:
        성능 지표 딕셔너리
    """
    # Accuracy
    micro_acc = accuracy_score(y_true, y_pred)

    # Macro accuracy (각 클래스별 accuracy의 평균)
    conf_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    class_accuracies = conf_matrix.diagonal() / conf_matrix.sum(axis=1)
    macro_acc = np.mean(class_accuracies)

    # Precision, Recall, F1 (macro & weighted)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )

    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    return {
        'micro_accuracy': micro_acc,
        'macro_accuracy': macro_acc,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': conf_matrix,
        'class_accuracies': class_accuracies,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'support': support,
    }


def print_results(metrics, y_true, y_pred):
    """
    결과 출력

    Args:
        metrics: 성능 지표 딕셔너리
        y_true: Ground truth 레이블
        y_pred: 예측 레이블
    """
    print("\n" + "="*70)
    print("테스트 세트 성능 평가 결과")
    print("="*70)

    print(f"\n📊 전체 성능 지표:")
    print(f"  Micro Accuracy:    {metrics['micro_accuracy']:.4f}")
    print(f"  Macro Accuracy:    {metrics['macro_accuracy']:.4f}")
    print(f"  Precision (Macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (Macro):    {metrics['recall_macro']:.4f}")
    print(f"  F1-Score (Macro):  {metrics['f1_macro']:.4f}")

    print(f"\n📈 클래스별 성능:")
    for i, class_name in enumerate(['NORMAL', 'MILD-MODERATE', 'SEVERE']):
        print(f"\n  {class_name}:")
        print(f"    Accuracy:  {metrics['class_accuracies'][i]:.4f}")
        print(f"    Precision: {metrics['precision_per_class'][i]:.4f}")
        print(f"    Recall:    {metrics['recall_per_class'][i]:.4f}")
        print(f"    F1-Score:  {metrics['f1_per_class'][i]:.4f}")
        print(f"    Support:   {metrics['support'][i]}")

    print(f"\n🔢 Confusion Matrix:")
    conf_matrix = metrics['confusion_matrix']
    print("                    Predicted")
    print("                NORMAL  MILD-MOD  SEVERE")
    for i, class_name in enumerate(['NORMAL', 'MILD-MOD', 'SEVERE']):
        print(f"  Actual {class_name:8s}  {conf_matrix[i, 0]:6d}  {conf_matrix[i, 1]:8d}  {conf_matrix[i, 2]:6d}")

    # sklearn classification report
    print(f"\n📋 Classification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
        digits=4
    ))


def main(args):
    """메인 함수"""

    print("="*70)
    print("테스트 세트 전체 성능 평가")
    print("="*70)
    print(f"체크포인트: {args.ckpt_path}")
    print(f"데이터 경로: {args.data_root}")
    print(f"\n⚙️  03_file_inference.py의 추론 로직 사용")

    # 데이터 경로
    data_root = Path(args.data_root)

    # 테스트 메타데이터 로드
    print("\n테스트 메타데이터 로드 중...")
    speakers = load_test_metadata(data_root)
    print(f"✓ 총 {len(speakers)}명의 화자 발견")

    # 클래스 분포 확인
    severity_counts = {}
    for speaker_data in speakers.values():
        severity = speaker_data['severity']
        severity_counts[severity] = severity_counts.get(severity, 0) + 1

    print("\n클래스 분포:")
    for severity, count in sorted(severity_counts.items()):
        print(f"  {SEVERITY_MAP[severity]:15s}: {count:3d}명")

    # 모델 로드
    print("\n" + "="*70)
    print("모델 로드 중...")
    print("="*70)

    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        args.ckpt_path,
        strict=False
    )
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"✓ 모델 로드 완료 (디바이스: {device})")

    # 추론 수행
    print("\n" + "="*70)
    print("추론 수행 중 (03_file_inference.py 로직 사용)")
    print("="*70)

    y_true = []
    y_pred = []
    y_probs = []
    results = []

    # tqdm으로 진행상황 표시 (상세 출력 억제)
    for speaker_id, speaker_data in tqdm(speakers.items(), desc="화자별 추론"):
        try:
            # 03_file_inference.py의 predict_speaker 함수 직접 사용
            # 출력을 억제하기 위해 임시로 stdout 리다이렉트
            import io
            import contextlib

            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                result = predict_speaker(model, speaker_data)

            # Ground truth 추가
            ground_truth = speaker_data['severity']

            y_true.append(ground_truth)
            y_pred.append(result['prediction'])
            y_probs.append([
                result['probabilities']['NORMAL'],
                result['probabilities']['MILD-MODERATE'],
                result['probabilities']['SEVERE']
            ])

            results.append({
                'speaker_id': speaker_id,
                'ground_truth': ground_truth,
                'prediction': result['prediction'],
                'probabilities': result['probabilities']
            })

        except Exception as e:
            print(f"\n⚠️  화자 {speaker_id} 추론 실패: {e}")
            import traceback
            traceback.print_exc()
            continue

    # NumPy 배열로 변환
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)

    # 성능 지표 계산
    print("\n성능 지표 계산 중...")
    metrics = calculate_metrics(y_true, y_pred, y_probs)

    # 결과 출력
    print_results(metrics, y_true, y_pred)

    # 결과 저장
    if args.save_results:
        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_data = {
            'metrics': {
                'micro_accuracy': float(metrics['micro_accuracy']),
                'macro_accuracy': float(metrics['macro_accuracy']),
                'precision_macro': float(metrics['precision_macro']),
                'recall_macro': float(metrics['recall_macro']),
                'f1_macro': float(metrics['f1_macro']),
                'confusion_matrix': metrics['confusion_matrix'].tolist(),
                'class_metrics': {
                    SEVERITY_MAP[i]: {
                        'accuracy': float(metrics['class_accuracies'][i]),
                        'precision': float(metrics['precision_per_class'][i]),
                        'recall': float(metrics['recall_per_class'][i]),
                        'f1': float(metrics['f1_per_class'][i]),
                        'support': int(metrics['support'][i])
                    }
                    for i in range(3)
                }
            },
            'predictions': [
                {
                    'speaker_id': res['speaker_id'],
                    'ground_truth': int(res['ground_truth']),
                    'ground_truth_label': SEVERITY_MAP[res['ground_truth']],
                    'prediction': int(res['prediction']),
                    'prediction_label': SEVERITY_MAP[res['prediction']],
                    'probabilities': res['probabilities']
                }
                for res in results
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)

        print(f"\n✓ 결과 저장 완료: {output_path}")

    print("\n프로그램 종료")


if __name__ == "__main__":
    parser = ArgumentParser(description="테스트 세트 전체 성능 평가 (03_file_inference.py 로직 재사용)")
    parser.add_argument(
        '--ckpt_path',
        type=str,
        required=True,
        help='체크포인트 파일 경로'
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='${AUDIO_DATA_HOME}',
        help='데이터 루트 경로'
    )
    parser.add_argument(
        '--save_results',
        action='store_true',
        help='결과를 JSON 파일로 저장'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='evaluation_results/test_set_results.json',
        help='결과 저장 경로'
    )

    args = parser.parse_args()
    main(args)
