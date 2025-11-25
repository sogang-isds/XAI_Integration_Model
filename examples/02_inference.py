#!/usr/bin/env python3
"""
추론 예제

이 스크립트는 학습된 모델을 사용하여 추론을 수행하는 다양한 방법을 보여줍니다.

사용법:
    python examples/02_inference.py --ckpt_path checkpoints/best_model.ckpt
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import pytorch_lightning as pl
from argparse import Namespace
import json
from datetime import datetime

from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel
from dataset import MultiTaskAllTasksDataset


def simple_inference(checkpoint_path):
    """단순 추론 예제"""

    print("="*60)
    print("단순 추론 예제")
    print("="*60)

    # 모델 로드
    print(f"\n체크포인트 로드: {checkpoint_path}")
    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        checkpoint_path,
        strict=False  # class_weights, loss_fn 불일치 허용
    )
    model.eval()
    model.cuda() if torch.cuda.is_available() else model.cpu()
    print("✓ 모델 로드 완료")

    # Trainer 설정
    trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=False
    )

    # 테스트 실행
    print("\n테스트 데이터셋 평가 중...")
    test_results = trainer.test(model)

    # 결과 출력
    print("\n" + "="*60)
    print("테스트 결과")
    print("="*60)
    for key, value in test_results[0].items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    return test_results


def batch_inference(checkpoint_path, batch_size=4):
    """배치 추론 예제"""

    print("="*60)
    print(f"배치 추론 예제 (Batch Size: {batch_size})")
    print("="*60)

    # 모델 로드
    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        checkpoint_path,
        strict=False
    )
    model.eval()

    # 배치 크기 설정
    model.args.batch_size = batch_size

    # Trainer
    trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=1,
        logger=False
    )

    # 테스트
    test_results = trainer.test(model)

    return test_results


def inference_with_predictions(checkpoint_path, save_predictions=True):
    """예측 결과를 저장하는 추론"""

    print("="*60)
    print("예측 결과 저장 추론")
    print("="*60)

    # 모델 로드
    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        checkpoint_path,
        strict=False
    )
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # 테스트 데이터로더 가져오기
    test_dataloader = model.test_dataloader()

    # 예측 수집
    all_predictions = []
    all_labels = []
    all_speaker_ids = []
    all_probabilities = []

    print("\n추론 실행 중...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_dataloader):
            # 배치 언팩
            (paragraph_audios_list, word_audios_list, ddk_audios_batch,
             mpt_audios_batch, labels, speaker_ids) = batch

            # GPU로 이동
            if torch.cuda.is_available():
                ddk_audios_batch = ddk_audios_batch.cuda()
                mpt_audios_batch = mpt_audios_batch.cuda()
                labels = labels.cuda()

            # Forward pass
            logits = model(
                paragraph_audios_list,
                word_audios_list,
                ddk_audios_batch,
                mpt_audios_batch
            )

            # 예측
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)

            # 결과 수집
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_speaker_ids.extend(speaker_ids)
            all_probabilities.extend(probabilities.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"  처리 완료: {batch_idx + 1}/{len(test_dataloader)} 배치")

    print("✓ 추론 완료")

    # 결과 분석
    correct = sum(p == l for p, l in zip(all_predictions, all_labels))
    accuracy = correct / len(all_predictions)

    print(f"\n전체 정확도: {accuracy:.4f} ({correct}/{len(all_predictions)})")

    # 클래스별 정확도
    severity_map = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}
    print("\n클래스별 정확도:")
    for class_id in range(3):
        class_predictions = [p for p, l in zip(all_predictions, all_labels) if l == class_id]
        if len(class_predictions) > 0:
            class_accuracy = sum(p == class_id for p in class_predictions) / len(class_predictions)
            print(f"  {severity_map[class_id]}: {class_accuracy:.4f}")

    # 예측 결과 저장
    if save_predictions:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = f'predictions_{timestamp}.json'

        results = {
            'metadata': {
                'checkpoint': checkpoint_path,
                'timestamp': timestamp,
                'total_samples': len(all_predictions),
                'accuracy': float(accuracy)
            },
            'predictions': []
        }

        for i, (speaker_id, pred, label, probs) in enumerate(zip(
            all_speaker_ids, all_predictions, all_labels, all_probabilities
        )):
            results['predictions'].append({
                'speaker_id': speaker_id,
                'predicted_severity': int(pred),
                'true_severity': int(label),
                'predicted_label': severity_map[pred],
                'true_label': severity_map[label],
                'correct': bool(pred == label),
                'probabilities': {
                    'NORMAL': float(probs[0]),
                    'MILD-MODERATE': float(probs[1]),
                    'SEVERE': float(probs[2])
                },
                'confidence': float(probs[pred])
            })

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"\n✓ 예측 결과 저장: {output_file}")

    return {
        'predictions': all_predictions,
        'labels': all_labels,
        'speaker_ids': all_speaker_ids,
        'probabilities': all_probabilities,
        'accuracy': accuracy
    }


def analyze_misclassifications(checkpoint_path):
    """오분류 샘플 분석"""

    print("="*60)
    print("오분류 샘플 분석")
    print("="*60)

    # 예측 수행
    results = inference_with_predictions(checkpoint_path, save_predictions=False)

    # 오분류 샘플 찾기
    misclassified = []
    for i, (speaker_id, pred, label, probs) in enumerate(zip(
        results['speaker_ids'],
        results['predictions'],
        results['labels'],
        results['probabilities']
    )):
        if pred != label:
            misclassified.append({
                'speaker_id': speaker_id,
                'predicted': pred,
                'true': label,
                'confidence': probs[pred],
                'true_class_prob': probs[label]
            })

    # 결과 출력
    print(f"\n오분류 샘플 수: {len(misclassified)}")
    print(f"전체 샘플 수: {len(results['predictions'])}")
    print(f"오분류율: {len(misclassified)/len(results['predictions'])*100:.2f}%")

    if len(misclassified) > 0:
        print("\n오분류 샘플 목록:")
        severity_map = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

        for i, sample in enumerate(misclassified, 1):
            print(f"\n[{i}] {sample['speaker_id']}")
            print(f"  예측: {severity_map[sample['predicted']]} (신뢰도: {sample['confidence']:.4f})")
            print(f"  실제: {severity_map[sample['true']]} (확률: {sample['true_class_prob']:.4f})")

    # 오분류 패턴 분석
    print("\n오분류 패턴:")
    confusion = {}
    for sample in misclassified:
        key = (sample['true'], sample['predicted'])
        confusion[key] = confusion.get(key, 0) + 1

    severity_map = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}
    for (true_class, pred_class), count in sorted(confusion.items()):
        print(f"  {severity_map[true_class]} → {severity_map[pred_class]}: {count}개")

    return misclassified


def compare_checkpoints(checkpoint_dir):
    """여러 체크포인트 비교"""

    print("="*60)
    print("체크포인트 비교")
    print("="*60)

    # 체크포인트 파일 찾기
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_files = sorted(checkpoint_dir.glob('*.ckpt'))

    if len(checkpoint_files) == 0:
        print(f"체크포인트 파일을 찾을 수 없습니다: {checkpoint_dir}")
        return

    print(f"\n발견된 체크포인트: {len(checkpoint_files)}개")

    # 각 체크포인트 평가
    results_list = []

    for ckpt_path in checkpoint_files:
        print(f"\n평가 중: {ckpt_path.name}")

        # 모델 로드 및 테스트
        model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
            str(ckpt_path),
            strict=False
        )
        trainer = pl.Trainer(
            accelerator='gpu' if torch.cuda.is_available() else 'cpu',
            devices=1,
            logger=False
        )
        test_results = trainer.test(model, verbose=False)

        results_list.append({
            'checkpoint': ckpt_path.name,
            'macro_acc': test_results[0]['test_macro_acc'],
            'micro_acc': test_results[0]['test_micro_acc']
        })

    # 결과 정렬 및 출력
    results_list.sort(key=lambda x: x['macro_acc'], reverse=True)

    print("\n" + "="*60)
    print("체크포인트 비교 결과 (Macro Acc 기준 정렬)")
    print("="*60)
    print(f"{'순위':<5} {'Macro Acc':<12} {'Micro Acc':<12} {'체크포인트'}")
    print("-"*60)

    for i, result in enumerate(results_list, 1):
        print(f"{i:<5} {result['macro_acc']:.4f}      {result['micro_acc']:.4f}      {result['checkpoint']}")

    return results_list


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="추론 예제")
    parser.add_argument('--ckpt_path', type=str, required=True,
                       help='체크포인트 파일 경로')
    parser.add_argument('--mode', type=str, default='simple',
                       choices=['simple', 'batch', 'save', 'analyze', 'compare'],
                       help='추론 모드')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='배치 크기 (batch 모드)')
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                       help='체크포인트 디렉토리 (compare 모드)')

    args = parser.parse_args()

    # 실행
    if args.mode == 'simple':
        simple_inference(args.ckpt_path)

    elif args.mode == 'batch':
        batch_inference(args.ckpt_path, args.batch_size)

    elif args.mode == 'save':
        inference_with_predictions(args.ckpt_path, save_predictions=True)

    elif args.mode == 'analyze':
        analyze_misclassifications(args.ckpt_path)

    elif args.mode == 'compare':
        if args.checkpoint_dir is None:
            print("오류: --checkpoint_dir 인자가 필요합니다")
            sys.exit(1)
        compare_checkpoints(args.checkpoint_dir)

    print("\n프로그램 종료")
