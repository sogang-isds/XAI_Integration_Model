"""
XAI Instance-level Analysis Script

특정 환자/샘플에 대한 상세 XAI 분석 및 개별 리포트 생성
"""

import torch
import os
import sys
import argparse
import json
import numpy as np
from datetime import datetime

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel
from xai import (
    AttentionBasedXAI, PerturbationBasedXAI, GradientBasedXAI, ContrastiveXAI,
    GradientTaskWeighting, TaskContributionAnalysis,
    XAIVisualizer
)


def convert_to_serializable(obj):
    """
    NumPy 배열, Tensor 등을 JSON 직렬화 가능한 형태로 변환
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, torch.Tensor):
        return obj.cpu().detach().numpy().tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_serializable(item) for item in obj)
    elif isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    else:
        return obj


def analyze_single_speaker(
    model,
    speaker_id: str,
    test_dataset,
    device: str = 'cuda',
    output_dir: str = 'xai_results'
):
    """
    단일 화자에 대한 전체 XAI 분석 수행

    Args:
        model: 학습된 모델
        speaker_id: 분석할 화자 ID
        test_dataset: 테스트 데이터셋
        device: 디바이스
        output_dir: 결과 저장 디렉토리
    """
    # 화자 데이터 찾기
    sample_data = None
    for sample in test_dataset.samples:
        if sample['speaker_id'] == speaker_id:
            sample_data = sample
            break

    if sample_data is None:
        print(f"❌ 화자 {speaker_id}를 찾을 수 없습니다.")
        return

    print(f"\n{'='*60}")
    print(f"화자: {speaker_id}")
    print(f"실제 레이블: {sample_data['severity']}")
    print(f"{'='*60}\n")

    # 데이터 로드
    paragraph_audios, word_audios, ddk_audios, mpt_audios, severity, _ = test_dataset[
        test_dataset.samples.index(sample_data)
    ]

    paragraph_length = len(paragraph_audios)
    word_length = len(word_audios)

    # 리스트를 텐서로 변환 (패딩 적용)
    if isinstance(paragraph_audios, list):
        # 각 세그먼트의 최대 길이 찾기
        max_len = max(seg.size(0) for seg in paragraph_audios)
        # 패딩 적용
        padded_segs = []
        for seg in paragraph_audios:
            if seg.size(0) < max_len:
                pad_len = max_len - seg.size(0)
                seg = torch.cat([seg, torch.zeros(pad_len, device=seg.device)])
            padded_segs.append(seg)
        paragraph_audios = torch.stack(padded_segs)

    if isinstance(word_audios, list):
        # 각 윈도우의 최대 길이 찾기
        max_len = max(win.size(0) for win in word_audios)
        # 패딩 적용
        padded_wins = []
        for win in word_audios:
            if win.size(0) < max_len:
                pad_len = max_len - win.size(0)
                win = torch.cat([win, torch.zeros(pad_len, device=win.device)])
            padded_wins.append(win)
        word_audios = torch.stack(padded_wins)

    # DDK 텐서 변환 (리스트인 경우)
    if isinstance(ddk_audios, list):
        max_len = max(audio.size(0) for audio in ddk_audios)
        padded_ddk = []
        for audio in ddk_audios:
            if audio.size(0) < max_len:
                pad_len = max_len - audio.size(0)
                audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
            padded_ddk.append(audio)
        ddk_audios = torch.stack(padded_ddk)

    # MPT 텐서 변환 (리스트인 경우)
    if isinstance(mpt_audios, list):
        max_len = max(audio.size(0) for audio in mpt_audios)
        padded_mpt = []
        for audio in mpt_audios:
            if audio.size(0) < max_len:
                pad_len = max_len - audio.size(0)
                audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
            padded_mpt.append(audio)
        mpt_audios = torch.stack(padded_mpt)

    # XAI 분석 도구 초기화
    attention_xai = AttentionBasedXAI(model)
    perturbation_xai = PerturbationBasedXAI(model)
    gradient_xai = GradientBasedXAI(model)
    contrastive_xai = ContrastiveXAI(model)
    visualizer = XAIVisualizer(output_dir=output_dir)

    # 1. Attention 분석
    print("🔍 Attention 분석 중...")
    attention_result = attention_xai.analyze_single_sample(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios
    )
    print("✅ Attention 분석 완료\n")

    # 2. Integrated Gradients 분석
    print("🔍 Integrated Gradients 분석 중...")
    gradient_result = gradient_xai.integrated_gradients(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        device=device
    )
    print("✅ Integrated Gradients 분석 완료\n")

    # 3. Perturbation 분석
    print("🔍 Perturbation 분석 중...")
    perturbation_result = perturbation_xai.analyze_sample_with_perturbation(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        device=device
    )
    print("✅ Perturbation 분석 완료\n")

    # 4. Gradient Weighting 분석
    print("⚡ Gradient Weighting 분석 중...")
    gradient_weighting = GradientTaskWeighting(model)
    grad_result = gradient_weighting.compute_task_gradient_importance(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        device=device
    )
    print("✅ Gradient Weighting 분석 완료\n")

    # 5. Task Contribution 분석
    print("💡 Task Contribution 분석 중...")
    task_contribution = TaskContributionAnalysis(model)
    contribution_result = task_contribution.compute_task_contributions(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        device=device
    )
    print("✅ Task Contribution 분석 완료\n")

    # Task Contribution waterfall 차트
    visualizer.plot_task_contribution_waterfall(
        contribution_result,
        class_names=['NORMAL', 'MILD-MODERATE', 'SEVERE'],
        save_name=f'task_contribution_{speaker_id}.png'
    )

    # 6. Decision Boundary 분석 (대조 분석)
    print("🔍 Decision Boundary 분석 중...")
    boundary_result = contrastive_xai.analyze_decision_boundary(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        device=device
    )
    print("✅ Decision Boundary 분석 완료\n")

    # 6. 결정 경계 시각화
    visualizer.plot_decision_boundary_sensitivity(
        boundary_result,
        save_name=f'decision_boundary_{speaker_id}.png'
    )

    # 7. 개별 리포트 생성
    print("📊 개별 리포트 생성 중...")
    visualizer.create_individual_report(
        speaker_id,
        attention_result,
        gradient_result,
        perturbation_result
    )
    print("✅ 개별 리포트 생성 완료\n")

    # 8. 상세 결과 JSON 저장
    detailed_results = {
        'speaker_id': speaker_id,
        'true_label': int(severity),
        'attention_analysis': attention_result,
        'gradient_analysis': {
            'target_class': gradient_result['target_class'],
            'task_attributions': {
                task: {
                    'attribution_magnitude': attr['attribution_magnitude'],
                    'relative_importance': attr['relative_importance']
                }
                for task, attr in gradient_result['task_attributions'].items()
            },
            'importance_ranking': gradient_result['importance_ranking']
        },
        'perturbation_analysis': perturbation_result,
        'decision_boundary_analysis': {
            'original_prediction': boundary_result['original_prediction'],
            'sensitivity_ranking': boundary_result['sensitivity_ranking']
        }
    }

    # Gradient Weighting 결과 추가
    detailed_results['gradient_weighting_analysis'] = {
        'target_class': grad_result['target_class'],
        'task_gradients': {
            task: {
                'gradient_norm': grad['gradient_norm'],
                'relative_importance': grad['relative_importance']
            }
            for task, grad in grad_result['task_gradients'].items()
        },
        'importance_ranking': grad_result['importance_ranking']
    }

    # Task Contribution 결과 추가
    detailed_results['task_contribution_analysis'] = {
        'predicted_class': contribution_result['predicted_class'],
        'full_probabilities': contribution_result['full_probabilities'],
        'task_contributions': {
            task: {
                'predicted_class_shift': contrib['predicted_class_shift'],
                'contribution_score': contrib['contribution_score'],
                'relative_importance': contrib['relative_importance']
            }
            for task, contrib in contribution_result['task_contributions'].items()
        },
        'importance_ranking': contribution_result['importance_ranking']
    }

    # NumPy 배열 등을 JSON 직렬화 가능한 형태로 변환
    serializable_results = convert_to_serializable(detailed_results)

    json_path = os.path.join(output_dir, f'detailed_analysis_{speaker_id}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    print(f"✅ 상세 결과 저장: {json_path}\n")

    # 7. 결과 요약 출력
    print_analysis_summary(speaker_id, attention_result, gradient_result, perturbation_result, boundary_result, contribution_result, grad_result)


def print_analysis_summary(speaker_id, attention_result, gradient_result, perturbation_result, boundary_result, contribution_result, grad_result):
    """분석 결과 요약 출력"""
    print(f"\n{'='*60}")
    print(f"📋 {speaker_id} 분석 요약")
    print(f"{'='*60}\n")

    # 예측 정보
    pred = attention_result['prediction']
    severity_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
    print(f"🎯 예측:")
    print(f"   클래스: {severity_names[pred['class']]}")
    print(f"   확신도: {pred['confidence']:.4f}")
    print(f"   확률 분포: NORMAL={pred['probabilities'][0]:.4f}, "
          f"MILD-MODERATE={pred['probabilities'][1]:.4f}, "
          f"SEVERE={pred['probabilities'][2]:.4f}\n")

    # Integrated Gradients 중요도
    print("📊 태스크 중요도 (Integrated Gradients):")
    for task, importance in gradient_result['importance_ranking']:
        print(f"   {task}: {importance:.4f}")
    print()

    # Gradient Weighting 중요도
    print("⚡ 태스크 중요도 (Gradient Weighting):")
    for task, importance in grad_result['importance_ranking']:
        print(f"   {task}: {importance:.4f}")
    print()

    # Task Contribution 중요도
    print("💡 태스크 기여도 (Task Contribution):")
    for task, importance in contribution_result['importance_ranking']:
        print(f"   {task}: {importance:.4f}")
    print()

    # Perturbation 영향
    print("🔍 태스크 제거 영향 (Perturbation):")
    baseline_pred = perturbation_result['baseline']['prediction']
    for task, result in perturbation_result['task_removal'].items():
        changed = "🔴 변경됨" if result['prediction_changed'] else "✅ 유지"
        prob_change = result['prob_change'][baseline_pred]
        print(f"   {task} 제거: {changed} (확률 변화: {prob_change:+.4f})")
    print()

    # Decision Boundary 민감도
    print("⚡ 결정 경계 민감도 (Decision Boundary):")
    for task, score in boundary_result['sensitivity_ranking']:
        print(f"   {task}: {score:.4f}")
    print()

    # Attention 주요 발견
    print("👁️ Attention 주요 발견:")
    attention_analysis = attention_result['attention_analysis']

    # DDK 가장 중요한 서브태스크
    ddk_important = attention_analysis['ddk']['most_important_task']
    print(f"   DDK 주요 서브태스크: {ddk_important}")

    # MPT 가장 중요한 서브태스크
    mpt_important = attention_analysis['mpt']['most_important_task']
    print(f"   MPT 주요 서브태스크: {mpt_important}")

    # Paragraph top 3 세그먼트
    para_top3 = attention_analysis['paragraph']['top3_indices']
    print(f"   Paragraph 주요 세그먼트: {para_top3}")

    # Word top 3 윈도우
    word_top3 = attention_analysis['word']['top3_indices']
    print(f"   Word 주요 윈도우: {word_top3}")

    print(f"\n{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description='XAI Instance-level Analysis')

    # 모델 관련
    parser.add_argument('--checkpoint_path', type=str, required=True,
                       help='학습된 모델 체크포인트 경로')
    parser.add_argument('--n_classes', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--max_paragraph_segments', type=int, default=None)
    parser.add_argument('--max_word_windows', type=int, default=None)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--is_multi_task', type=bool, default=True)
    parser.add_argument('--model_architecture', type=str, default='multitask_all_tasks')

    # 분석 대상
    parser.add_argument('--speaker_id', type=str, default=None,
                       help='분석할 화자 ID (None이면 무작위 샘플)')
    parser.add_argument('--num_random_samples', type=int, default=5,
                       help='무작위 샘플 수 (speaker_id가 None일 때)')
    parser.add_argument('--analyze_misclassified', action='store_true',
                       help='오분류된 샘플만 분석')

    # 출력 설정
    parser.add_argument('--output_dir', type=str, default='xai_results',
                       help='결과 저장 디렉토리')
    parser.add_argument('--device', type=str, default='cuda',
                       help='디바이스 (cuda/cpu)')

    args = parser.parse_args()

    # 출력 디렉토리 생성
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'instance_analysis_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"XAI Instance-level Analysis")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Output Directory: {output_dir}")
    print(f"Device: {args.device}")
    print(f"{'='*60}\n")

    # 모델 로드
    print("📦 모델 로딩 중...")
    model = MultiTaskAllTasksSpeakerFusionModel(args)
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False)

    # state_dict에서 불필요한 키 제거
    state_dict = checkpoint['state_dict']
    state_dict = {k: v for k, v in state_dict.items()
                  if k not in ['class_weights', 'loss_fn.weight']}

    model.load_state_dict(state_dict, strict=False)
    model.to(args.device)
    model.eval()
    print("✅ 모델 로딩 완료\n")

    # 데이터셋 준비
    print("📊 테스트 데이터셋 준비 중...")
    model.setup('test')
    test_dataset = model.test_dataset
    print(f"✅ 테스트 샘플 수: {len(test_dataset)}\n")

    # 분석 대상 선정
    if args.speaker_id:
        # 특정 화자 분석
        analyze_single_speaker(model, args.speaker_id, test_dataset, args.device, output_dir)

    elif args.analyze_misclassified:
        # 오분류 샘플 찾기
        print("🔍 오분류 샘플 찾는 중...\n")
        misclassified_speakers = find_misclassified_samples(
            model, test_dataset, args.device
        )

        if len(misclassified_speakers) == 0:
            print("✅ 오분류된 샘플이 없습니다!")
        else:
            print(f"📌 {len(misclassified_speakers)}개의 오분류 샘플 발견\n")

            # 최대 num_random_samples개 분석
            num_to_analyze = min(args.num_random_samples, len(misclassified_speakers))
            for speaker_id in misclassified_speakers[:num_to_analyze]:
                analyze_single_speaker(model, speaker_id, test_dataset, args.device, output_dir)

    else:
        # 무작위 샘플 분석
        import random
        all_speaker_ids = [sample['speaker_id'] for sample in test_dataset.samples]
        random_speakers = random.sample(all_speaker_ids, min(args.num_random_samples, len(all_speaker_ids)))

        print(f"🎲 무작위 {len(random_speakers)}개 샘플 분석\n")

        for speaker_id in random_speakers:
            analyze_single_speaker(model, speaker_id, test_dataset, args.device, output_dir)

    print("\n" + "="*60)
    print("✅ XAI Instance-level Analysis 완료!")
    print(f"📁 결과 저장 위치: {output_dir}")
    print("="*60 + "\n")


def find_misclassified_samples(model, test_dataset, device):
    """오분류된 샘플의 speaker_id 리스트 반환"""
    misclassified = []

    model.eval()
    with torch.no_grad():
        for idx, sample in enumerate(test_dataset.samples):
            # 데이터 로드
            paragraph_audios, word_audios, ddk_audios, mpt_audios, severity, speaker_id = test_dataset[idx]

            # 배치 차원 추가
            paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
            word_audios_batch = word_audios.unsqueeze(0).to(device)
            ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
            mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
            paragraph_lengths = torch.tensor([len(paragraph_audios)], device=device)
            word_lengths = torch.tensor([len(word_audios)], device=device)

            # 예측
            logits = model(
                paragraph_audios_batch, paragraph_lengths,
                word_audios_batch, word_lengths,
                ddk_audios_batch, mpt_audios_batch
            )
            pred = torch.argmax(logits, dim=-1).item()

            # 오분류 체크
            if pred != severity:
                misclassified.append(speaker_id)

    return misclassified


if __name__ == '__main__':
    main()
