"""
XAI Contrastive Analysis Script

대조 분석(Contrastive Analysis)을 통한 모델 설명:
- Counterfactual Explanations
- 클래스 간 차별화 요인 분석
- 오분류 패턴 분석
- 결정 경계 민감도 분석
- 프로토타입 비교
"""

import torch
import os
import sys
import argparse
import json
from datetime import datetime

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel
from xai import ContrastiveXAI, XAIVisualizer


def analyze_with_counterfactuals(
    model,
    speaker_id: str,
    test_dataset,
    target_class: int,
    device: str = 'cuda',
    output_dir: str = 'xai_results'
):
    """
    단일 샘플에 대한 Counterfactual 분석

    Args:
        model: 학습된 모델
        speaker_id: 분석할 화자 ID
        test_dataset: 테스트 데이터셋
        target_class: 목표 클래스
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
        return None

    print(f"\n{'='*60}")
    print(f"🔍 Counterfactual 분석: {speaker_id}")
    print(f"목표 클래스: {target_class}")
    print(f"{'='*60}\n")

    # 데이터 로드 및 패딩
    paragraph_audios, word_audios, ddk_audios, mpt_audios, severity, _ = test_dataset[
        test_dataset.samples.index(sample_data)
    ]

    paragraph_length = len(paragraph_audios)
    word_length = len(word_audios)

    # 패딩 처리 (helper 함수 사용)
    paragraph_audios = _pad_audio_tensor(paragraph_audios)
    word_audios = _pad_audio_tensor(word_audios)
    ddk_audios = _pad_audio_tensor(ddk_audios)
    mpt_audios = _pad_audio_tensor(mpt_audios)

    # Counterfactual 분석
    contrastive_xai = ContrastiveXAI(model)
    visualizer = XAIVisualizer(output_dir=output_dir)

    cf_result = contrastive_xai.generate_counterfactuals(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        target_class=target_class,
        device=device
    )

    # 결과 출력
    if cf_result['success']:
        print("✅ Counterfactual 생성 성공!")
        print(f"   원본 예측: {cf_result['original_prediction']}")
        print(f"   최종 예측: {cf_result['final_prediction']}")
        print(f"   총 변경량: {cf_result['total_distance']:.4f}")
        print(f"\n   태스크별 변경량:")
        for task, change in cf_result['most_critical_tasks']:
            print(f"      {task}: {change:.4f}")
    else:
        print(f"❌ Counterfactual 생성 실패: {cf_result.get('message', 'Unknown error')}")

    # 시각화
    visualizer.plot_counterfactual_path(
        cf_result,
        save_name=f'counterfactual_{speaker_id}_to_{target_class}.png'
    )

    # JSON 저장
    json_path = os.path.join(output_dir, f'counterfactual_{speaker_id}_to_{target_class}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(cf_result, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 결과 저장: {json_path}\n")

    return cf_result


def analyze_class_discrimination(
    model,
    test_dataloader,
    device: str = 'cuda',
    output_dir: str = 'xai_results',
    max_samples_per_class: int = 50
):
    """
    클래스 간 차별화 요인 분석

    Args:
        model: 학습된 모델
        test_dataloader: 테스트 데이터로더
        device: 디바이스
        output_dir: 결과 저장 디렉토리
        max_samples_per_class: 클래스당 최대 샘플 수
    """
    print(f"\n{'='*60}")
    print("🔍 클래스 차별화 요인 분석")
    print(f"{'='*60}\n")

    contrastive_xai = ContrastiveXAI(model)
    visualizer = XAIVisualizer(output_dir=output_dir)

    discrimination_result = contrastive_xai.analyze_class_discrimination(
        test_dataloader,
        device=device,
        max_samples_per_class=max_samples_per_class
    )

    # 결과 출력
    print("\n📊 클래스 쌍별 차별화 태스크 순위:\n")
    for pair_name, pair_data in discrimination_result['discrimination_analysis'].items():
        print(f"   {pair_name}:")
        for task, score in pair_data['ranking']:
            print(f"      {task}: {score:.4f}")
        print()

    # 시각화
    visualizer.plot_class_discrimination_heatmap(
        discrimination_result,
        save_name='class_discrimination_heatmap.png'
    )

    # JSON 저장
    json_path = os.path.join(output_dir, 'class_discrimination_analysis.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(discrimination_result, f, indent=2, ensure_ascii=False)

    print(f"✅ 결과 저장: {json_path}\n")

    return discrimination_result


def analyze_misclassification_patterns(
    model,
    test_dataloader,
    device: str = 'cuda',
    output_dir: str = 'xai_results'
):
    """
    오분류 패턴 분석

    Args:
        model: 학습된 모델
        test_dataloader: 테스트 데이터로더
        device: 디바이스
        output_dir: 결과 저장 디렉토리
    """
    print(f"\n{'='*60}")
    print("🔍 오분류 패턴 분석")
    print(f"{'='*60}\n")

    contrastive_xai = ContrastiveXAI(model)
    visualizer = XAIVisualizer(output_dir=output_dir)

    misclass_result = contrastive_xai.analyze_misclassification_patterns(
        test_dataloader,
        device=device
    )

    # 결과 출력
    print(f"\n📊 오분류 통계:")
    print(f"   총 오분류: {misclass_result['total_misclassified']}개")
    print(f"   총 정분류: {misclass_result['total_correctly_classified']}개")
    print(f"   정확도: {misclass_result['total_correctly_classified'] / (misclass_result['total_misclassified'] + misclass_result['total_correctly_classified']):.4f}\n")

    print("📋 오분류 패턴별 상세:\n")
    for pattern_name, pattern_data in misclass_result['misclassification_patterns'].items():
        print(f"   {pattern_name} ({pattern_data['num_samples']}건):")
        if pattern_data['suspect_tasks']:
            print(f"      의심 태스크:")
            for task, diff in pattern_data['suspect_tasks'][:2]:
                print(f"         {task}: {diff:+.4f}")
        print()

    # 시각화
    visualizer.plot_misclassification_analysis(
        misclass_result,
        save_name='misclassification_patterns.png'
    )

    # JSON 저장
    json_path = os.path.join(output_dir, 'misclassification_analysis.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        # Confusion matrix를 일반 리스트로 변환
        misclass_result_serializable = {
            **misclass_result,
            'confusion_matrix': [[int(x) for x in row] for row in misclass_result['confusion_matrix']]
        }
        json.dump(misclass_result_serializable, f, indent=2, ensure_ascii=False)

    print(f"✅ 결과 저장: {json_path}\n")

    return misclass_result


def analyze_decision_boundary(
    model,
    speaker_id: str,
    test_dataset,
    device: str = 'cuda',
    output_dir: str = 'xai_results'
):
    """
    결정 경계 민감도 분석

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
        return None

    print(f"\n{'='*60}")
    print(f"🔍 결정 경계 민감도 분석: {speaker_id}")
    print(f"{'='*60}\n")

    # 데이터 로드 및 패딩
    paragraph_audios, word_audios, ddk_audios, mpt_audios, severity, _ = test_dataset[
        test_dataset.samples.index(sample_data)
    ]

    paragraph_length = len(paragraph_audios)
    word_length = len(word_audios)

    paragraph_audios = _pad_audio_tensor(paragraph_audios)
    word_audios = _pad_audio_tensor(word_audios)
    ddk_audios = _pad_audio_tensor(ddk_audios)
    mpt_audios = _pad_audio_tensor(mpt_audios)

    # 분석
    contrastive_xai = ContrastiveXAI(model)
    visualizer = XAIVisualizer(output_dir=output_dir)

    boundary_result = contrastive_xai.analyze_decision_boundary(
        paragraph_audios,
        paragraph_length,
        word_audios,
        word_length,
        ddk_audios,
        mpt_audios,
        device=device
    )

    # 결과 출력
    print("\n📊 태스크별 민감도 순위:\n")
    for task, score in boundary_result['sensitivity_ranking']:
        print(f"   {task}: {score:.4f}")

    # 시각화
    visualizer.plot_decision_boundary_sensitivity(
        boundary_result,
        save_name=f'decision_boundary_{speaker_id}.png'
    )

    # JSON 저장
    json_path = os.path.join(output_dir, f'decision_boundary_{speaker_id}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(boundary_result, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 결과 저장: {json_path}\n")

    return boundary_result


def _pad_audio_tensor(audio_list):
    """오디오 리스트를 텐서로 변환 (패딩 적용)"""
    if isinstance(audio_list, torch.Tensor):
        return audio_list

    max_len = max(audio.size(0) for audio in audio_list)
    padded_list = []

    for audio in audio_list:
        if audio.size(0) < max_len:
            pad_len = max_len - audio.size(0)
            audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
        padded_list.append(audio)

    return torch.stack(padded_list)


def main():
    parser = argparse.ArgumentParser(description='XAI Contrastive Analysis')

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

    # 분석 타입
    parser.add_argument('--analysis_type', type=str, default='all',
                       choices=['counterfactual', 'discrimination', 'misclassification',
                               'decision_boundary', 'all'],
                       help='실행할 분석 타입')

    # Counterfactual 분석 설정
    parser.add_argument('--speaker_id', type=str, default=None,
                       help='Counterfactual/Decision Boundary 분석할 화자 ID')
    parser.add_argument('--target_class', type=int, default=None,
                       help='Counterfactual 목표 클래스 (0=NORMAL, 1=MILD, 2=SEVERE)')

    # 클래스 차별화 분석 설정
    parser.add_argument('--max_samples_per_class', type=int, default=50,
                       help='클래스별 최대 샘플 수 (차별화 분석)')

    # 출력 설정
    parser.add_argument('--output_dir', type=str, default='xai_results',
                       help='결과 저장 디렉토리')
    parser.add_argument('--device', type=str, default='cuda',
                       help='디바이스 (cuda/cpu)')

    args = parser.parse_args()

    # 출력 디렉토리 생성
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'contrastive_analysis_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"XAI Contrastive Analysis")
    print(f"{'='*60}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Analysis Type: {args.analysis_type}")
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
    test_dataloader = model.test_dataloader()
    print(f"✅ 테스트 샘플 수: {len(test_dataset)}\n")

    # 분석 실행
    results = {}

    if args.analysis_type in ['counterfactual', 'all']:
        if args.speaker_id and args.target_class is not None:
            cf_result = analyze_with_counterfactuals(
                model,
                args.speaker_id,
                test_dataset,
                args.target_class,
                args.device,
                output_dir
            )
            results['counterfactual'] = cf_result
        else:
            print("⚠️  Counterfactual 분석을 위해서는 --speaker_id와 --target_class를 지정해야 합니다.")

    if args.analysis_type in ['discrimination', 'all']:
        discrimination_result = analyze_class_discrimination(
            model,
            test_dataloader,
            args.device,
            output_dir,
            args.max_samples_per_class
        )
        results['discrimination'] = discrimination_result

    if args.analysis_type in ['misclassification', 'all']:
        misclass_result = analyze_misclassification_patterns(
            model,
            test_dataloader,
            args.device,
            output_dir
        )
        results['misclassification'] = misclass_result

    if args.analysis_type in ['decision_boundary', 'all']:
        if args.speaker_id:
            boundary_result = analyze_decision_boundary(
                model,
                args.speaker_id,
                test_dataset,
                args.device,
                output_dir
            )
            results['decision_boundary'] = boundary_result
        else:
            print("⚠️  Decision Boundary 분석을 위해서는 --speaker_id를 지정해야 합니다.")

    print("\n" + "="*60)
    print("✅ XAI Contrastive Analysis 완료!")
    print(f"📁 결과 저장 위치: {output_dir}")
    print("="*60 + "\n")


if __name__ == '__main__':
    main()
