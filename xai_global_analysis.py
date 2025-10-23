"""
XAI Global Analysis Script

전체 테스트 데이터셋에 대한 XAI 분석 수행
- LOTO (Leave-One-Task-Out) 분석
- Integrated Gradients 기반 태스크 중요도
- Attention 기반 분석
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
from xai import AttentionBasedXAI, PerturbationBasedXAI, GradientBasedXAI, ContrastiveXAI, SHAPBasedXAI, XAIVisualizer


def main():
    parser = argparse.ArgumentParser(description='XAI Global Analysis')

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

    # XAI 분석 설정
    parser.add_argument('--run_loto', action='store_true',
                       help='LOTO 분석 실행')
    parser.add_argument('--run_gradient', action='store_true',
                       help='Integrated Gradients 분석 실행')
    parser.add_argument('--run_attention', action='store_true',
                       help='Attention 분석 실행')
    parser.add_argument('--run_contrastive', action='store_true',
                       help='Contrastive 분석 실행 (클래스 차별화 및 오분류 패턴)')
    parser.add_argument('--run_shap', action='store_true',
                       help='SHAP 분석 실행')
    parser.add_argument('--max_samples_gradient', type=int, default=100,
                       help='Gradient 분석 최대 샘플 수')
    parser.add_argument('--max_samples_attention', type=int, default=200,
                       help='Attention 분석 최대 샘플 수')
    parser.add_argument('--max_samples_per_class', type=int, default=50,
                       help='Contrastive 분석: 클래스당 최대 샘플 수')
    parser.add_argument('--max_samples_shap', type=int, default=100,
                       help='SHAP 분석 최대 샘플 수')
    parser.add_argument('--n_background_shap', type=int, default=50,
                       help='SHAP 배경 데이터 샘플 수')
    parser.add_argument('--shap_method', type=str, default='kernel',
                       choices=['kernel', 'deep'],
                       help='SHAP 방법: kernel (안정적, 기본값) 또는 deep (실험적)')
    parser.add_argument('--random_seed', type=int, default=42,
                       help='재현성을 위한 random seed (기본값: 42)')

    # 출력 설정
    parser.add_argument('--output_dir', type=str, default='xai_results',
                       help='결과 저장 디렉토리')
    parser.add_argument('--device', type=str, default='cuda',
                       help='디바이스 (cuda/cpu)')

    args = parser.parse_args()

    # 출력 디렉토리 생성
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'global_analysis_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"XAI Global Analysis")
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
    test_dataloader = model.test_dataloader()
    print(f"✅ 테스트 샘플 수: {len(model.test_dataset)}\n")

    # 시각화 도구 초기화
    visualizer = XAIVisualizer(output_dir=output_dir)

    # 결과 저장용 딕셔너리
    all_results = {
        'checkpoint': args.checkpoint_path,
        'timestamp': timestamp,
        'num_test_samples': len(model.test_dataset)
    }

    # ===== 1. LOTO 분석 =====
    if args.run_loto:
        print("\n" + "="*60)
        print("🔍 LOTO (Leave-One-Task-Out) 분석 시작")
        print("="*60 + "\n")

        perturbation_xai = PerturbationBasedXAI(model)
        loto_results = perturbation_xai.leave_one_task_out_analysis(
            test_dataloader,
            device=args.device
        )

        # 결과 저장
        all_results['loto'] = loto_results

        # 시각화
        visualizer.plot_loto_results(loto_results, save_name='loto_results.png')

        # JSON 저장
        loto_json_path = os.path.join(output_dir, 'loto_results.json')
        with open(loto_json_path, 'w', encoding='utf-8') as f:
            json.dump(loto_results, f, indent=2, ensure_ascii=False)
        print(f"✅ LOTO 결과 저장: {loto_json_path}\n")

    # ===== 2. Integrated Gradients 분석 =====
    if args.run_gradient:
        print("\n" + "="*60)
        print("🔍 Integrated Gradients 분석 시작")
        print(f"   최대 샘플 수: {args.max_samples_gradient}")
        print("="*60 + "\n")

        gradient_xai = GradientBasedXAI(model)
        gradient_results = gradient_xai.analyze_batch(
            test_dataloader,
            max_samples=args.max_samples_gradient,
            device=args.device
        )

        # 글로벌 중요도 계산
        global_importance = gradient_xai.compute_global_importance(gradient_results)

        # 결과 저장
        all_results['gradient'] = {
            'global_importance': global_importance,
            'num_analyzed_samples': len(gradient_results)
        }

        # 시각화
        visualizer.plot_class_specific_task_importance(
            global_importance,
            save_name='class_specific_importance.png'
        )

        # JSON 저장
        gradient_json_path = os.path.join(output_dir, 'gradient_results.json')
        with open(gradient_json_path, 'w', encoding='utf-8') as f:
            json.dump(global_importance, f, indent=2, ensure_ascii=False)
        print(f"✅ Gradient 결과 저장: {gradient_json_path}\n")

    # ===== 3. Attention 분석 =====
    if args.run_attention:
        print("\n" + "="*60)
        print("🔍 Attention 분석 시작")
        print(f"   최대 샘플 수: {args.max_samples_attention}")
        print("="*60 + "\n")

        attention_xai = AttentionBasedXAI(model)
        attention_results = attention_xai.analyze_batch(
            test_dataloader,
            max_samples=args.max_samples_attention
        )

        # 글로벌 통계 계산
        global_stats = attention_xai.compute_global_statistics(attention_results)

        # 결과 저장
        all_results['attention'] = {
            'global_statistics': global_stats,
            'num_analyzed_samples': len(attention_results)
        }

        # 시각화
        visualizer.plot_attention_weights_heatmap(
            attention_results,
            save_name='attention_heatmap.png'
        )

        # JSON 저장
        attention_json_path = os.path.join(output_dir, 'attention_results.json')
        with open(attention_json_path, 'w', encoding='utf-8') as f:
            json.dump(global_stats, f, indent=2, ensure_ascii=False)
        print(f"✅ Attention 결과 저장: {attention_json_path}\n")

    # ===== 4. Contrastive 분석 =====
    if args.run_contrastive:
        print("\n" + "="*60)
        print("🔍 Contrastive 분석 시작")
        print("="*60 + "\n")

        contrastive_xai = ContrastiveXAI(model)

        # 클래스 차별화 분석
        print("📊 클래스 차별화 분석 중...")
        discrimination_result = contrastive_xai.analyze_class_discrimination(
            test_dataloader,
            device=args.device,
            max_samples_per_class=args.max_samples_per_class
        )

        # 오분류 패턴 분석
        print("\n📊 오분류 패턴 분석 중...")
        misclass_result = contrastive_xai.analyze_misclassification_patterns(
            test_dataloader,
            device=args.device
        )

        # 결과 저장
        all_results['contrastive'] = {
            'discrimination': discrimination_result,
            'misclassification': misclass_result
        }

        # 시각화
        visualizer.plot_class_discrimination_heatmap(
            discrimination_result,
            save_name='class_discrimination_heatmap.png'
        )

        visualizer.plot_misclassification_analysis(
            misclass_result,
            save_name='misclassification_patterns.png'
        )

        # JSON 저장
        contrastive_json_path = os.path.join(output_dir, 'contrastive_results.json')
        with open(contrastive_json_path, 'w', encoding='utf-8') as f:
            # Confusion matrix 직렬화
            contrastive_serializable = {
                'discrimination': discrimination_result,
                'misclassification': {
                    **misclass_result,
                    'confusion_matrix': [[int(x) for x in row] for row in misclass_result['confusion_matrix']]
                }
            }
            json.dump(contrastive_serializable, f, indent=2, ensure_ascii=False)
        print(f"✅ Contrastive 결과 저장: {contrastive_json_path}\n")

    # ===== 5. SHAP 분석 =====
    shap_global_importance = None
    if args.run_shap:
        print("\n" + "="*60)
        print("🎯 SHAP 분석 시작")
        print("="*60 + "\n")

        shap_xai = SHAPBasedXAI(model, method=args.shap_method, random_seed=args.random_seed)

        # 배경 데이터 준비
        print("📦 SHAP 배경 데이터 준비 중...")
        shap_xai._prepare_background_data(
            test_dataloader,
            n_background=args.n_background_shap,
            device=args.device
        )

        # 배치 분석
        print(f"\n📊 SHAP 분석 중 (최대 {args.max_samples_shap}개 샘플)...")
        shap_batch_results = shap_xai.analyze_batch(
            test_dataloader,
            max_samples=args.max_samples_shap,
            device=args.device
        )

        # 글로벌 중요도 계산
        class_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']
        shap_global_importance = shap_xai.compute_global_importance(
            shap_batch_results,
            class_names=class_names
        )

        # 결과 저장
        all_results['shap'] = {
            'global_importance': shap_global_importance,
            'num_analyzed_samples': shap_batch_results['n_samples']
        }

        # 시각화
        print("\n📊 SHAP 시각화 생성 중...")

        # 1. 중요도 바 차트
        visualizer.plot_shap_importance(
            shap_global_importance,
            save_name='shap_importance.png'
        )

        # 2. 히스토그램 (기존 beeswarm)
        visualizer.plot_shap_histogram(
            shap_batch_results,
            save_name='shap_histogram.png'
        )

        # 3. Violin Plot
        visualizer.plot_shap_violin(
            shap_batch_results,
            save_name='shap_violin.png'
        )

        # 4. Box Plot
        visualizer.plot_shap_boxplot(
            shap_batch_results,
            save_name='shap_boxplot.png'
        )

        # 5. Beeswarm Combined (전통적 방식)
        visualizer.plot_shap_beeswarm_combined(
            shap_batch_results,
            save_name='shap_beeswarm.png'
        )

        # 6. 종합 요약 (3-in-1)
        visualizer.plot_shap_summary_combined(
            shap_batch_results,
            save_name='shap_summary_combined.png'
        )

        # JSON 저장 (numpy 배열은 제외)
        shap_json_path = os.path.join(output_dir, 'shap_results.json')
        with open(shap_json_path, 'w', encoding='utf-8') as f:
            json.dump(shap_global_importance, f, indent=2, ensure_ascii=False)
        print(f"✅ SHAP 결과 저장: {shap_json_path}\n")

    # ===== 6. 종합 비교 =====
    if args.run_loto and args.run_gradient:
        print("\n" + "="*60)
        print("📊 XAI 기법 비교 시각화")
        print("="*60 + "\n")

        visualizer.plot_task_importance_comparison(
            global_importance,
            loto_results,
            shap_results=shap_global_importance,
            save_name='task_importance_comparison.png'
        )

    # ===== 전체 결과 저장 =====
    summary_path = os.path.join(output_dir, 'xai_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "="*60)
    print("✅ XAI Global Analysis 완료!")
    print(f"📁 결과 저장 위치: {output_dir}")
    print("="*60 + "\n")

    # 주요 결과 요약 출력
    print("\n📋 주요 결과 요약:\n")

    if args.run_loto:
        print("📌 LOTO 분석 결과:")
        task_importance = all_results['loto']['task_importance']
        ranking = task_importance['ranking']
        print(f"   태스크 중요도 순위: {' > '.join(ranking)}")
        for task in ranking:
            macro_drop = task_importance[task]['macro_accuracy_drop']
            print(f"   - {task}: {macro_drop:.4f} (macro acc drop)")
        print()

    if args.run_gradient:
        print("📌 Integrated Gradients 분석 결과:")
        for class_name, class_data in global_importance.items():
            print(f"   [{class_name}]")
            # 중요도 순으로 정렬
            sorted_tasks = sorted(
                class_data.items(),
                key=lambda x: x[1]['mean'],
                reverse=True
            )
            for task, importance in sorted_tasks:
                print(f"     - {task}: {importance['mean']:.4f}")
        print()

    if args.run_attention:
        print("📌 Attention 분석 결과:")
        for class_name, class_data in global_stats.items():
            print(f"   [{class_name}]")
            means = class_data['task_attention_means']
            sorted_tasks = sorted(means.items(), key=lambda x: x[1], reverse=True)
            for task, mean_attn in sorted_tasks:
                print(f"     - {task}: {mean_attn:.4f}")
        print()

    if args.run_contrastive:
        print("📌 Contrastive 분석 결과:")
        discrimination_result = all_results['contrastive']['discrimination']
        misclass_result = all_results['contrastive']['misclassification']

        print("\n   클래스 차별화 태스크:")
        for pair_name, pair_data in discrimination_result['discrimination_analysis'].items():
            print(f"   [{pair_name}]")
            for task, score in pair_data['ranking'][:2]:
                print(f"     - {task}: {score:.4f}")

        print(f"\n   오분류 통계:")
        print(f"     총 오분류: {misclass_result['total_misclassified']}개")
        print(f"     정확도: {misclass_result['total_correctly_classified'] / (misclass_result['total_misclassified'] + misclass_result['total_correctly_classified']):.4f}")
        print()


if __name__ == '__main__':
    main()
