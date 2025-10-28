"""
XAI Visualization 유틸리티

XAI 분석 결과를 시각화하는 도구들
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUI 없이 사용
import seaborn as sns
import numpy as np
from typing import Dict, List, Optional
import os


class XAIVisualizer:
    """
    XAI 결과 시각화 클래스
    """

    def __init__(self, output_dir: str = 'xai_results'):
        """
        Args:
            output_dir: 시각화 결과 저장 디렉토리
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        # 한글 폰트 설정
        plt.rcParams['font.family'] = 'DejaVu Sans'
        plt.rcParams['axes.unicode_minus'] = False

        # 태스크 색상 정의
        self.task_colors = {
            'paragraph': '#FF6B6B',
            'word': '#4ECDC4',
            'ddk': '#45B7D1',
            'mpt': '#FFA07A'
        }

        self.task_labels = {
            'paragraph': 'Paragraph',
            'word': 'Word',
            'ddk': 'DDK',
            'mpt': 'MPT'
        }

    def plot_loto_results(
        self,
        loto_results: Dict,
        save_name: str = 'loto_results.png'
    ):
        """
        LOTO (Leave-One-Task-Out) 분석 결과 시각화

        Args:
            loto_results: PerturbationBasedXAI.leave_one_task_out_analysis()의 결과
            save_name: 저장 파일명
        """
        baseline = loto_results['baseline']
        leave_one_out = loto_results['leave_one_out']
        task_importance = loto_results['task_importance']

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # === 1. Macro Accuracy 비교 ===
        tasks = list(leave_one_out.keys())
        macro_accs = [leave_one_out[task]['macro_accuracy'] for task in tasks]
        baseline_macro = baseline['macro_accuracy']

        ax = axes[0]
        x_pos = np.arange(len(tasks) + 1)
        values = [baseline_macro] + macro_accs
        labels = ['Baseline'] + tasks

        colors = ['green'] + [self.task_colors[task] for task in tasks]

        bars = ax.bar(x_pos, values, color=colors, alpha=0.7, edgecolor='black')
        ax.axhline(y=baseline_macro, color='green', linestyle='--', linewidth=2, label='Baseline')
        ax.set_ylabel('Macro Accuracy', fontsize=12)
        ax.set_title('Macro Accuracy: Baseline vs Task Removal', fontsize=14, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylim([0, 1.0])
        ax.grid(axis='y', alpha=0.3)

        # 값 표시
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)

        # === 2. Task Importance (Macro Accuracy Drop) ===
        ax = axes[1]
        importance_values = [task_importance[task]['macro_accuracy_drop'] for task in tasks]
        colors_imp = [self.task_colors[task] for task in tasks]

        bars = ax.bar(tasks, importance_values, color=colors_imp, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Macro Accuracy Drop', fontsize=12)
        ax.set_title('Task Importance (Performance Drop)', fontsize=14, fontweight='bold')
        ax.set_xticklabels(tasks, rotation=45, ha='right')
        ax.grid(axis='y', alpha=0.3)

        # 값 표시
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ LOTO 결과 시각화 저장: {save_path}")

    def plot_attention_weights_heatmap(
        self,
        attention_analysis_results: List[Dict],
        save_name: str = 'attention_heatmap.png',
        max_samples: int = 50
    ):
        """
        Attention weights 히트맵 시각화

        Args:
            attention_analysis_results: AttentionBasedXAI.analyze_batch()의 결과
            save_name: 저장 파일명
            max_samples: 표시할 최대 샘플 수
        """
        # 샘플 수 제한
        results = attention_analysis_results[:max_samples]

        # DDK와 MPT의 평균 attention weights 추출
        ddk_weights = []
        mpt_weights = []

        for result in results:
            ddk_attn = result['attention_weights']['ddk']  # (4,)
            mpt_attn = result['attention_weights']['mpt']  # (3,)

            ddk_weights.append(ddk_attn)
            mpt_weights.append(mpt_attn)

        ddk_weights = np.array(ddk_weights)  # (N, 4)
        mpt_weights = np.array(mpt_weights)  # (N, 3)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # === DDK Attention Heatmap ===
        ax = axes[0]
        sns.heatmap(
            ddk_weights.T,
            cmap='YlOrRd',
            cbar=True,
            ax=ax,
            yticklabels=['peo', 'teo', 'keo', 'peo-teo-keo'],
            xticklabels=False
        )
        ax.set_title('DDK Task Attention Weights', fontsize=14, fontweight='bold')
        ax.set_xlabel('Samples', fontsize=12)
        ax.set_ylabel('DDK Tasks', fontsize=12)

        # === MPT Attention Heatmap ===
        ax = axes[1]
        sns.heatmap(
            mpt_weights.T,
            cmap='YlGnBu',
            cbar=True,
            ax=ax,
            yticklabels=['a', 'i', 'u'],
            xticklabels=False
        )
        ax.set_title('MPT Task Attention Weights', fontsize=14, fontweight='bold')
        ax.set_xlabel('Samples', fontsize=12)
        ax.set_ylabel('MPT Tasks', fontsize=12)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Attention 히트맵 저장: {save_path}")

    def plot_task_importance_comparison(
        self,
        gradient_results: Dict,
        loto_results: Dict,
        shap_results: Optional[Dict] = None,
        save_name: str = 'task_importance_comparison.png'
    ):
        """
        Gradient 기반 중요도, LOTO 중요도, SHAP 중요도 비교 시각화

        Args:
            gradient_results: GradientBasedXAI.compute_global_importance()의 결과
            loto_results: PerturbationBasedXAI.leave_one_task_out_analysis()의 결과
            shap_results: SHAPBasedXAI.compute_global_importance()의 결과 (선택적)
            save_name: 저장 파일명
        """
        # LOTO 중요도 추출
        loto_importance = loto_results['task_importance']
        tasks = ['paragraph', 'word', 'ddk', 'mpt']

        loto_values = [loto_importance[task]['macro_accuracy_drop'] for task in tasks]

        # Gradient 중요도는 클래스별 평균 계산
        gradient_values = []
        for task in tasks:
            task_importances = []
            for class_name in gradient_results.keys():
                importance = gradient_results[class_name][task]['mean']
                task_importances.append(importance)
            gradient_values.append(np.mean(task_importances))

        # 정규화 (0-1 범위)
        loto_values = np.array(loto_values)
        gradient_values = np.array(gradient_values)

        loto_normalized = loto_values / loto_values.sum()
        gradient_normalized = gradient_values / gradient_values.sum()

        # SHAP이 있으면 추가
        if shap_results is not None:
            task_avg_importance = shap_results['task_avg_importance']
            shap_values = np.array([task_avg_importance[task] for task in tasks])
            shap_normalized = shap_values / shap_values.sum()
            has_shap = True
        else:
            has_shap = False

        # 시각화
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(tasks))

        if has_shap:
            width = 0.25
            bars1 = ax.bar(x - width, loto_normalized, width,
                          label='LOTO (Perturbation)',
                          color='#FF6B6B', alpha=0.7, edgecolor='black')
            bars2 = ax.bar(x, gradient_normalized, width,
                          label='Integrated Gradients',
                          color='#4ECDC4', alpha=0.7, edgecolor='black')
            bars3 = ax.bar(x + width, shap_normalized, width,
                          label='SHAP',
                          color='#FFA07A', alpha=0.7, edgecolor='black')
            all_bars = [bars1, bars2, bars3]
            title = 'Task Importance: LOTO vs Integrated Gradients vs SHAP'
        else:
            width = 0.35
            bars1 = ax.bar(x - width/2, loto_normalized, width,
                          label='LOTO (Perturbation)',
                          color='#FF6B6B', alpha=0.7, edgecolor='black')
            bars2 = ax.bar(x + width/2, gradient_normalized, width,
                          label='Integrated Gradients',
                          color='#4ECDC4', alpha=0.7, edgecolor='black')
            all_bars = [bars1, bars2]
            title = 'Task Importance: LOTO vs Integrated Gradients'

        ax.set_ylabel('Normalized Importance', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        # 값 표시
        for bars in all_bars:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 태스크 중요도 비교 시각화 저장: {save_path}")

    def plot_class_specific_task_importance(
        self,
        gradient_results: Dict,
        save_name: str = 'class_specific_importance.png'
    ):
        """
        클래스별 태스크 중요도 시각화

        Args:
            gradient_results: GradientBasedXAI.compute_global_importance()의 결과
            save_name: 저장 파일명
        """
        tasks = ['paragraph', 'word', 'ddk', 'mpt']
        classes = list(gradient_results.keys())

        # 클래스별 태스크 중요도 추출
        data = []
        for class_name in classes:
            class_importances = [
                gradient_results[class_name][task]['mean']
                for task in tasks
            ]
            data.append(class_importances)

        data = np.array(data)  # (n_classes, n_tasks)

        # 시각화
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(tasks))
        width = 0.25

        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

        for i, class_name in enumerate(classes):
            offset = width * (i - 1)
            bars = ax.bar(x + offset, data[i], width,
                         label=class_name,
                         color=colors[i], alpha=0.7, edgecolor='black')

            # 값 표시
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=8)

        ax.set_ylabel('Relative Importance', fontsize=12)
        ax.set_title('Task Importance by Severity Class', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 클래스별 태스크 중요도 시각화 저장: {save_path}")

    def create_individual_report(
        self,
        speaker_id: str,
        attention_result: Dict,
        gradient_result: Dict,
        perturbation_result: Dict,
        save_name: Optional[str] = None
    ):
        """
        개별 환자에 대한 XAI 리포트 생성

        Args:
            speaker_id: 화자 ID
            attention_result: Attention 분석 결과
            gradient_result: Gradient 분석 결과
            perturbation_result: Perturbation 분석 결과
            save_name: 저장 파일명
        """
        if save_name is None:
            save_name = f'individual_report_{speaker_id}.png'

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

        # === 1. 예측 정보 ===
        ax1 = fig.add_subplot(gs[0, :])
        ax1.axis('off')

        pred_class = attention_result['prediction']['class']
        pred_probs = attention_result['prediction']['probabilities']
        severity_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']

        info_text = f"""
        Speaker ID: {speaker_id}
        Predicted Class: {severity_names[pred_class]}
        Confidence: {pred_probs[pred_class]:.4f}

        Prediction Probabilities:
        - NORMAL: {pred_probs[0]:.4f}
        - MILD-MODERATE: {pred_probs[1]:.4f}
        - SEVERE: {pred_probs[2]:.4f}
        """
        ax1.text(0.5, 0.5, info_text, ha='center', va='center',
                fontsize=12, family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # === 2. Integrated Gradients Task Importance ===
        ax2 = fig.add_subplot(gs[1, 0])
        tasks = ['paragraph', 'word', 'ddk', 'mpt']
        ig_importance = [
            gradient_result['task_attributions'][task]['relative_importance']
            for task in tasks
        ]
        colors = [self.task_colors[task] for task in tasks]

        ax2.bar(tasks, ig_importance, color=colors, alpha=0.7, edgecolor='black')
        ax2.set_ylabel('Relative Importance', fontsize=11)
        ax2.set_title('Task Importance (Integrated Gradients)', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)

        for i, (task, val) in enumerate(zip(tasks, ig_importance)):
            ax2.text(i, val, f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        # === 3. Task Removal Impact (Perturbation) ===
        ax3 = fig.add_subplot(gs[1, 1])
        baseline_prob = perturbation_result['baseline']['probabilities'][pred_class]
        removal_probs = [
            perturbation_result['task_removal'][task]['probabilities'][pred_class]
            for task in tasks
        ]
        prob_changes = [baseline_prob - p for p in removal_probs]

        ax3.bar(tasks, prob_changes, color=colors, alpha=0.7, edgecolor='black')
        ax3.set_ylabel('Probability Drop', fontsize=11)
        ax3.set_title('Impact of Task Removal on Prediction', fontsize=12, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)

        for i, (task, val) in enumerate(zip(tasks, prob_changes)):
            ax3.text(i, val, f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        # === 4. DDK Attention Weights ===
        ax4 = fig.add_subplot(gs[2, 0])
        ddk_weights = attention_result['attention_weights']['ddk']
        ddk_labels = ['peo', 'teo', 'keo', 'peo-teo-keo']

        ax4.bar(ddk_labels, ddk_weights, color='#45B7D1', alpha=0.7, edgecolor='black')
        ax4.set_ylabel('Attention Weight', fontsize=11)
        ax4.set_title('DDK Sub-task Attention', fontsize=12, fontweight='bold')
        ax4.grid(axis='y', alpha=0.3)

        for i, val in enumerate(ddk_weights):
            ax4.text(i, val, f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        # === 5. MPT Attention Weights ===
        ax5 = fig.add_subplot(gs[2, 1])
        mpt_weights = attention_result['attention_weights']['mpt']
        mpt_labels = ['a', 'i', 'u']

        ax5.bar(mpt_labels, mpt_weights, color='#FFA07A', alpha=0.7, edgecolor='black')
        ax5.set_ylabel('Attention Weight', fontsize=11)
        ax5.set_title('MPT Sub-task Attention', fontsize=12, fontweight='bold')
        ax5.grid(axis='y', alpha=0.3)

        for i, val in enumerate(mpt_weights):
            ax5.text(i, val, f'{val:.3f}', ha='center', va='bottom', fontsize=9)

        plt.suptitle(f'XAI Report: {speaker_id}', fontsize=16, fontweight='bold')

        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 개별 리포트 저장: {save_path}")

    # ========================================
    # Contrastive Analysis 시각화 메서드들
    # ========================================

    def plot_counterfactual_path(
        self,
        cf_result: Dict,
        save_name: str = 'counterfactual_path.png'
    ):
        """
        Counterfactual 생성 경로 시각화

        Args:
            cf_result: ContrastiveXAI.generate_counterfactuals()의 결과
            save_name: 저장 파일명
        """
        if not cf_result['success']:
            print(f"⚠️  Counterfactual 생성 실패로 시각화 건너뜀")
            return

        history = cf_result['optimization_history']
        severity_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # === 1. Target Probability 변화 ===
        ax = axes[0, 0]
        iterations = [h['iteration'] for h in history]
        target_probs = [h['target_prob'] for h in history]

        ax.plot(iterations, target_probs, linewidth=2, color='#FF6B6B', marker='o', markersize=3)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Decision Threshold')
        ax.set_xlabel('Iteration', fontsize=11)
        ax.set_ylabel('Target Class Probability', fontsize=11)
        ax.set_title('Target Probability over Optimization', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()

        # === 2. Distance 변화 ===
        ax = axes[0, 1]
        distances = [h['distance'] for h in history]

        ax.plot(iterations, distances, linewidth=2, color='#4ECDC4', marker='s', markersize=3)
        ax.set_xlabel('Iteration', fontsize=11)
        ax.set_ylabel('L2 Distance from Original', fontsize=11)
        ax.set_title('Embedding Distance over Optimization', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)

        # === 3. Task별 변경량 ===
        ax = axes[1, 0]
        tasks = list(cf_result['task_changes'].keys())
        relative_changes = [cf_result['task_changes'][task]['relative_change'] for task in tasks]
        colors = [self.task_colors[task] for task in tasks]

        bars = ax.bar(tasks, relative_changes, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Relative Change (%)', fontsize=11)
        ax.set_title('Task Embedding Changes', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)

        # === 4. 확률 분포 비교 ===
        ax = axes[1, 1]
        x = np.arange(3)
        width = 0.35

        original_probs = cf_result['original_probs']
        final_probs = cf_result['final_probs']

        bars1 = ax.bar(x - width/2, original_probs, width, label='Original',
                      color='#FF6B6B', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, final_probs, width, label='Counterfactual',
                      color='#4ECDC4', alpha=0.7, edgecolor='black')

        ax.set_ylabel('Probability', fontsize=11)
        ax.set_title('Prediction Probability Comparison', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(severity_names, rotation=30, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        # 값 표시
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=8)

        # 전체 제목
        orig_class = severity_names[cf_result['original_prediction']]
        target_class = severity_names[cf_result['target_class']]
        final_class = severity_names[cf_result['final_prediction']]

        plt.suptitle(
            f'Counterfactual Path: {orig_class} → {target_class} (Result: {final_class})',
            fontsize=14, fontweight='bold'
        )

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Counterfactual 경로 시각화 저장: {save_path}")

    def plot_class_discrimination_heatmap(
        self,
        discrimination_result: Dict,
        save_name: str = 'class_discrimination_heatmap.png'
    ):
        """
        클래스 간 차별화 요인 히트맵

        Args:
            discrimination_result: ContrastiveXAI.analyze_class_discrimination()의 결과
            save_name: 저장 파일명
        """
        discrimination_analysis = discrimination_result['discrimination_analysis']

        # 클래스 쌍
        pairs = list(discrimination_analysis.keys())
        tasks = ['paragraph', 'word', 'ddk', 'mpt']

        # 데이터 행렬 구성
        data = []
        for pair in pairs:
            scores = [discrimination_analysis[pair]['task_scores'][task] for task in tasks]
            data.append(scores)

        data = np.array(data)

        # 시각화
        fig, ax = plt.subplots(figsize=(10, 6))

        sns.heatmap(
            data,
            annot=True,
            fmt='.3f',
            cmap='YlOrRd',
            cbar_kws={'label': 'Discrimination Score'},
            xticklabels=tasks,
            yticklabels=pairs,
            ax=ax,
            linewidths=0.5,
            linecolor='gray'
        )

        ax.set_title('Class Discrimination: Task Importance by Class Pair',
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Task', fontsize=12)
        ax.set_ylabel('Class Pair', fontsize=12)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 클래스 차별화 히트맵 저장: {save_path}")

    def plot_misclassification_analysis(
        self,
        misclass_result: Dict,
        save_name: str = 'misclassification_analysis.png'
    ):
        """
        오분류 패턴 분석 시각화

        Args:
            misclass_result: ContrastiveXAI.analyze_misclassification_patterns()의 결과
            save_name: 저장 파일명
        """
        confusion_matrix = np.array(misclass_result['confusion_matrix'])
        misclass_patterns = misclass_result['misclassification_patterns']

        severity_names = ['NORMAL', 'MILD', 'SEVERE']

        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

        # === 1. Confusion Matrix ===
        ax1 = fig.add_subplot(gs[0, 0])
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=severity_names,
            yticklabels=severity_names,
            ax=ax1,
            cbar_kws={'label': 'Count'}
        )
        ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted', fontsize=12)
        ax1.set_ylabel('True', fontsize=12)

        # === 2. 오분류 타입별 샘플 수 ===
        ax2 = fig.add_subplot(gs[0, 1])
        pattern_names = list(misclass_patterns.keys())
        pattern_counts = [misclass_patterns[p]['num_samples'] for p in pattern_names]

        bars = ax2.barh(pattern_names, pattern_counts, color='#FF6B6B', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Number of Samples', fontsize=11)
        ax2.set_title('Misclassification Types', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)

        for bar in bars:
            width = bar.get_width()
            ax2.text(width, bar.get_y() + bar.get_height()/2.,
                    f'{int(width)}',
                    ha='left', va='center', fontsize=9)

        # === 3. 오분류 타입별 평균 Attention (상위 3개) ===
        if len(pattern_names) > 0:
            ax3 = fig.add_subplot(gs[1, :])

            # 샘플이 많은 상위 3개 패턴
            top_patterns = sorted(
                misclass_patterns.items(),
                key=lambda x: x[1]['num_samples'],
                reverse=True
            )[:3]

            tasks = ['paragraph', 'word', 'ddk', 'mpt']
            x = np.arange(len(tasks))
            width = 0.25

            colors_pattern = ['#FF6B6B', '#4ECDC4', '#45B7D1']

            for i, (pattern_name, pattern_data) in enumerate(top_patterns):
                avg_attn = [pattern_data['avg_task_attention'][task] for task in tasks]
                offset = width * (i - 1)

                bars = ax3.bar(x + offset, avg_attn, width,
                             label=pattern_name,
                             color=colors_pattern[i], alpha=0.7, edgecolor='black')

            ax3.set_ylabel('Average Attention Weight', fontsize=11)
            ax3.set_title('Task Attention Patterns in Top Misclassification Types',
                         fontsize=12, fontweight='bold')
            ax3.set_xticks(x)
            ax3.set_xticklabels(tasks)
            ax3.legend(fontsize=10)
            ax3.grid(axis='y', alpha=0.3)

        plt.suptitle('Misclassification Pattern Analysis', fontsize=16, fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 오분류 분석 시각화 저장: {save_path}")

    def plot_decision_boundary_sensitivity(
        self,
        boundary_result: Dict,
        save_name: str = 'decision_boundary_sensitivity.png'
    ):
        """
        결정 경계 민감도 시각화

        Args:
            boundary_result: ContrastiveXAI.analyze_decision_boundary()의 결과
            save_name: 저장 파일명
        """
        task_sensitivity = boundary_result['task_sensitivity']
        tasks = list(task_sensitivity.keys())
        severity_names = ['NORMAL', 'MILD', 'SEVERE']

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # === 1. Radar Chart: Sensitivity Scores ===
        ax = axes[0, 0]
        ax = plt.subplot(2, 2, 1, projection='polar')

        angles = np.linspace(0, 2 * np.pi, len(tasks), endpoint=False).tolist()
        angles += angles[:1]  # Close the plot

        sensitivity_scores = [task_sensitivity[task]['sensitivity_score'] for task in tasks]
        sensitivity_scores += sensitivity_scores[:1]

        ax.plot(angles, sensitivity_scores, 'o-', linewidth=2, color='#FF6B6B')
        ax.fill(angles, sensitivity_scores, alpha=0.25, color='#FF6B6B')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(tasks)
        ax.set_title('Task Sensitivity Radar', fontsize=12, fontweight='bold', pad=20)
        ax.grid(True)

        # === 2. 태스크별 Decision Change 횟수 ===
        ax = axes[0, 1]
        num_changes = [task_sensitivity[task]['num_decision_changes'] for task in tasks]
        colors = [self.task_colors[task] for task in tasks]

        bars = ax.bar(tasks, num_changes, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Number of Decision Changes', fontsize=11)
        ax.set_title('Decision Boundary Crossings', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=9)

        # === 3. 확률 변화 곡선 (가장 민감한 태스크) ===
        most_sensitive_task = max(
            task_sensitivity.items(),
            key=lambda x: x[1]['sensitivity_score']
        )[0]

        ax = axes[1, 0]
        scales = task_sensitivity[most_sensitive_task]['scales']
        probs_history = task_sensitivity[most_sensitive_task]['probs_history']

        for class_idx in range(3):
            probs_class = [p[class_idx] for p in probs_history]
            ax.plot(scales, probs_class, linewidth=2, marker='o',
                   label=severity_names[class_idx], markersize=3)

        ax.set_xlabel('Embedding Scale Factor', fontsize=11)
        ax.set_ylabel('Class Probability', fontsize=11)
        ax.set_title(f'Probability Curves: {most_sensitive_task} (Most Sensitive)',
                    fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        ax.axvline(x=1.0, color='red', linestyle='--', alpha=0.5, label='Original')

        # === 4. 예측 변화 (가장 민감한 태스크) ===
        ax = axes[1, 1]
        predictions = task_sensitivity[most_sensitive_task]['predictions_history']

        # 예측을 색상으로 표현
        colors_pred = ['#90EE90', '#FFD700', '#FF6347']  # NORMAL, MILD, SEVERE
        prediction_colors = [colors_pred[p] for p in predictions]

        ax.scatter(scales, predictions, c=prediction_colors, s=50, alpha=0.7, edgecolors='black')
        ax.set_xlabel('Embedding Scale Factor', fontsize=11)
        ax.set_ylabel('Predicted Class', fontsize=11)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(severity_names)
        ax.set_title(f'Prediction Changes: {most_sensitive_task}', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.axvline(x=1.0, color='red', linestyle='--', alpha=0.5, label='Original')

        plt.suptitle('Decision Boundary Sensitivity Analysis', fontsize=16, fontweight='bold')

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 결정 경계 민감도 시각화 저장: {save_path}")

    def plot_prototype_comparison(
        self,
        prototype_result: Dict,
        save_name: str = 'prototype_comparison.png'
    ):
        """
        프로토타입 비교 시각화

        Args:
            prototype_result: ContrastiveXAI.compare_to_prototypes()의 결과
            save_name: 저장 파일명
        """
        class_distances = prototype_result['class_distances']
        severity_names = ['NORMAL', 'MILD-MODERATE', 'SEVERE']

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # === 1. 클래스별 Centroid 거리 ===
        ax = axes[0]
        classes = severity_names
        distances = [class_distances.get(c, 0) for c in classes]
        colors = ['#90EE90', '#FFD700', '#FF6347']

        bars = ax.bar(classes, distances, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Distance to Class Centroid', fontsize=11)
        ax.set_title('Distance to Each Class Prototype', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # 가장 가까운 클래스 하이라이트
        nearest_class = prototype_result['nearest_class']
        for i, (bar, c) in enumerate(zip(bars, classes)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=9)

            if c == nearest_class:
                bar.set_edgecolor('red')
                bar.set_linewidth(3)

        # === 2. 각 클래스의 가장 가까운 샘플들 ===
        ax = axes[1]
        ax.axis('off')

        info_text = "Nearest Samples per Class:\n\n"
        for class_name in severity_names:
            key = f"{class_name}_nearest_samples"
            if key in class_distances:
                nearest_samples = class_distances[key]
                info_text += f"{class_name}:\n"
                for i, sample in enumerate(nearest_samples[:3], 1):
                    info_text += f"  {i}. {sample['speaker_id']} (dist: {sample['distance']:.3f})\n"
                info_text += "\n"

        ax.text(0.1, 0.9, info_text, ha='left', va='top',
               fontsize=10, family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
               transform=ax.transAxes)

        plt.suptitle(
            f'Prototype Comparison (Nearest: {nearest_class})',
            fontsize=14, fontweight='bold'
        )

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 프로토타입 비교 시각화 저장: {save_path}")

    def plot_gradient_weighting(
        self,
        gradient_results: Dict,
        save_name: str = 'gradient_weighting.png'
    ):
        """
        Gradient Weighting 결과 시각화

        Args:
            gradient_results: GradientTaskWeighting.compute_global_importance()의 결과
            save_name: 저장 파일명
        """
        class_specific = gradient_results['class_specific_importance']
        task_avg_importance = gradient_results['task_avg_importance']

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # === 1. 전체 평균 태스크 중요도 ===
        ax = axes[0]
        tasks = list(task_avg_importance.keys())
        importances = [task_avg_importance[task] for task in tasks]

        colors = [self.task_colors[task] for task in tasks]

        bars = ax.barh(tasks, importances, color=colors, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Gradient Norm (Importance)', fontsize=12)
        ax.set_title('Overall Task Importance (Gradient Weighting)', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        # 값 표시
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{width:.4f}',
                   ha='left', va='center', fontsize=10)

        # === 2. 클래스별 태스크 중요도 ===
        ax = axes[1]

        class_names = list(class_specific.keys())
        n_classes = len(class_names)
        x = np.arange(len(tasks))
        width = 0.8 / n_classes

        for i, class_name in enumerate(class_names):
            class_importances = [
                class_specific[class_name][task]['mean']
                for task in tasks
            ]

            offset = (i - n_classes/2 + 0.5) * width
            ax.bar(x + offset, class_importances, width,
                  label=class_name, alpha=0.8)

        ax.set_xlabel('Task', fontsize=12)
        ax.set_ylabel('Gradient Norm', fontsize=12)
        ax.set_title('Class-Specific Task Importance (Gradient)', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Gradient Weighting 시각화 저장: {save_path}")

    def plot_task_contribution_waterfall(
        self,
        contribution_result: Dict,
        class_names: Optional[List[str]] = None,
        save_name: str = 'task_contribution_waterfall.png'
    ):
        """
        Task Contribution waterfall 차트

        Args:
            contribution_result: TaskContributionAnalysis.compute_task_contributions()의 결과
            class_names: 클래스 이름 리스트
            save_name: 저장 파일명
        """
        predicted_class = contribution_result['predicted_class']
        task_contributions = contribution_result['task_contributions']
        full_probs = contribution_result['full_probabilities']

        if class_names is None:
            class_names = [f"Class_{i}" for i in range(len(full_probs))]

        # 기여도 정렬
        tasks_sorted = sorted(
            task_contributions.items(),
            key=lambda x: abs(x[1]['predicted_class_shift']),
            reverse=True
        )

        fig, ax = plt.subplots(figsize=(12, 6))

        # Waterfall 데이터
        task_names_sorted = [task for task, _ in tasks_sorted]
        contributions_sorted = [cont['predicted_class_shift'] for _, cont in tasks_sorted]

        # 누적 기여도
        cumulative = 0
        positions = range(len(task_names_sorted))

        colors = []
        for contrib in contributions_sorted:
            if contrib > 0:
                colors.append('green')
            else:
                colors.append('red')

        bars = ax.bar(positions, contributions_sorted, color=colors, alpha=0.7, edgecolor='black')

        # 값 표시
        for i, (bar, contrib) in enumerate(zip(bars, contributions_sorted)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{contrib:+.3f}',
                   ha='center', va='bottom' if contrib > 0 else 'top',
                   fontsize=9)

        ax.set_xticks(positions)
        ax.set_xticklabels(task_names_sorted, rotation=0)
        ax.set_ylabel('Probability Contribution', fontsize=12)
        ax.set_title(
            f'Task Contribution - Predicted: {class_names[predicted_class]} ({full_probs[predicted_class]:.2%})',
            fontsize=12, fontweight='bold'
        )
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Task Contribution waterfall 저장: {save_path}")

    def plot_ensemble_importance(
        self,
        ensemble_result: Dict,
        save_name: str = 'ensemble_importance.png'
    ):
        """
        Ensemble 중요도 시각화 (여러 방법 비교)

        Args:
            ensemble_result: EnsembleTaskImportance.combine_importance_scores()의 결과
            save_name: 저장 파일명
        """
        ensemble_scores = ensemble_result['ensemble_importance']
        method_importances = ensemble_result['method_importances']
        agreement_score = ensemble_result['confidence_score']

        tasks = list(ensemble_scores.keys())

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # === 1. 방법별 비교 ===
        ax = axes[0]

        x = np.arange(len(tasks))
        n_methods = len(method_importances)
        width = 0.8 / (n_methods + 1)

        method_colors = {
            'loto': '#FF6B6B',
            'integrated_gradients': '#4ECDC4',
            'gradient_weighting': '#45B7D1',
            'task_contribution': '#FFA07A'
        }

        for i, (method_name, importances) in enumerate(method_importances.items()):
            method_values = [importances[task] for task in tasks]
            offset = (i - n_methods/2 + 0.5) * width

            ax.bar(x + offset, method_values, width,
                  label=method_name.replace('_', ' ').title(),
                  color=method_colors.get(method_name, '#999999'),
                  alpha=0.7, edgecolor='black')

        # Ensemble (굵은 선)
        ensemble_values = [ensemble_scores[task] for task in tasks]
        ax.plot(x, ensemble_values, 'ko-', linewidth=3, markersize=8,
               label='Ensemble', zorder=10)

        ax.set_xlabel('Task', fontsize=12)
        ax.set_ylabel('Normalized Importance', fontsize=12)
        ax.set_title('Task Importance - Method Comparison', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)

        # === 2. Ensemble 중요도 + 신뢰도 ===
        ax = axes[1]

        ensemble_values = [ensemble_scores[task] for task in tasks]
        colors_ensemble = [self.task_colors[task] for task in tasks]

        bars = ax.barh(tasks, ensemble_values, color=colors_ensemble, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Ensemble Importance Score', fontsize=12)
        ax.set_title(f'Ensemble Task Importance (Confidence: {agreement_score:.2%})',
                    fontsize=13, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        # 값 표시
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{width:.3f}',
                   ha='left', va='center', fontsize=10)

        # 신뢰도 표시
        confidence_text = f"Method Agreement: {agreement_score:.1%}\n"
        if agreement_score >= 0.9:
            confidence_text += "신뢰도: 매우 높음"
            conf_color = 'green'
        elif agreement_score >= 0.7:
            confidence_text += "신뢰도: 높음"
            conf_color = 'blue'
        else:
            confidence_text += "신뢰도: 중간"
            conf_color = 'orange'

        ax.text(0.02, 0.98, confidence_text,
               transform=ax.transAxes,
               fontsize=10,
               verticalalignment='top',
               bbox=dict(boxstyle='round,pad=0.5', facecolor=conf_color, alpha=0.3))

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Ensemble importance 시각화 저장: {save_path}")

    def plot_method_agreement_heatmap(
        self,
        ensemble_result: Dict,
        save_name: str = 'method_agreement_heatmap.png'
    ):
        """
        방법 간 일치도 히트맵

        Args:
            ensemble_result: EnsembleTaskImportance.combine_importance_scores()의 결과
            save_name: 저장 파일명
        """
        agreement_analysis = ensemble_result['agreement_analysis']
        correlations = agreement_analysis['correlations']
        methods_used = agreement_analysis['methods_used']

        n_methods = len(methods_used)

        # 상관계수 행렬 생성
        corr_matrix = np.ones((n_methods, n_methods))

        for i, method1 in enumerate(methods_used):
            for j, method2 in enumerate(methods_used):
                if i != j:
                    pair_key = f"{min(method1, method2)}_vs_{max(method1, method2)}"
                    if pair_key in correlations:
                        corr_matrix[i, j] = correlations[pair_key]['spearman_r']

        # 시각화
        fig, ax = plt.subplots(figsize=(10, 8))

        im = ax.imshow(corr_matrix, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')

        # 축 설정
        method_labels = [m.replace('_', ' ').title() for m in methods_used]
        ax.set_xticks(range(n_methods))
        ax.set_yticks(range(n_methods))
        ax.set_xticklabels(method_labels, rotation=45, ha='right')
        ax.set_yticklabels(method_labels)

        # 값 표시
        for i in range(n_methods):
            for j in range(n_methods):
                text = ax.text(j, i, f'{corr_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=11)

        ax.set_title('Method Agreement (Spearman Correlation)', fontsize=14, fontweight='bold')

        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation', fontsize=11)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 방법 간 일치도 히트맵 저장: {save_path}")

    def plot_task_contribution_global(
        self,
        contribution_importance: Dict,
        save_name: str = 'task_contribution_global.png'
    ):
        """
        글로벌 Task Contribution 시각화 (클래스별 평균 기여도)

        Args:
            contribution_importance: TaskContributionAnalysis.compute_global_importance()의 결과
            save_name: 저장 파일명
        """
        class_specific = contribution_importance['class_specific_importance']
        task_avg_importance = contribution_importance['task_avg_importance']
        task_ranking = contribution_importance['task_ranking']

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # === 1. 전체 평균 태스크 기여도 ===
        ax = axes[0]
        tasks = [task for task, _ in task_ranking]
        importances = [importance for _, importance in task_ranking]

        colors = [self.task_colors[task] for task in tasks]

        bars = ax.barh(tasks, importances, color=colors, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Average Contribution Score', fontsize=12)
        ax.set_title('Overall Task Contribution (All Classes)', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)

        # 값 표시
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{width:.4f}',
                   ha='left', va='center', fontsize=10)

        # === 2. 클래스별 태스크 기여도 ===
        ax = axes[1]

        class_names = list(class_specific.keys())
        tasks_all = ['paragraph', 'word', 'ddk', 'mpt']
        n_classes = len(class_names)
        x = np.arange(len(tasks_all))
        width = 0.8 / n_classes

        class_colors = ['#90EE90', '#FFD700', '#FF6347']

        for i, class_name in enumerate(class_names):
            class_importances = [
                class_specific[class_name][task]['mean']
                for task in tasks_all
            ]

            offset = (i - n_classes/2 + 0.5) * width
            ax.bar(x + offset, class_importances, width,
                  label=class_name, color=class_colors[i % len(class_colors)], alpha=0.8)

        ax.set_xlabel('Task', fontsize=12)
        ax.set_ylabel('Average Contribution Score', fontsize=12)
        ax.set_title('Class-Specific Task Contribution', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks_all)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 글로벌 Task Contribution 시각화 저장: {save_path}")

    def plot_class_specific_task_contribution(
        self,
        contribution_importance: Dict,
        save_name: str = 'class_specific_task_contribution.png'
    ):
        """
        클래스별 Task Contribution 상세 비교

        Args:
            contribution_importance: TaskContributionAnalysis.compute_global_importance()의 결과
            save_name: 저장 파일명
        """
        class_specific = contribution_importance['class_specific_importance']
        tasks = ['paragraph', 'word', 'ddk', 'mpt']
        class_names = list(class_specific.keys())

        # 클래스별 태스크 중요도 추출
        data = []
        std_data = []
        for class_name in class_names:
            class_importances = [
                class_specific[class_name][task]['mean']
                for task in tasks
            ]
            class_stds = [
                class_specific[class_name][task]['std']
                for task in tasks
            ]
            data.append(class_importances)
            std_data.append(class_stds)

        data = np.array(data)  # (n_classes, n_tasks)
        std_data = np.array(std_data)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        class_colors = ['#90EE90', '#FFD700', '#FF6347']

        # === 각 클래스별 막대 그래프 ===
        for i, (class_name, ax) in enumerate(zip(class_names, axes)):
            colors_task = [self.task_colors[task] for task in tasks]

            bars = ax.bar(tasks, data[i], yerr=std_data[i],
                         color=colors_task, alpha=0.7, edgecolor='black',
                         capsize=5, error_kw={'linewidth': 2})

            ax.set_ylabel('Contribution Score', fontsize=11)
            ax.set_title(f'{class_name}', fontsize=12, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)

            # 값 표시
            for j, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + std_data[i][j],
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)

        plt.suptitle('Task Contribution by Severity Class (with Std Dev)',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ 클래스별 Task Contribution 상세 비교 저장: {save_path}")
