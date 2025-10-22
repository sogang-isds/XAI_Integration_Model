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
        save_name: str = 'task_importance_comparison.png'
    ):
        """
        Gradient 기반 중요도와 LOTO 중요도 비교 시각화

        Args:
            gradient_results: GradientBasedXAI.compute_global_importance()의 결과
            loto_results: PerturbationBasedXAI.leave_one_task_out_analysis()의 결과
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

        # 시각화
        fig, ax = plt.subplots(figsize=(10, 6))

        x = np.arange(len(tasks))
        width = 0.35

        bars1 = ax.bar(x - width/2, loto_normalized, width,
                      label='LOTO (Perturbation)',
                      color='#FF6B6B', alpha=0.7, edgecolor='black')
        bars2 = ax.bar(x + width/2, gradient_normalized, width,
                      label='Integrated Gradients',
                      color='#4ECDC4', alpha=0.7, edgecolor='black')

        ax.set_ylabel('Normalized Importance', fontsize=12)
        ax.set_title('Task Importance: LOTO vs Integrated Gradients', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        # 값 표시
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9)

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
