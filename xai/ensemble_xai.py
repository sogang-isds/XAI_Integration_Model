"""
Ensemble Task Importance XAI

여러 XAI 기법의 결과를 통합하여 강건한 태스크 중요도 도출
재현 가능하고 신뢰도 높은 분석
"""

import numpy as np
from typing import Dict, List, Optional
from scipy.stats import spearmanr, kendalltau


class EnsembleTaskImportance:
    """
    앙상블 태스크 중요도 분석 클래스

    여러 XAI 기법의 결과를 통합하여 robust한 중요도 계산
    - 재현성: 100% (deterministic ensemble)
    - 신뢰도: 방법 간 일치도로 confidence 측정
    - 강건성: 단일 방법의 편향 제거
    """

    def __init__(self):
        """
        Args:
            None (stateless aggregator)
        """
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']

    def combine_importance_scores(
        self,
        loto_importance: Dict,
        ig_importance: Dict,
        gradient_importance: Optional[Dict] = None,
        contribution_importance: Optional[Dict] = None,
        weights: Optional[Dict[str, float]] = None
    ) -> Dict:
        """
        여러 XAI 기법의 중요도를 결합

        Args:
            loto_importance: LOTO 분석 결과 (task_importance)
            ig_importance: Integrated Gradients 결과 (global_importance)
            gradient_importance: Gradient Weighting 결과 (optional)
            contribution_importance: Task Contribution 결과 (optional)
            weights: 각 방법의 가중치 (None이면 균등)

        Returns:
            앙상블 중요도 및 일치도 분석
        """
        # 각 방법의 중요도 추출 및 정규화
        methods = {}

        # LOTO: macro_accuracy_drop 사용
        if loto_importance:
            loto_scores = {
                task: loto_importance[task]['macro_accuracy_drop']
                for task in self.task_names
            }
            methods['loto'] = self._normalize_scores(loto_scores)

        # Integrated Gradients: 클래스별 평균
        if ig_importance:
            ig_scores = {}
            for task in self.task_names:
                task_scores = []
                for class_name in ig_importance.keys():
                    task_scores.append(ig_importance[class_name][task]['mean'])
                ig_scores[task] = np.mean(task_scores)
            methods['integrated_gradients'] = self._normalize_scores(ig_scores)

        # Gradient Weighting
        if gradient_importance:
            grad_scores = {
                task: gradient_importance[task]
                for task in self.task_names
            }
            methods['gradient_weighting'] = self._normalize_scores(grad_scores)

        # Task Contribution
        if contribution_importance:
            contrib_scores = {
                task: contribution_importance[task]
                for task in self.task_names
            }
            methods['task_contribution'] = self._normalize_scores(contrib_scores)

        # 기본 가중치 (모든 방법 균등)
        if weights is None:
            n_methods = len(methods)
            weights = {method: 1.0 / n_methods for method in methods.keys()}

        # 가중 평균
        ensemble_scores = {task: 0.0 for task in self.task_names}
        for method_name, normalized_scores in methods.items():
            weight = weights.get(method_name, 0.0)
            for task in self.task_names:
                ensemble_scores[task] += weight * normalized_scores[task]

        # 중요도 랭킹
        ensemble_ranking = sorted(
            ensemble_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # 방법 간 일치도 분석
        agreement_analysis = self._analyze_agreement(methods)

        result = {
            'ensemble_importance': ensemble_scores,
            'ensemble_ranking': ensemble_ranking,
            'method_importances': methods,
            'agreement_analysis': agreement_analysis,
            'confidence_score': agreement_analysis['average_correlation'],
            'weights_used': weights
        }

        return result

    def _normalize_scores(self, scores: Dict) -> Dict:
        """
        중요도 점수를 0-1 범위로 정규화 (합=1.0)
        """
        total = sum(scores.values())
        if total == 0:
            return {task: 0.0 for task in scores.keys()}

        return {task: score / total for task, score in scores.items()}

    def _analyze_agreement(self, methods: Dict[str, Dict]) -> Dict:
        """
        방법 간 일치도 분석

        Returns:
            상관계수, 랭킹 일치도 등
        """
        method_names = list(methods.keys())
        n_methods = len(method_names)

        if n_methods < 2:
            return {
                'correlations': {},
                'average_correlation': 1.0,
                'rank_agreement': 1.0
            }

        # 각 방법의 중요도를 벡터로 변환
        importance_vectors = {}
        for method_name in method_names:
            importance_vectors[method_name] = np.array([
                methods[method_name][task] for task in self.task_names
            ])

        # Pairwise 상관계수 계산
        correlations = {}
        all_correlations = []

        for i, method1 in enumerate(method_names):
            for j, method2 in enumerate(method_names):
                if i < j:
                    vec1 = importance_vectors[method1]
                    vec2 = importance_vectors[method2]

                    # Spearman correlation (랭킹 기반)
                    corr, p_value = spearmanr(vec1, vec2)

                    pair_key = f"{method1}_vs_{method2}"
                    correlations[pair_key] = {
                        'spearman_r': float(corr),
                        'p_value': float(p_value)
                    }
                    all_correlations.append(corr)

        # 평균 상관계수 = 일치도
        average_correlation = np.mean(all_correlations) if all_correlations else 1.0

        # 랭킹 일치도 (Kendall's Tau)
        rank_agreements = []
        for i, method1 in enumerate(method_names):
            for j, method2 in enumerate(method_names):
                if i < j:
                    vec1 = importance_vectors[method1]
                    vec2 = importance_vectors[method2]
                    tau, _ = kendalltau(vec1, vec2)
                    rank_agreements.append(tau)

        rank_agreement = np.mean(rank_agreements) if rank_agreements else 1.0

        result = {
            'correlations': correlations,
            'average_correlation': float(average_correlation),
            'rank_agreement': float(rank_agreement),
            'n_methods': n_methods,
            'methods_used': method_names
        }

        return result

    def get_confidence_level(self, agreement_score: float) -> str:
        """
        일치도 점수를 신뢰도 레벨로 변환

        Args:
            agreement_score: 평균 상관계수 (0~1)

        Returns:
            신뢰도 레벨 문자열
        """
        if agreement_score >= 0.9:
            return "매우 높음 (Very High)"
        elif agreement_score >= 0.7:
            return "높음 (High)"
        elif agreement_score >= 0.5:
            return "중간 (Medium)"
        elif agreement_score >= 0.3:
            return "낮음 (Low)"
        else:
            return "매우 낮음 (Very Low)"

    def identify_outlier_methods(
        self,
        agreement_analysis: Dict,
        threshold: float = 0.5
    ) -> List[str]:
        """
        다른 방법들과 일치도가 낮은 outlier 방법 식별

        Args:
            agreement_analysis: 일치도 분석 결과
            threshold: outlier 판정 임계값

        Returns:
            Outlier 방법 리스트
        """
        correlations = agreement_analysis['correlations']
        methods_used = agreement_analysis['methods_used']

        # 각 방법의 평균 상관계수 계산
        method_avg_corr = {method: [] for method in methods_used}

        for pair_key, corr_data in correlations.items():
            method1, method2 = pair_key.split('_vs_')
            corr = corr_data['spearman_r']

            method_avg_corr[method1].append(corr)
            method_avg_corr[method2].append(corr)

        # 평균이 threshold 이하인 방법
        outliers = []
        for method, corrs in method_avg_corr.items():
            if corrs and np.mean(corrs) < threshold:
                outliers.append(method)

        return outliers
