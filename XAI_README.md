# XAI (Explainable AI) for Multi-Task Dysarthria Model

Multi-task 음성 분석 모델에서 각 태스크(Paragraph, Word, DDK, MPT)가 심각도 예측에 얼마나 기여하는지 설명하는 XAI 도구 모음입니다.

## 🎯 주요 기능

### **태스크 중요도 분석 (4가지 방법)**

모든 방법이 **100% 재현 가능** (완전히 결정적, no randomness)

#### 1. **Gradient Weighting** ⚡ 가장 빠름
- Loss gradient의 크기로 태스크 중요도 측정
- 속도: 초 단위 (실시간 분석 가능)
- 재현성: 100% (완전히 결정적)
- 용도: 빠른 screening, 실시간 진단 보조

#### 2. **Task Contribution** 💡 가장 직관적
- 각 태스크가 예측 확률에 기여하는 정도를 직접 측정
- 해석: "Paragraph로 SEVERE 확률 15%p 증가"
- 속도: 빠름 (10초 내외)
- 재현성: 100%
- 용도: 임상 설명, 환자 리포트

#### 3. **Integrated Gradients** 📐 가장 정밀
- Gradient 기반 태스크 임베딩 중요도 계산
- 이론적 기반: Axiomatic Attribution
- 속도: 중간 (1분 내외)
- 재현성: 100%
- 용도: 연구, 논문

#### 4. **LOTO (Leave-One-Task-Out)** 🎯 가장 직접적
- 태스크 제거 시 실제 성능 변화 측정
- 해석: "Paragraph 제거 시 정확도 8% 하락"
- 속도: 느림 (2분 내외)
- 재현성: 100%
- 용도: 모델 검증, Gold standard

### **Ensemble Analysis** 🔗
- 4가지 방법의 결과를 통합
- 방법 간 일치도로 신뢰도 측정
- 강건한(robust) 중요도 도출

### **기타 XAI 기법**

#### 5. **Attention-based XAI**
- 모델 내부 Attention Weights 활용
- 세그먼트/윈도우 레벨 중요도
- DDK/MPT 서브태스크별 기여도

#### 6. **Contrastive Analysis**
- Counterfactual Explanations
- Class Discrimination Analysis
- Misclassification Pattern Analysis
- Decision Boundary Analysis

---

## 📦 설치

필요한 패키지:
- PyTorch
- scikit-learn
- matplotlib
- seaborn
- numpy
- scipy

---

## 🚀 사용 방법

### 1. Global Analysis (전체 데이터셋 분석)

#### 빠른 분석 (Gradient Weighting)
```bash
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_gradient_weighting \
  --max_samples_task_analysis 100 \
  --output_dir xai_results
```

#### 포괄적 분석 (모든 방법)
```bash
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_loto \
  --run_gradient \
  --run_gradient_weighting \
  --run_task_contribution \
  --run_attention \
  --run_ensemble \
  --max_samples_gradient 100 \
  --max_samples_attention 200 \
  --max_samples_task_analysis 100 \
  --output_dir xai_results
```

#### 주요 파라미터:
- `--run_loto`: LOTO 분석
- `--run_gradient`: Integrated Gradients 분석
- `--run_gradient_weighting`: Gradient Weighting 분석 (빠름) ⚡
- `--run_task_contribution`: Task Contribution 분석 (직관적) 💡
- `--run_attention`: Attention 분석
- `--run_ensemble`: Ensemble 분석 (모든 방법 통합) 🔗
- `--max_samples_task_analysis`: Gradient Weighting 및 Task Contribution 샘플 수

---

### 2. Instance-level Analysis (개별 샘플 분석)

```bash
# 특정 화자 분석
source .venv/bin/activate && python xai_instance_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --speaker_id P12345 \
  --output_dir xai_results

# 무작위 5개 샘플 분석
source .venv/bin/activate && python xai_instance_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --num_random_samples 5 \
  --output_dir xai_results
```

---

## 📊 출력 결과

```
xai_results/global_analysis_YYYYMMDD_HHMMSS/
├── loto_results.png                      # LOTO 시각화
├── loto_results.json                     # LOTO 상세 결과
├── gradient_results.json                 # Integrated Gradients 결과
├── class_specific_importance.png         # 클래스별 태스크 중요도
├── gradient_weighting.png                # Gradient Weighting 시각화 ⚡
├── gradient_weighting_results.json       # Gradient Weighting 결과 ⚡
├── task_contribution_results.json        # Task Contribution 결과 💡
├── ensemble_importance.png               # Ensemble 중요도 시각화 🔗
├── method_agreement_heatmap.png          # 방법 간 일치도 히트맵 🔗
├── ensemble_results.json                 # Ensemble 결과 🔗
├── attention_heatmap.png                 # Attention 히트맵
├── task_importance_comparison.png        # XAI 기법 비교
└── xai_summary.json                      # 전체 요약
```

---

## 🆚 XAI 기법 비교

| 기법 | 속도 | 재현성 | 해석성 | 계산 비용 | 추천 용도 |
|------|------|--------|--------|-----------|----------|
| **Gradient Weighting** ⚡ | 초 단위 | ✅ 100% | ⭐⭐⭐⭐ | ⚡ 매우 낮음 | 실시간 분석, Screening |
| **Task Contribution** 💡 | 10초 | ✅ 100% | ⭐⭐⭐⭐⭐ | ⚡ 낮음 | 임상 설명, 환자 리포트 |
| **Integrated Gradients** 📐 | 1분 | ✅ 100% | ⭐⭐⭐⭐ | 🔥 중간 | 연구, 논문 |
| **LOTO** 🎯 | 2분 | ✅ 100% | ⭐⭐⭐⭐⭐ | 🔥🔥 높음 | 모델 검증, Gold standard |
| **Ensemble** 🔗 | 중간 | ✅ 100% | ⭐⭐⭐⭐⭐ | 🔥 중간 | 최종 결론, 신뢰도 높은 분석 |
| **Attention** 👁️ | 빠름 | ✅ 100% | ⭐⭐⭐⭐⭐ | ⚡ 낮음 | 세그먼트 레벨 분석 |
| **Contrastive** 🔍 | 중간 | ✅ 100% | ⭐⭐⭐⭐ | 🔥 중간 | 오분류 분석, 대조 설명 |

---

## 💡 방법 선택 가이드

### **시나리오별 추천**

#### 1. 빠른 탐색 및 실시간 분석
```bash
--run_gradient_weighting  # 초 단위, 즉시 결과
```

#### 2. 임상 설명 (의사/환자용)
```bash
--run_task_contribution   # "Paragraph로 확률 15% 증가"
```

#### 3. 연구 및 논문 작성
```bash
--run_loto --run_gradient --run_ensemble
# 3가지 방법 비교 + 통합 결과
```

#### 4. 모델 검증 및 디버깅
```bash
--run_loto --run_gradient_weighting
# 실제 성능 + 빠른 gradient 분석
```

#### 5. 완전한 분석 (모든 관점)
```bash
--run_loto --run_gradient --run_gradient_weighting \
--run_task_contribution --run_attention --run_ensemble
```

---

## 📖 결과 해석 방법

### **Gradient Weighting 해석**
```json
{
  "paragraph": {"gradient_norm": 2.345, "relative_importance": 0.35},
  "word":      {"gradient_norm": 1.234, "relative_importance": 0.25},
  ...
}
```
**의미:** Paragraph의 gradient가 크다 = 예측에 민감하게 반응 = 중요

---

### **Task Contribution 해석**
```json
{
  "paragraph": {
    "predicted_class_shift": 0.15,  # SEVERE 확률 +15%p
    "contribution_score": 0.15
  }
}
```
**의미:** Paragraph 태스크 덕분에 SEVERE 예측 확률이 15%p 증가

---

### **Ensemble 해석**
```json
{
  "ensemble_importance": {
    "paragraph": 0.32,
    "word": 0.28,
    ...
  },
  "confidence_score": 0.92  # 방법 간 일치도 92%
}
```
**의미:** 4가지 방법이 92% 일치 = 높은 신뢰도

---

## 🔧 트러블슈팅

### 문제 1: CUDA Out of Memory
```bash
# 배치 크기 줄이기
--batch_size 2

# 또는 CPU 사용
--device cpu
```

### 문제 2: Gradient Weighting 에러
**원인:** 모델이 eval 모드에서 gradient 계산 불가

**해결:** 자동으로 train 모드 전환됨 (코드에 구현됨)

---

## 📚 참고 자료

- **Gradient-based Attribution**: Sundararajan et al. (2017) "Axiomatic Attribution for Deep Networks"
- **Integrated Gradients**: Sundararajan et al. (2017)
- **Attention Mechanisms**: Vaswani et al. (2017) "Attention Is All You Need"
- **Perturbation-based XAI**: Zeiler & Fergus (2014)
- **Multi-task Learning XAI**: 2024 KDD, IJCAI 최신 연구

---

## 🎯 핵심 장점

### **완전한 재현성** ✅
- 모든 방법이 결정적 알고리즘
- Random sampling 없음
- 논문 작성에 최적

### **빠른 분석 속도** ⚡
- Gradient Weighting: 초 단위
- Task Contribution: 10초
- Ensemble: 3분 이내

### **임상 해석 용이** 🏥
- 확률 변화로 설명
- 직관적인 시각화
- 의료진이 이해하기 쉬움

### **다각적 검증** 🔗
- 4가지 방법 상호 보완
- 일치도로 신뢰도 측정
- Outlier 방법 자동 탐지

---

## 📋 체크리스트

분석 전 확인사항:
- [ ] 모델 체크포인트 준비
- [ ] 테스트 데이터셋 로딩 확인
- [ ] GPU 메모리 충분한지 확인
- [ ] 출력 디렉토리 지정

분석 후 확인사항:
- [ ] 모든 XAI 기법의 랭킹이 유사한가? (일치도 확인)
- [ ] Ensemble confidence score가 0.7 이상인가?
- [ ] 클래스별 패턴이 임상적으로 타당한가?
- [ ] 시각화 파일이 모두 생성되었는가?

---

## 🤝 기여

XAI 기능 개선에 대한 제안이나 버그 리포트는 이슈로 등록해주세요.

---

## 📝 변경 이력

### v2.0 (2025-10-23)
- ✅ KernelSHAP 제거 (불필요, 느림, 무작위성)
- ✅ Gradient Weighting 추가 (초 단위, 재현 가능)
- ✅ Task Contribution 추가 (확률 기반, 직관적)
- ✅ Ensemble 통합 (4가지 방법, 신뢰도 측정)
- ✅ 100% 재현성 보장

### v1.0
- Attention, LOTO, Integrated Gradients, Contrastive XAI
