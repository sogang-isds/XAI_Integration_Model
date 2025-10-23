# XAI (Explainable AI) for Multi-Task Dysarthria Model

Multi-task 음성 분석 모델에서 각 태스크(Paragraph, Word, DDK, MPT)가 심각도 예측에 얼마나 기여하는지 설명하는 XAI 도구 모음입니다.

## 🎯 주요 기능

### 1. **Attention-based XAI**
- 모델 내부의 Attention Weights를 활용한 해석
- 각 태스크 내 세그먼트/윈도우의 중요도 파악
- DDK/MPT 서브태스크별 기여도 분석

### 2. **Perturbation-based XAI (LOTO)**
- Leave-One-Task-Out 분석으로 태스크 중요도 측정
- 각 태스크 제거 시 성능 변화 측정
- 전체 데이터셋 및 개별 샘플 분석 지원

### 3. **Integrated Gradients**
- Gradient 기반 태스크 임베딩 중요도 계산
- 클래스별 태스크 기여도 패턴 분석
- 정량적 중요도 측정

### 4. **SHAP (SHapley Additive exPlanations)** ✨ **NEW**
- 게임 이론 기반의 공정한 feature attribution
- Shapley values를 통한 태스크별 기여도 측정
- 이론적으로 가장 견고한 XAI 기법
- 의료 분야에서 널리 인정받는 설명 방법
- Local & Global 설명 모두 지원
- **2가지 방법 지원**:
  - **DeepSHAP** (기본값): 신경망 특화, 10~100배 빠름 ⚡
  - **KernelSHAP**: 모델 독립적, 느리지만 범용적

### 5. **Contrastive Analysis**
- Counterfactual Explanations (반사실적 설명)
- Class Discrimination Analysis (클래스 차별화 분석)
- Misclassification Pattern Analysis (오분류 패턴 분석)
- Decision Boundary Analysis (결정 경계 분석)

### 6. **시각화**
- 태스크 중요도 비교 차트 (LOTO vs Gradients vs SHAP)
- Attention weights 히트맵
- SHAP importance 바 차트
- SHAP beeswarm 플롯
- SHAP waterfall 차트 (개별 예측 설명)
- 클래스별 태스크 기여도 시각화
- 개별 환자 XAI 리포트 생성

---

## 📦 설치

필요한 패키지가 이미 설치되어 있습니다:
- PyTorch
- scikit-learn
- matplotlib
- seaborn
- numpy
- shap (게임 이론 기반 XAI)

---

## 🚀 사용 방법

### 1. Global Analysis (전체 데이터셋 분석)

전체 테스트 데이터셋에 대한 XAI 분석을 수행합니다.

```bash
# LOTO 분석만 실행
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_loto \
  --output_dir xai_results

# LOTO + Integrated Gradients 분석
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_loto \
  --run_gradient \
  --max_samples_gradient 100 \
  --output_dir xai_results

# 모든 XAI 기법 실행 (SHAP 포함)
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_loto \
  --run_gradient \
  --run_attention \
  --run_shap \
  --max_samples_gradient 100 \
  --max_samples_attention 200 \
  --max_samples_shap 100 \
  --n_background_shap 50 \
  --output_dir xai_results

# SHAP만 실행 (DeepSHAP - 빠름, 기본값)
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_shap \
  --shap_method deep \
  --max_samples_shap 100 \
  --n_background_shap 50 \
  --output_dir xai_results

# SHAP 실행 (KernelSHAP - 느리지만 모델 독립적)
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_shap \
  --shap_method kernel \
  --max_samples_shap 30 \
  --n_background_shap 20 \
  --output_dir xai_results
```

#### 주요 파라미터:
- `--checkpoint_path`: 학습된 모델 체크포인트 경로 (필수)
- `--run_loto`: LOTO 분석 실행
- `--run_gradient`: Integrated Gradients 분석 실행
- `--run_attention`: Attention 분석 실행
- `--run_shap`: SHAP 분석 실행 ✨ **NEW**
- `--run_contrastive`: Contrastive 분석 실행
- `--max_samples_gradient`: Gradient 분석 최대 샘플 수 (기본값: 100)
- `--max_samples_attention`: Attention 분석 최대 샘플 수 (기본값: 200)
- `--max_samples_shap`: SHAP 분석 최대 샘플 수 (기본값: 100) ✨ **NEW**
- `--n_background_shap`: SHAP 배경 데이터 샘플 수 (기본값: 50) ✨ **NEW**
- `--shap_method`: SHAP 방법 선택 (기본값: deep) ✨ **NEW**
  - `deep`: DeepSHAP (빠름, 딥러닝 특화)
  - `kernel`: KernelSHAP (느림, 모델 독립적)
- `--output_dir`: 결과 저장 디렉토리 (기본값: xai_results)
- `--device`: 디바이스 (기본값: cuda)

#### 출력 결과:
```
xai_results/global_analysis_YYYYMMDD_HHMMSS/
├── loto_results.png                    # LOTO 시각화
├── loto_results.json                   # LOTO 상세 결과
├── class_specific_importance.png       # 클래스별 태스크 중요도
├── gradient_results.json               # Gradient 분석 결과
├── attention_heatmap.png               # Attention 히트맵
├── attention_results.json              # Attention 분석 결과
├── shap_importance.png                 # SHAP 중요도 바 차트 ✨
├── shap_histogram.png                  # SHAP 히스토그램 (4개 서브플롯) ✨
├── shap_violin.png                     # SHAP Violin Plot (분포 형태) ✨
├── shap_boxplot.png                    # SHAP Box Plot (사분위수 + 이상치) ✨
├── shap_beeswarm.png                   # SHAP Beeswarm (전통적 방식) ✨
├── shap_summary_combined.png           # SHAP 종합 요약 (3-in-1) ✨
├── shap_results.json                   # SHAP 상세 결과 ✨
├── task_importance_comparison.png      # XAI 기법 비교 (LOTO vs Gradients vs SHAP)
└── xai_summary.json                    # 전체 요약
```

---

### 2. Instance-level Analysis (개별 샘플 분석)

특정 환자 또는 샘플에 대한 상세 XAI 분석을 수행합니다.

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

# 오분류된 샘플만 분석
source .venv/bin/activate && python xai_instance_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --analyze_misclassified \
  --num_random_samples 10 \
  --output_dir xai_results
```

#### 주요 파라미터:
- `--checkpoint_path`: 학습된 모델 체크포인트 경로 (필수)
- `--speaker_id`: 분석할 화자 ID (지정하지 않으면 무작위)
- `--num_random_samples`: 무작위 샘플 수 (기본값: 5)
- `--analyze_misclassified`: 오분류된 샘플만 분석
- `--output_dir`: 결과 저장 디렉토리
- `--device`: 디바이스

#### 출력 결과:
```
xai_results/instance_analysis_YYYYMMDD_HHMMSS/
├── individual_report_P12345.png        # 개별 리포트 시각화
├── detailed_analysis_P12345.json       # 상세 분석 결과
├── individual_report_P67890.png
└── detailed_analysis_P67890.json
```

---

## 📊 결과 해석

### LOTO (Leave-One-Task-Out) 결과 예시

```json
{
  "baseline": {
    "micro_accuracy": 0.8234,
    "macro_accuracy": 0.8156
  },
  "leave_one_out": {
    "paragraph": {
      "micro_accuracy": 0.7543,
      "macro_accuracy": 0.7421
    },
    "word": {
      "micro_accuracy": 0.7912,
      "macro_accuracy": 0.7834
    },
    "ddk": {
      "micro_accuracy": 0.7689,
      "macro_accuracy": 0.7567
    },
    "mpt": {
      "micro_accuracy": 0.8123,
      "macro_accuracy": 0.8045
    }
  },
  "task_importance": {
    "ranking": ["paragraph", "ddk", "word", "mpt"]
  }
}
```

**해석:**
- **Paragraph**가 가장 중요한 태스크 (제거 시 성능이 가장 많이 하락)
- **MPT**는 상대적으로 덜 중요 (제거해도 성능 하락이 적음)
- Ranking: `paragraph > ddk > word > mpt`

---

### Integrated Gradients 결과 예시

```json
{
  "NORMAL": {
    "paragraph": {"mean": 0.28, "std": 0.05},
    "word": {"mean": 0.24, "std": 0.04},
    "ddk": {"mean": 0.18, "std": 0.03},
    "mpt": {"mean": 0.30, "std": 0.06}
  },
  "SEVERE": {
    "paragraph": {"mean": 0.45, "std": 0.07},
    "word": {"mean": 0.22, "std": 0.04},
    "ddk": {"mean": 0.25, "std": 0.05},
    "mpt": {"mean": 0.08, "std": 0.02}
  }
}
```

**해석:**
- **NORMAL 예측 시**: MPT와 Paragraph가 중요
- **SEVERE 예측 시**: Paragraph가 압도적으로 중요 (0.45)
- 클래스별로 다른 태스크 중요도 패턴이 존재

---

### 개별 리포트 해석

개별 환자 리포트에는 다음 정보가 포함됩니다:

1. **예측 정보**
   - 예측 클래스 및 확신도
   - 각 클래스에 대한 확률

2. **태스크 중요도 (Integrated Gradients)**
   - 각 태스크의 상대적 기여도

3. **태스크 제거 영향 (Perturbation)**
   - 각 태스크를 제거했을 때 예측 확률 변화

4. **DDK/MPT 서브태스크 Attention**
   - 어떤 서브태스크가 중요했는지

---

## 🧪 사용 예시

### 예시 1: 모델의 전체적인 태스크 중요도 파악

```bash
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/multitask/exp_20250101/model-epoch=10.ckpt \
  --run_loto \
  --run_gradient \
  --output_dir xai_results/exp_analysis
```

**목적:** 4개 태스크 중 어떤 태스크가 모델 성능에 가장 중요한지 파악

---

### 예시 2: 오분류 케이스 원인 분석

```bash
source .venv/bin/activate && python xai_instance_analysis.py \
  --checkpoint_path checkpoints/multitask/exp_20250101/model-epoch=10.ckpt \
  --analyze_misclassified \
  --num_random_samples 10 \
  --output_dir xai_results/misclassified_analysis
```

**목적:** 오분류된 환자들이 어떤 태스크에서 문제가 있었는지 분석

---

### 예시 3: 특정 환자의 진단 근거 설명

```bash
source .venv/bin/activate && python xai_instance_analysis.py \
  --checkpoint_path checkpoints/multitask/exp_20250101/model-epoch=10.ckpt \
  --speaker_id P54321 \
  --output_dir xai_results/patient_P54321
```

**목적:** 특정 환자의 심각도 예측이 어떤 근거로 이루어졌는지 임상적으로 설명

---

## 📊 SHAP 시각화 가이드

### 🎨 6가지 SHAP 시각화

#### 1. **SHAP Importance** (`shap_importance.png`)
- **목적**: 태스크별 평균 중요도 비교
- **구성**:
  - 좌측: 전체 평균 중요도 (수평 바 차트)
  - 우측: 클래스별 중요도 (그룹 바 차트)
- **해석**: 어떤 태스크가 전반적으로 중요한지 한눈에 파악

#### 2. **SHAP Histogram** (`shap_histogram.png`)
- **목적**: 태스크별 SHAP value 분포 상세 분석
- **구성**: 4개 서브플롯 (Paragraph, Word, DDK, MPT)
- **해석**:
  - Mean (빨간선): 평균 영향력
  - Median (파란선): 중앙값
  - 분포 폭: 샘플 간 변동성

#### 3. **SHAP Violin Plot** (`shap_violin.png`) ✨ 추천
- **목적**: 분포의 **형태**를 시각화
- **구성**: Violin 모양으로 분포 밀도 + Box plot 오버레이
- **해석**:
  - Violin 폭: 해당 값을 가진 샘플이 많음
  - 대칭성: 양/음 영향이 균형적인지 확인
  - **이봉 분포(bimodal)**: 샘플 그룹이 2개로 나뉨 → 클래스별 분석 필요

#### 4. **SHAP Box Plot** (`shap_boxplot.png`)
- **목적**: 사분위수 및 **이상치** 탐지
- **구성**:
  - 상자: Q1 ~ Q3 (중앙 50%)
  - 선: Median (Q2)
  - Whisker: 1.5 × IQR
  - 빨간 점: **이상치** (특이 샘플)
- **해석**:
  - Notch (홈): 중앙값 신뢰구간
  - 이상치: 특정 환자가 비정상적 패턴 → 개별 분석 필요

#### 5. **SHAP Beeswarm** (`shap_beeswarm.png`) ✨ 추천
- **목적**: **모든 태스크를 한 눈에 비교** (전통적 SHAP 방식)
- **구성**:
  - Y축: 태스크 (위에서 아래로)
  - X축: SHAP value
  - 점: 각 샘플
  - 색상: SHAP value (빨강=양수, 파랑=음수)
  - 검은 선: 평균
- **해석**:
  - 점의 위치: 개별 샘플의 영향력
  - 점의 밀집도: 많은 샘플이 유사한 영향
  - 좌우 분산: 영향력의 변동성

#### 6. **SHAP Summary Combined** (`shap_summary_combined.png`) ✨ 최고 추천
- **목적**: Violin + Box + Beeswarm을 **한 이미지에**
- **구성**: 1×3 서브플롯
  - 좌: Violin Plot (분포 형태)
  - 중: Box Plot (사분위수)
  - 우: Beeswarm (개별 샘플)
- **해석**: 3가지 관점으로 종합 분석
- **활용**: 논문, 발표, 리포트에 최적

---

### 📖 시각화 읽는 법 (예시)

#### **시나리오 1: Paragraph 태스크 지배적**
```
Violin Plot:   Paragraph가 다른 태스크보다 훨씬 넓고 큼
Box Plot:      Paragraph 중앙값 = 0.08, Word = 0.01
Beeswarm:      Paragraph 점들이 우측(양수)에 집중
```
**결론**: 모델이 주로 문단 읽기로 심각도 판단 → 문단 태스크가 핵심

#### **시나리오 2: 균형잡힌 Multi-task**
```
Violin Plot:   4개 태스크가 유사한 크기와 형태
Box Plot:      평균값이 비슷 (0.02~0.04)
Beeswarm:      모든 태스크가 우측에 점이 고르게 분포
```
**결론**: Multi-task fusion이 효과적 → 모든 태스크가 기여

#### **시나리오 3: 이상치 발견**
```
Box Plot:      DDK에 빨간 점 3개 (SHAP = -0.15)
Beeswarm:      DDK의 일부 샘플이 강한 음수
```
**결론**: 일부 환자에서 DDK가 역효과 → 개별 분석 필요

---

## 📈 임상적 활용

### 1. 진단 근거 제공
- 환자별로 어떤 태스크(발성, 읽기, 운동)가 심각도 판정에 영향을 미쳤는지 설명
- 임상의가 AI 예측을 신뢰할 수 있는 근거 제공

### 2. 치료 계획 수립
- 중요도가 높은 태스크를 집중적으로 재활 치료
- 예: Paragraph가 중요하면 문단 읽기 훈련 강화

### 3. 모델 개선
- 특정 태스크가 일관되게 낮은 중요도를 보이면 데이터 수집 또는 모델 구조 개선 필요

### 4. 연구 및 논문
- XAI 결과를 논문에 포함하여 모델의 설명 가능성 입증
- 클래스별 태스크 중요도 패턴을 임상적으로 해석

---

## 🔧 트러블슈팅

### 문제 1: CUDA Out of Memory
**해결책:**
```bash
# 배치 크기 줄이기
python xai_global_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --batch_size 2 \
  --run_loto

# 또는 CPU 사용
python xai_global_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --device cpu \
  --run_loto
```

### 문제 2: Integrated Gradients가 너무 느림
**해결책:**
```bash
# 샘플 수 줄이기
python xai_global_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --run_gradient \
  --max_samples_gradient 50
```

### 문제 3: SHAP 결과가 실행마다 다름 (재현 불가능)
**원인:**
- KernelSHAP는 무작위 샘플링으로 Shapley value를 근사
- 매 실행마다 다른 샘플 조합 선택 → 결과 변동
- 시각화의 Jitter도 무작위

**해결책:**
```bash
# Random seed 고정 (완전한 재현성)
python xai_global_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --run_shap \
  --random_seed 42 \
  --max_samples_shap 100

# 매번 다른 random seed로 여러 번 실행 후 평균 (더 정확)
python xai_global_analysis.py --run_shap --random_seed 1
python xai_global_analysis.py --run_shap --random_seed 2
python xai_global_analysis.py --run_shap --random_seed 3
# → 3개 결과의 평균을 최종 결과로 사용
```

**재현성 보장:**
- `--random_seed 42` (기본값) → 항상 동일한 결과
- `--random_seed None` → 매번 다른 결과 (탐색적 분석)

### 문제 4: SHAP 분석이 너무 느림
**해결책:**
```bash
# 방법 1: 샘플 수 줄이기
python xai_global_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --run_shap \
  --max_samples_shap 30 \
  --n_background_shap 20

# 방법 2: 병렬 처리 (향후 구현 예정)
# 현재는 순차 처리이므로 시간이 오래 걸림
```

**참고:**
- KernelSHAP는 본질적으로 느림 (Monte Carlo 샘플링)
- 100개 샘플: ~1.5분 (현재 성능)
- DeepSHAP는 현재 구조에서 작동하지 않음 (gradient 추적 불가)

**실제 성능 (테스트 완료):**
| 샘플 수 | 배경 데이터 | 분석 시간 | 재현성 |
|---------|------------|----------|--------|
| 42개 (전체) | 42개 | ~1.5분 | ✅ seed 고정 시 |
| 100개 | 50개 | ~3-5분 | ✅ seed 고정 시 |

**권장 사항:**
- 배경 데이터: 30-50개면 충분
- 전체 분석: 전체 데이터셋 사용 가능 (100개 이하면 충분히 빠름)
- **재현성 필요 시**: `--random_seed 42` 사용

### 문제 5: 시각화 한글 깨짐
**해결책:**
시각화 코드는 DejaVu Sans 폰트를 사용하도록 설정되어 있어 한글이 깨질 수 있습니다.
필요 시 `xai/visualization.py`의 폰트 설정을 수정하세요.

---

## 📚 참고 자료

- **SHAP**: Lundberg & Lee (2017) "A Unified Approach to Interpreting Model Predictions" ✨ **NEW**
- **Integrated Gradients**: Sundararajan et al. (2017) "Axiomatic Attribution for Deep Networks"
- **Attention Mechanisms**: Vaswani et al. (2017) "Attention Is All You Need"
- **Perturbation-based XAI**: Zeiler & Fergus (2014) "Visualizing and Understanding Convolutional Networks"
- **Contrastive Explanations**: Dhurandhar et al. (2018) "Explanations based on the Missing: Towards Contrastive Explanations"

---

## 🆚 XAI 기법 비교

| 기법 | 강점 | 약점 | 계산 비용 | 사용 시기 |
|------|------|------|-----------|----------|
| **Attention** | 빠르고 직관적 | 제한적 해석 | ⚡ 낮음 | 실시간 분석 |
| **Integrated Gradients** | 정량적, 이론적 기반 | 계산 비용 높음 | 🔥 중간 | 클래스별 패턴 분석 |
| **LOTO** | 실제 영향 측정, 직관적 | 계산량 많음 | 🔥🔥 높음 | 모델 검증, 중요도 랭킹 |
| **DeepSHAP** ⚡ ✨ | 공정성, 빠름, 정확 | 신경망 전용 | 🔥 중간 | **추천: 모든 분석** |
| **KernelSHAP** 🐢 | 모델 독립적 | 매우 느림 | 🔥🔥🔥 매우 높음 | 비신경망 모델 |
| **Contrastive** | 깊은 이해, 다양한 관점 | 복잡함 | 🔥 중간 | 오분류 분석, 진단 근거 |

### SHAP 방법 비교 (DeepSHAP vs KernelSHAP)

| 항목 | DeepSHAP ⚡ | KernelSHAP 🐢 |
|------|------------|--------------|
| **속도** | ~3분 (100샘플) | ~30-60분 (100샘플) |
| **정확도** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **모델 요구사항** | PyTorch 신경망 | 모든 모델 |
| **배경 데이터** | 50-100개 권장 | 20-50개로 충분 |
| **권장 샘플 수** | 100-500개 | 30-100개 |
| **메모리 사용** | 중간 | 낮음 |
| **추천도** | ⭐⭐⭐⭐⭐ | ⭐⭐ |

### 추천 사용 시나리오:

1. **빠른 탐색적 분석**: Attention
2. **모델 검증 및 디버깅**: LOTO + Integrated Gradients
3. **논문 작성 및 연구**: **DeepSHAP** + Integrated Gradients + LOTO (3개 비교) ⭐
4. **의료 진단 근거 제공**: **DeepSHAP** + Contrastive ⭐
5. **실시간 설명 시스템**: Attention + 사전 계산된 DeepSHAP
6. **대규모 데이터 분석**: **DeepSHAP** (500+ 샘플도 빠르게 처리)

---

## 🤝 기여

XAI 기능 개선에 대한 제안이나 버그 리포트는 이슈로 등록해주세요.

---

## 📝 라이선스

이 프로젝트는 연구 목적으로 개발되었습니다.
