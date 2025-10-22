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

### 4. **시각화**
- 태스크 중요도 비교 차트
- Attention weights 히트맵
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

# 모든 XAI 기법 실행
source .venv/bin/activate && python xai_global_analysis.py \
  --checkpoint_path checkpoints/your_model.ckpt \
  --run_loto \
  --run_gradient \
  --run_attention \
  --max_samples_gradient 100 \
  --max_samples_attention 200 \
  --output_dir xai_results
```

#### 주요 파라미터:
- `--checkpoint_path`: 학습된 모델 체크포인트 경로 (필수)
- `--run_loto`: LOTO 분석 실행
- `--run_gradient`: Integrated Gradients 분석 실행
- `--run_attention`: Attention 분석 실행
- `--max_samples_gradient`: Gradient 분석 최대 샘플 수 (기본값: 100)
- `--max_samples_attention`: Attention 분석 최대 샘플 수 (기본값: 200)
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
├── task_importance_comparison.png      # XAI 기법 비교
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

### 문제 3: 시각화 한글 깨짐
**해결책:**
시각화 코드는 DejaVu Sans 폰트를 사용하도록 설정되어 있어 한글이 깨질 수 있습니다.
필요 시 `xai/visualization.py`의 폰트 설정을 수정하세요.

---

## 📚 참고 자료

- **Integrated Gradients**: Sundararajan et al. (2017) "Axiomatic Attribution for Deep Networks"
- **Attention Mechanisms**: Vaswani et al. (2017) "Attention Is All You Need"
- **Perturbation-based XAI**: Zeiler & Fergus (2014) "Visualizing and Understanding Convolutional Networks"

---

## 🤝 기여

XAI 기능 개선에 대한 제안이나 버그 리포트는 이슈로 등록해주세요.

---

## 📝 라이선스

이 프로젝트는 연구 목적으로 개발되었습니다.
