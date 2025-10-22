# XAI 대조 분석 (Contrastive Analysis)

## 개요

대조 분석(Contrastive Analysis)은 모델의 예측에 대해 **"왜 이렇게 예측했는가?"**를 대조적 관점에서 설명하는 XAI 기법입니다.

## 주요 기능

### 1. Counterfactual Explanations (반사실적 설명)

**"만약 X가 Y였다면 예측이 어떻게 바뀔까?"**

- 최소한의 변경으로 예측을 뒤집는 조건 탐색
- 태스크 임베딩을 점진적으로 수정하며 목표 클래스로의 경로 찾기
- 어떤 태스크가 예측에 가장 결정적인지 파악

**사용 예시:**
```bash
python xai_contrastive_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --analysis_type counterfactual \
  --speaker_id SPK019 \
  --target_class 2 \
  --device cuda
```

**출력:**
- Counterfactual 생성 경로 시각화
- 태스크별 변경량 분석
- 확률 분포 변화 추적

---

### 2. Class Discrimination Analysis (클래스 차별화 분석)

**"NORMAL과 SEVERE를 구분하는 가장 중요한 태스크는?"**

- 클래스 간 태스크 임베딩 차이 분석
- 클래스 쌍별 차별화 요인 식별
- Fisher's Linear Discriminant 기반 중요도 계산

**사용 예시:**
```bash
python xai_contrastive_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --analysis_type discrimination \
  --max_samples_per_class 50 \
  --device cuda
```

**출력:**
- 클래스 쌍별 차별화 히트맵
- 태스크 중요도 순위
- 클래스 centroid 정보

---

### 3. Misclassification Pattern Analysis (오분류 패턴 분석)

**"모델이 MILD를 SEVERE로 오분류하는 이유는?"**

- 오분류된 샘플들의 공통 패턴 추출
- 오분류 타입별 attention 패턴 비교
- 모델이 혼동하는 특징 식별

**사용 예시:**
```bash
python xai_contrastive_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --analysis_type misclassification \
  --device cuda
```

**출력:**
- Confusion matrix 시각화
- 오분류 타입별 샘플 수
- 오분류 원인 태스크 분석

---

### 4. Decision Boundary Analysis (결정 경계 분석)

**"각 태스크를 조금씩 변경할 때 예측이 언제 바뀌는가?"**

- 태스크 임베딩 스케일 변경에 따른 예측 변화 추적
- 결정 경계까지의 거리 측정
- 태스크별 민감도 점수 계산

**사용 예시:**
```bash
python xai_contrastive_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --analysis_type decision_boundary \
  --speaker_id SPK019 \
  --device cuda
```

**출력:**
- 태스크별 민감도 Radar Chart
- 결정 경계 교차 횟수
- 확률 변화 곡선

---

### 5. Prototype Comparison (프로토타입 비교)

**"이 샘플은 어느 클래스의 대표 샘플과 가장 유사한가?"**

- 클래스별 프로토타입(중심) 계산
- 현재 샘플과 각 클래스 centroid 거리 측정
- 가장 가까운 반대 클래스 샘플 찾기

---

## 파일 구조

```
XAI_Integration_Model/
├── xai/
│   ├── __init__.py
│   ├── contrastive_xai.py          # 대조 분석 메인 클래스
│   ├── visualization.py            # 시각화 메서드 (확장)
│   ├── attention_xai.py
│   ├── gradient_xai.py
│   └── perturbation_xai.py
├── xai_contrastive_analysis.py     # 대조 분석 스크립트
├── xai_instance_analysis.py        # 개별 샘플 분석 (대조 분석 통합)
└── xai_global_analysis.py          # 전역 분석 (대조 분석 통합)
```

---

## 통합 분석

### 개별 샘플 분석 (Instance-level)

기존 `xai_instance_analysis.py`에 Decision Boundary 분석이 자동 추가됩니다.

```bash
python xai_instance_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --speaker_id SPK019 \
  --device cuda
```

**추가된 출력:**
- 결정 경계 민감도 분석 결과
- 태스크별 민감도 순위
- 결정 경계 시각화

---

### 전역 분석 (Global-level)

`xai_global_analysis.py`에 `--run_contrastive` 플래그 추가

```bash
python xai_global_analysis.py \
  --checkpoint_path checkpoints/model.ckpt \
  --run_loto \
  --run_gradient \
  --run_attention \
  --run_contrastive \
  --max_samples_per_class 50 \
  --device cuda
```

**Contrastive 분석 포함:**
- 클래스 차별화 분석
- 오분류 패턴 분석

---

## VSCode 디버그 설정

`.vscode/launch.json`에 다음 설정들이 추가되었습니다:

1. **XAI Contrastive - Counterfactual Analysis**
   - Counterfactual 생성 분석

2. **XAI Contrastive - Class Discrimination**
   - 클래스 차별화 요인 분석

3. **XAI Contrastive - Misclassification Patterns**
   - 오분류 패턴 분석

4. **XAI Contrastive - All Analyses**
   - 모든 대조 분석 실행

5. **XAI Global - With Contrastive**
   - 전역 분석 + 대조 분석

---

## 시각화 결과

### Counterfactual Path
- Target 확률 변화 그래프
- L2 Distance 변화 그래프
- 태스크별 변경량 바 차트
- 확률 분포 비교

### Class Discrimination Heatmap
- 클래스 쌍 × 태스크 히트맵
- 차별화 점수 표시

### Misclassification Analysis
- Confusion Matrix
- 오분류 타입별 샘플 수
- 태스크 attention 패턴 비교

### Decision Boundary Sensitivity
- 태스크 민감도 Radar Chart
- 결정 경계 교차 횟수
- 확률 변화 곡선
- 예측 변화 산점도

### Prototype Comparison
- 클래스별 centroid 거리 바 차트
- 가장 가까운 샘플 정보

---

## 결과 해석 가이드

### Counterfactual 분석 결과 해석

```
✅ Counterfactual 생성 성공!
   원본 예측: SEVERE (2)
   최종 예측: MILD-MODERATE (1)
   총 변경량: 1.234

   태스크별 변경량:
      ddk: 0.456 (36.9%)
      mpt: 0.321 (26.0%)
      paragraph: 0.289 (23.4%)
      word: 0.168 (13.6%)
```

**해석:**
- DDK 태스크가 가장 많이 변경되어야 예측이 바뀜
- DDK가 이 환자의 SEVERE 예측에 가장 결정적
- DDK 개선이 심각도 등급 하락에 중요

---

### Class Discrimination 결과 해석

```
NORMAL_vs_SEVERE:
  1위: ddk (0.456)
  2위: mpt (0.298)
  3위: paragraph (0.156)
  4위: word (0.090)
```

**해석:**
- NORMAL과 SEVERE를 구분하는 데 DDK가 가장 중요
- 임상적으로 DDK 평가가 심각도 판단에 핵심
- Word는 상대적으로 덜 차별화됨

---

### Misclassification Pattern 해석

```
MILD_to_SEVERE (15건):
  의심 태스크:
    ddk: +0.123 (과도한 attention)
    mpt: +0.067
```

**해석:**
- MILD를 SEVERE로 오분류할 때 DDK attention이 비정상적으로 높음
- 모델이 DDK에 과도하게 의존하는 경향
- DDK attention 가중치 조정 필요

---

### Decision Boundary 민감도 해석

```
태스크별 민감도 순위:
   ddk: 3.456
   paragraph: 2.123
   mpt: 1.789
   word: 0.987
```

**해석:**
- DDK 변화가 예측에 가장 큰 영향
- 예측이 불안정한 경우 DDK 품질 재검토 필요
- Word는 상대적으로 안정적

---

## 임상적 활용

### 1. 진단 보조
- Counterfactual: "어떤 태스크를 개선하면 등급이 바뀔까?"
- Class Discrimination: "이 환자는 NORMAL/SEVERE 중 어디에 가까운가?"

### 2. 치료 계획
- Decision Boundary: "어떤 태스크가 치료 효과 측정에 민감한가?"
- Prototype Comparison: "유사한 환자 케이스 찾기"

### 3. 모델 개선
- Misclassification: "모델이 실수하는 패턴 파악"
- 오분류 원인 태스크 재가중치 조정

---

## 기술적 세부사항

### Counterfactual 생성 알고리즘

1. 원본 태스크 임베딩 추출
2. 목표 클래스로 예측이 바뀔 때까지 임베딩 수정
3. Gradient Descent로 최소 변경량 찾기
4. Loss = Target Class Loss + λ × L2 Distance

### Class Discrimination 계산

1. 클래스별 태스크 임베딩 평균 계산 (centroid)
2. 클래스 쌍 간 L2 distance 측정
3. 태스크별 차별화 점수 = distance / total_distance
4. 순위 매기기

### Decision Boundary 스캔

1. 태스크 임베딩을 0% ~ 200% 스케일로 변경
2. 각 스텝에서 예측 확률 계산
3. 예측이 바뀌는 지점 감지
4. 민감도 점수 = 교차 횟수 + 확률 변동성

---

## 참고 문헌

- Counterfactual Explanations: Wachter et al., 2017
- Integrated Gradients: Sundararajan et al., 2017
- LIME: Ribeiro et al., 2016
- SHAP: Lundberg & Lee, 2017

---

## 문제 해결

### GPU 메모리 부족
```bash
# 배치 크기 감소
--batch_size 2

# 샘플 수 제한
--max_samples_per_class 30
```

### Counterfactual 생성 실패
```bash
# 반복 횟수 증가
--max_iterations 200

# 학습률 조정
--learning_rate 0.005
```

### 시각화 오류
```bash
# 출력 디렉토리 권한 확인
chmod 755 xai_results

# matplotlib backend 확인
export MPLBACKEND=Agg
```

---

## 향후 개선 계획

1. **Interactive Dashboard**
   - Plotly/Dash 기반 웹 인터페이스
   - 실시간 필터링 및 드릴다운

2. **자연어 설명 생성**
   - 템플릿 기반 리포트 자동 생성
   - "이 환자는 DDK에서 비정상 패턴..." 형식

3. **통계적 검증**
   - Permutation Test로 중요도 유의성 검증
   - Bootstrap 신뢰 구간 계산

4. **임상 지표 연동**
   - Frenchay Dysarthria Assessment 점수 상관관계
   - 특정 음운학적 문제와 태스크 중요도 매핑

---

## 문의

XAI 대조 분석 관련 문의사항은 이슈로 등록해주세요.
