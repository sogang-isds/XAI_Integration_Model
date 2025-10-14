# 마비말장애 진단 모델 방법론 문서

## 📌 프로젝트 개요

### 목표
화자의 음성 데이터를 기반으로 마비말장애(Dysarthria) 심각도를 3단계로 분류

### 심각도 분류
- **NORMAL (0)**: 정상
- **MILD-MODERATE (1)**: 경도-중도
- **SEVERE (2)**: 중증

## 📊 데이터 수집 구조

### 화자당 데이터 구성
한 명의 화자당 **4개 주요 태스크**에서 **총 9개 오디오 파일** 수집:

```
화자 1명 = {
    MPT (연장발성) [3개 파일]:
    ├── Task 001: /아/ 발성
    ├── Task 007: /이/ 발성
    └── Task 008: /우/ 발성

    DDK (길항반복운동) [4개 파일]:
    ├── Task 002: /퍼/ 반복
    ├── Task 003: /터/ 반복
    ├── Task 004: /커/ 반복
    └── Task 005: /퍼터커/ 반복

    문단읽기 [1개 파일 → N개 세그먼트]:
    └── Task 006: 가을문단 읽기
        ├── Segment 1
        ├── Segment 2
        └── ... Segment N

    단어읽기 [1개 파일]:
    └── Task 009: 30개 단어 읽기
}
```

### 데이터 레벨 정의
```
파일 레벨 (File-Level):
- 1개 오디오 파일 = 1개 데이터 샘플
- 예: Task 002 하나의 오디오 파일

세그먼트 레벨 (Segment-Level):
- 1개 오디오 파일을 의미 단위로 분할한 세그먼트
- 예: 문단읽기(Task 006)를 문장 단위로 분할

화자 레벨 (Speaker-Level):
- 1명 화자의 모든 태스크 데이터를 하나의 샘플로 처리
- 예: 한 화자의 Paragraph(N개) + DDK(4개) + MPT(3개)
```

## 🎯 방법론: Multi-Input Multi-Instance Learning

### 명명
**"Multi-Input Multi-Instance Learning for Speaker-Level Dysarthria Severity Classification"**

### 핵심 개념

#### 1. Multi-Input Single-Task (다중 입력 단일 태스크)
```
정의:
- 여러 개의 서로 다른 입력 소스를 융합하여 하나의 태스크를 수행
- 각 입력 소스는 서로 다른 음성학적 특성을 제공
- 출력은 단일 분류 태스크 (심각도 0/1/2)

프로젝트 적용:
입력 (Multiple Inputs):
├── Input 1: Paragraph (문단읽기)
│   └── 평가 내용: 읽기 능력, 발화 유창성, 호흡 조절
├── Input 2: DDK (길항반복운동)
│   └── 평가 내용: 조음 운동 능력, 반복 속도, 정확도
└── Input 3: MPT (연장발성)
    └── 평가 내용: 성대 지속 능력, 호흡 지지력

출력 (Single Task):
└── 심각도 분류: NORMAL (0) / MILD-MODERATE (1) / SEVERE (2)

핵심 특징:
- 여러 입력 소스 (Multi-Input) ✓
- 하나의 출력 태스크 (Single-Task) ✓
- 각 입력이 다른 측면의 정보 제공 ✓
```

#### 2. Multi-Instance Learning (입력 내 인스턴스 융합)
```
정의:
- 하나의 Bag(화자)에 여러 Instance(오디오 파일/세그먼트)가 포함
- Bag-level Label만 존재 (화자의 심각도)
- Instance-level Label 없음 (개별 파일/세그먼트의 심각도 없음)

MIL 가정:
- 화자 = Bag
- 오디오 파일/세그먼트 = Instance
- Instance들의 집합적 패턴이 Bag의 라벨을 결정

프로젝트 적용 (각 입력 소스 내에서):
├── Paragraph Input: N개 세그먼트 Instances
├── DDK Input: 4개 하위 태스크 Instances
└── MPT Input: 3개 모음 발성 Instances
```

### 계층적 구조 (Hierarchical Architecture)

```
Level 1: Instance Encoding
    각 오디오 파일/세그먼트를 Whisper Encoder로 인코딩
    Output: Instance Embeddings [D=256]

Level 2: Intra-Input Aggregation (MIL)
    같은 입력 소스 내 Instance들을 Attention Pooling으로 융합
    ├── Paragraph Input: N개 세그먼트 → Attention → Input Embedding [256]
    ├── DDK Input: 4개 하위 태스크 → Attention → Input Embedding [256]
    └── MPT Input: 3개 모음 발성 → Attention → Input Embedding [256]

Level 3: Inter-Input Fusion (Multi-Input Single-Task)
    서로 다른 입력 소스의 Embeddings를 융합
    ├── Input-Adaptive Weights: 학습 가능한 가중치 [3]
    ├── Softmax Normalization: 가중치 합 = 1
    └── Weighted Sum: Speaker Embedding [256]

Level 4: Classification (Single Task)
    Speaker Embedding → FC Layer → Logits [3]
    Output: NORMAL (0) / MILD-MODERATE (1) / SEVERE (2)
```

## 🏗️ 모델 아키텍처

### 현재 구현: MultiTaskSpeakerFusionAdaptiveModel

파일 위치: [training/speaker_fusion/whisper_multitask_speaker_fusion_adaptive.py](../training/speaker_fusion/whisper_multitask_speaker_fusion_adaptive.py)

#### 입력 형태
```python
Inputs per Speaker:
├── paragraph_audios: List[Tensor] - 가변 길이 (N개 세그먼트)
│   각 세그먼트: [T] where T = 16000 * 15 (15초, 16kHz)
├── ddk_audios: Tensor[4, T] - 고정 4개 태스크
└── mpt_audios: Tensor[3, T] - 고정 3개 태스크
```

#### 네트워크 구조
```python
# 1. Shared Whisper Encoder
self.whisper_model.encoder: Whisper-Small Encoder
    Input: Mel-Spectrogram [B, 80, 3000]
    Output: Hidden States [B, 1500, 768]

# 2. Post-Processing Layer
self.post_whisper_layer:
    Conv1d(768, 256) + BatchNorm + ReLU + Dropout
    Output: [B, 256]

# 3. Input-Specific Attention Pooling (MIL)
self.paragraph_attention_pooling: AttentionPooling(256, 128)
    Input: [B, N_para, 256]
    Output: [B, 256] + Attention Weights [B, N_para]

self.ddk_attention_pooling: AttentionPooling(256, 128)
    Input: [B, 4, 256]
    Output: [B, 256] + Attention Weights [B, 4]

self.mpt_attention_pooling: AttentionPooling(256, 128)
    Input: [B, 3, 256]
    Output: [B, 256] + Attention Weights [B, 3]

# 4. Input-Adaptive Fusion (Multi-Input)
self.input_weights: Parameter([3]) - 학습 가능한 입력 가중치
    Softmax Normalization → Weighted Sum
    Output: Fused Embedding [B, 256]

# 5. Classifier
self.classifier: Linear(256, 3)
    Output: Logits [B, 3]
```

#### Forward Pass
```python
def forward(paragraph_audios, ddk_audios, mpt_audios):
    # Step 1: Paragraph Processing
    paragraph_embeddings = []
    for seg in paragraph_audios:
        mel = feature_extractor(seg)
        hidden = whisper_encoder(mel)
        emb = post_processing(hidden)
        paragraph_embeddings.append(emb)
    para_emb = paragraph_attention_pooling(paragraph_embeddings)  # [B, 256]

    # Step 2: DDK Processing
    ddk_embeddings = []
    for task in ddk_audios:
        mel = feature_extractor(task)
        hidden = whisper_encoder(mel)
        emb = post_processing(hidden)
        ddk_embeddings.append(emb)
    ddk_emb = ddk_attention_pooling(ddk_embeddings)  # [B, 256]

    # Step 3: MPT Processing
    mpt_embeddings = []
    for task in mpt_audios:
        mel = feature_extractor(task)
        hidden = whisper_encoder(mel)
        emb = post_processing(hidden)
        mpt_embeddings.append(emb)
    mpt_emb = mpt_attention_pooling(mpt_embeddings)  # [B, 256]

    # Step 4: Input-Adaptive Fusion (Multi-Input Single-Task)
    weights = softmax(input_weights)  # [3]
    fused = weights[0] * para_emb + weights[1] * ddk_emb + weights[2] * mpt_emb  # [B, 256]

    # Step 5: Classification (Single Task)
    logits = classifier(fused)  # [B, 3]

    return logits
```

## 🔄 학습 전략

### Transfer Learning 전략
```
Stage 1: Single-Input Pre-training
├── Paragraph Speaker Fusion Model 사전학습
├── DDK Speaker Fusion Model 사전학습
└── MPT Speaker Fusion Model 사전학습

Stage 2: Multi-Input Integration
├── Option A (권장): Encoder Freezing
│   - Whisper Encoder 동결
│   - Attention Pooling 가중치 로드
│   - Input-Adaptive Weights만 학습
│   - 장점: 빠른 수렴, 과적합 방지
│
└── Option B: Full Fine-tuning
    - 전체 네트워크 Fine-tuning
    - 장점: 더 높은 성능 가능성
    - 단점: 데이터 많이 필요, 과적합 위험
```

### 손실 함수
```python
# Class-Weighted Cross Entropy Loss
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=[0, 1, 2],
    y=train_labels
)
loss_fn = CrossEntropyLoss(weight=class_weights)
```

### 평가 지표
```python
필수 지표:
- Macro Accuracy: 각 클래스별 정확도의 평균
- Micro Accuracy: 전체 샘플 정확도
- Macro F1-Score: 불균형 데이터 고려

추가 지표:
- Class-wise Accuracy: 각 심각도별 정확도
- Confusion Matrix: 오분류 패턴 분석
```

## 🎨 MIL vs Multi-Input 비교

| 측면 | Multi-Instance Learning | Multi-Input Single-Task | 프로젝트 적용 |
|------|------------------------|------------------------|-------------|
| **입력 구조** | Bag of Instances (동일 소스) | Multiple Sources (다른 소스) | **하이브리드** |
| **라벨 레벨** | Bag-level only | Input-level or Output-level | Bag(화자)-level |
| **인스턴스 특성** | 유사한 특성 (같은 태스크) | 다른 특성 (다른 태스크) | **둘 다 존재** |
| **융합 방법** | Attention Pooling | Concat/Add/Attention | **Attention + Weighted Sum** |
| **적용 범위** | 태스크 내 (Intra-Task) | 태스크 간 (Inter-Task) | **계층적 적용** |

### 하이브리드 접근의 장점
```
✅ Intra-Input: MIL 기법으로 중요한 Instance 자동 학습
   - Paragraph Input: 어떤 세그먼트가 중요한가?
   - DDK Input: 어떤 하위 태스크가 중요한가?
   - MPT Input: 어떤 모음 발성이 중요한가?

✅ Inter-Input: Multi-Input Single-Task로 입력 간 상호보완
   - 각 입력 소스의 기여도 학습 (Input-Adaptive Weights)
   - 서로 다른 음성학적 특성 통합
   - 종합적 진단 가능

✅ Speaker-Level: 개별 파일 라벨 불필요
   - 화자 레벨 라벨만으로 학습 가능
   - 데이터 어노테이션 비용 절감
```

## 📈 확장 가능성

### 1. Attention 시각화
```python
# 학습된 Attention Weights 분석
paragraph_attention_weights: [B, N_para]
→ 어떤 문장/세그먼트가 진단에 중요한가?

ddk_attention_weights: [B, 4]
→ /퍼/ vs /터/ vs /커/ vs /퍼터커/ 중 무엇이 중요한가?

mpt_attention_weights: [B, 3]
→ /아/ vs /이/ vs /우/ 중 무엇이 중요한가?

input_weights: [3]
→ Paragraph vs DDK vs MPT 중 어떤 입력이 중요한가?
```

### 2. Hierarchical Attention
```python
# 4-Level Attention Hierarchy
Level 1: Token-level (Whisper Encoder 내부)
Level 2: Instance-level (Intra-Input Attention)
Level 3: Input-level (Inter-Input Weights)
Level 4: Speaker-level (Final Classification)
```

### 3. Multi-Modal Extension
```python
# 음성 외 추가 모달리티
Audio Modality: Whisper Encoder
+ Text Modality: BERT/RoBERTa (전사 텍스트)
+ Clinical Modality: MLP (나이, 성별, 병력 등)
→ Multi-Modal Fusion
```

## 🔬 연구 방향

### 논문 포지셔닝
```
제목 예시:
"Hierarchical Multi-Input Multi-Instance Learning for
 Speaker-Level Dysarthria Severity Assessment"

주요 기여점:
1. 화자 레벨 마비말장애 진단을 위한 계층적 아키텍처 제안
2. MIL과 Multi-Input Single-Task Learning의 효과적 결합
3. Input-Adaptive Fusion으로 입력별 기여도 자동 학습
4. Attention 메커니즘 통한 해석 가능한 진단
```

### 비교 실험
```
Baselines:
1. Single-Input Models (Paragraph only, DDK only, MPT only)
2. Early Fusion (모든 입력을 concat하여 직접 분류)
3. Late Fusion (각 입력별 예측을 앙상블)
4. Simple Concatenation (Attention 없이 단순 concat)

Proposed:
5. Multi-Input Multi-Instance with Input-Adaptive Fusion (본 모델)

평가:
- Macro/Micro Accuracy
- Class-wise Performance
- Attention Weight Analysis
- Ablation Study (각 입력 소스 기여도)
```

## 📚 참고문헌

### Multi-Instance Learning
- Attention-based Deep MIL (ICML 2018)
- MIL for Medical Diagnosis

### Multi-Input Learning
- Multi-Source Learning
- Multi-View Learning
- Heterogeneous Input Fusion

### Speech-based Diagnosis
- Whisper for Speech Recognition
- Audio Classification with Transformers

## 🎯 결론

### 방법론 요약

프로젝트는 **Multi-Input Multi-Instance Learning**의 하이브리드 접근을 사용:

**1. Multi-Instance Learning (Intra-Input):**
- 같은 입력 소스 내 여러 Instance들을 Attention Pooling으로 융합
- Instance-level 라벨 없이 Bag-level 라벨만으로 학습
- 각 입력 내에서 중요한 Instance를 자동으로 학습

**2. Multi-Input Single-Task (Inter-Input):**
- 서로 다른 입력 소스의 임베딩을 Input-Adaptive Weights로 융합
- 각 입력의 음성학적 특성을 상호보완적으로 활용
- 단일 출력 태스크: 심각도 3-class 분류 (0/1/2)

**3. Speaker-Level Classification:**
- 최종 목표는 화자의 마비말장애 심각도 분류
- 계층적 구조로 Instance → Input → Speaker 레벨 집계

### 용어 정의 및 적합성 판단

#### Multi-Task Learning ❌
- **부적절**: 출력이 여러 개가 아니라 단일 분류 태스크임
- 전통적 Multi-Task는 여러 출력 태스크를 동시 학습

#### Multi-Modal Learning ❌
- **부적절**: 모든 입력이 음성(Audio) 모달리티임
- 전통적 Multi-Modal은 Audio, Video, Text 등 서로 다른 데이터 타입

#### Multi-Input Single-Task ✅✅
- **완전 적합**: 여러 입력 소스, 하나의 출력 태스크
- 각 입력이 다른 음성학적 특성 측정 (Paragraph, DDK, MPT)
- 최종 목표는 단일 분류 (심각도)

#### Multi-Instance Learning ✅
- **적합**: 각 입력 소스 내에서 MIL 적용
- Bag = 화자, Instances = 세그먼트/하위태스크
- Instance-level 라벨 불필요

🎯 **최종 결론**:
```
"Multi-Input Multi-Instance Learning for Speaker-Level Classification"
= Multi-Input Single-Task Framework + MIL Techniques
```

이 접근 방식의 특징:
- ✅ 서로 다른 입력 소스의 상호보완적 정보 활용
- ✅ Instance-level annotation 불필요
- ✅ 해석 가능한 진단 (Attention 시각화)
- ✅ 확장 가능한 아키텍처 (새로운 입력 소스 추가 용이)
- ✅ 정확한 용어 사용 (Multi-Task 아님, Multi-Input임)
