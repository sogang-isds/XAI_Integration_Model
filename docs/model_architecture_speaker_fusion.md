# Whisper Speaker Fusion Model 구조

## 모델 아키텍처 다이어그램 (상세)

```mermaid
flowchart TB
    subgraph Input["입력 레이어 (화자별)"]
        A[Speaker Audio Segments<br/>N개의 세그먼트<br/>각 16kHz]
    end

    subgraph Preprocessing["전처리 (세그먼트별)"]
        B[WhisperFeatureExtractor<br/>각 세그먼트를 Mel Spectrogram으로 변환<br/>30초 고정 길이]
    end

    subgraph Encoder["Whisper Encoder (세그먼트별)"]
        C[WhisperModel Encoder<br/>openai/whisper-small<br/>사전학습 가중치 로드 가능<br/>동결 또는 Fine-tuning 선택]
    end

    subgraph PostProcessing["후처리 레이어 (세그먼트별)"]
        D[WhisperPostProcessLayer]
        D1[Linear: 768 → 256]
        D2[LayerNorm<br/>256]
        D3[ReLU]
        D4[Dropout<br/>p=0.3]
        D5[Global Mean Pooling<br/>B*N, T, 256 → B*N, 256]
    end

    subgraph Reshape["세그먼트 재구성"]
        E[Reshape<br/>B*N, 256 → B, N, 256]
    end

    subgraph Fusion["Speaker-Level Fusion"]
        F[AttentionPooling Layer]
        F1[Attention Score 계산<br/>Linear: 256 → 128<br/>Tanh<br/>Linear: 128 → 1]
        F2[Softmax<br/>패딩 마스킹 적용]
        F3[가중 평균<br/>B, N, 256 → B, 256]
    end

    subgraph Classifier["분류기"]
        G[Classifier Head]
        G1[Linear: 256 → 128]
        G2[LayerNorm<br/>128]
        G3[ReLU]
        G4[Dropout<br/>p=0.3]
        G5[Linear: 128 → 3]
    end

    subgraph Output["출력"]
        H[Logits<br/>3 classes<br/>0: NORMAL<br/>1: MILD-MODERATE<br/>2: SEVERE]
    end

    subgraph Loss["손실 함수"]
        I[CrossEntropyLoss<br/>Class-weighted]
    end

    A --> B
    B --> C
    C --> D
    D --> D1
    D1 --> D2
    D2 --> D3
    D3 --> D4
    D4 --> D5
    D5 --> E
    E --> F
    F --> F1
    F1 --> F2
    F2 --> F3
    F3 --> G
    G --> G1
    G1 --> G2
    G2 --> G3
    G3 --> G4
    G4 --> G5
    G5 --> H
    H --> I

    style Input fill:#e1f5ff
    style Preprocessing fill:#fff4e1
    style Encoder fill:#ffe1e1
    style PostProcessing fill:#e1ffe1
    style Reshape fill:#ffe1cc
    style Fusion fill:#cce1ff
    style Classifier fill:#f0e1ff
    style Output fill:#ffe1f5
    style Loss fill:#fff0e1
```

---

## 단순화된 모델 구조도 (발표용)

### 전체 파이프라인 (PPT용)

```mermaid
flowchart LR
    A["화자 음성<br/>N개 세그먼트<br/>(B, N, seq_len)"] --> FE["Feature<br/>Extractor<br/>(B*N, 80, 3000)"]
    FE --> B["Whisper<br/>Encoder<br/>(B*N, ~1500, 768)"]
    B --> C["후처리 레이어<br/>Linear+Pool<br/>(B*N, 256)"]
    C --> R["Reshape<br/>(B, N, 256)"]
    R --> D["Attention<br/>Pooling<br/>(B, 256)"]
    D --> E["분류기<br/>FC Layers<br/>(B, 3)"]
    E --> F["심각도 예측<br/>Softmax<br/>(B, 3)"]

    style A fill:#e3f2fd
    style FE fill:#fff9c4
    style B fill:#fff3e0
    style C fill:#f3e5f5
    style R fill:#e1f5fe
    style D fill:#e8f5e9
    style E fill:#fce4ec
    style F fill:#c8e6c9
```

**Shape 정보 설명**:
- **B**: Batch size (화자 수)
- **N**: 세그먼트 수 (화자별 가변)
- **seq_len**: 오디오 길이 (가변, 최대 30초)
- **80**: Mel-frequency bins
- **3000**: Time steps (30초 고정)
- **~1500**: Whisper Encoder 출력 time steps
- **768**: Whisper hidden dimension
- **256**: 후처리 후 임베딩 차원
- **3**: 심각도 클래스 수 (Normal, Mild-Moderate, Severe)

**핵심 메커니즘**:
- **B*N 배치 처리**: 모든 세그먼트를 한 번에 처리하여 효율성 향상
- **Reshape**: 세그먼트별 임베딩을 화자별로 재구성
- **Attention Pooling**: 세그먼트 중요도를 학습하여 화자 단위 임베딩 생성
```

### Late Fusion 메커니즘 (PPT용)

```mermaid
flowchart TB
    subgraph segments["세그먼트별 인코딩"]
        S1[세그먼트 1]
        S2[세그먼트 2]
        S3[세그먼트 N]
    end

    subgraph encoder["Whisper Encoder<br/>사전학습 모델"]
        E1[Encoder]
        E2[Encoder]
        E3[Encoder]
    end

    subgraph embeddings["세그먼트 임베딩"]
        V1[Vector 1]
        V2[Vector 2]
        V3[Vector N]
    end

    subgraph attention["Attention Pooling"]
        ATT[가중치 학습<br/>w₁, w₂, ..., wₙ]
    end

    subgraph fusion["통합 임베딩"]
        FUSED[w₁×V₁ + w₂×V₂ + ... + wₙ×Vₙ]
    end

    subgraph output["분류"]
        CLS[Classifier]
        PRED[정상/경증/중증]
    end

    S1 --> E1
    S2 --> E2
    S3 --> E3

    E1 --> V1
    E2 --> V2
    E3 --> V3

    V1 --> ATT
    V2 --> ATT
    V3 --> ATT

    ATT --> FUSED
    FUSED --> CLS
    CLS --> PRED

    style segments fill:#e1f5ff
    style encoder fill:#ffe1e1
    style embeddings fill:#e1ffe1
    style attention fill:#fff9e1
    style fusion fill:#f0e1ff
    style output fill:#ffe1f5
```

### Attention 메커니즘 시각화 (PPT용)

```mermaid
graph LR
    subgraph input["입력 세그먼트"]
        S1["세그먼트 1<br/>(256-dim)"]
        S2["세그먼트 2<br/>(256-dim)"]
        S3["세그먼트 3<br/>(256-dim)"]
    end

    subgraph attention["Attention Score"]
        A1["α₁ = 0.5"]
        A2["α₂ = 0.3"]
        A3["α₃ = 0.2"]
    end

    subgraph output["통합 벡터"]
        OUT["0.5×S1 + 0.3×S2 + 0.2×S3"]
    end

    S1 -.-> A1
    S2 -.-> A2
    S3 -.-> A3

    A1 --> OUT
    A2 --> OUT
    A3 --> OUT

    style input fill:#e3f2fd
    style attention fill:#fff3e0
    style output fill:#c8e6c9
```

### 모델 비교 (PPT용)

```mermaid
flowchart TB
    subgraph single["Single File Model"]
        SF1[1개 파일] --> SF2[Whisper Encoder] --> SF3[분류기] --> SF4[예측]
    end

    subgraph fusion["Speaker Fusion Model"]
        FF1[N개 세그먼트] --> FF2[Whisper Encoder<br/>세그먼트별] --> FF3[Attention Pooling] --> FF4[분류기] --> FF5[예측]
    end

    style single fill:#ffebee
    style fusion fill:#e8f5e9
    style FF3 fill:#fff9c4
```

## 모델 구성 요소 상세 설명

### 1. 입력 레이어 (화자별)
- **형식**: 화자의 여러 세그먼트 오디오
- **샘플링 레이트**: 16kHz
- **입력 shape**: `(batch_size, num_segments, audio_length)`
  - batch_size (B): 배치 내 화자 수
  - num_segments (N): 화자당 세그먼트 수 (가변, max_segments까지)
  - audio_length (T): 각 세그먼트의 오디오 길이

### 2. 전처리 (세그먼트별 처리)
- **변환**: Raw audio → Mel Spectrogram
- **처리 방식**: 모든 세그먼트를 한 번에 배치 처리
- **Reshape**: `(B, N, T)` → `(B*N, T)` (모든 세그먼트를 배치로 처리)
- **길이**: 30초 고정 (padding/truncation)
- **출력 shape**: `(B*N, 80, 3000)`

### 3. Whisper Encoder (세그먼트별 인코딩)
- **사전학습 모델**: `openai/whisper-small`
- **가중치 로딩**:
  - `--pretrained_single_file_ckpt`: Single File 모델에서 가중치 로드
  - `--freeze_encoder`: 인코더 동결 여부 선택
- **Hidden size**: 768
- **출력 shape**: `(B*N, T_enc, 768)`
  - T_enc: 인코더 출력 시퀀스 길이

### 4. 후처리 레이어 (세그먼트별)
- **Linear Projection**: 768 → 256
- **Normalization**: LayerNorm (DDP 호환)
- **Activation**: ReLU
- **Regularization**: Dropout (p=0.3)
- **Pooling**: Global Mean Pooling (시간 축 평균)
- **출력 shape**: `(B*N, 256)`

### 5. 세그먼트 재구성
- **Reshape**: `(B*N, 256)` → `(B, N, 256)`
- **의미**: 각 화자의 세그먼트 임베딩을 다시 그룹화

### 6. Speaker-Level Fusion (핵심 레이어)

#### AttentionPooling 메커니즘
```
Attention Score Calculation:
  Input: (B, N, 256)
  ├─ Linear: 256 → 128
  ├─ Tanh activation
  └─ Linear: 128 → 1
  Output: (B, N, 1) → squeeze → (B, N)

Masking (패딩 처리):
  - 실제 세그먼트 수(lengths)에 따라 마스킹
  - 패딩된 세그먼트는 attention score를 -1e4로 설정

Softmax Normalization:
  - Attention scores → Attention weights
  - Output: (B, N)

Weighted Sum:
  - (B, N, 1) * (B, N, 256) → (B, 256)
  - 각 세그먼트의 중요도에 따른 가중 평균
```

**출력 shape**: `(B, 256)`

### 7. 분류기 (Classifier Head)
- **Layer 1**: Linear (256 → 128) + LayerNorm + ReLU + Dropout(0.3)
- **Layer 2**: Linear (128 → 3)
- **출력 shape**: `(B, 3)`

### 8. 손실 함수
- **타입**: CrossEntropyLoss
- **Class weights**: Balanced (클래스 불균형 해소)
- **Reduction**: Mean

## 모델 특징

### Late Fusion 방식
```
세그먼트별 처리:
각 세그먼트를 독립적으로 인코딩
         ↓
Attention Pooling:
학습된 가중치로 세그먼트 통합
         ↓
화자 단위 분류:
통합된 임베딩으로 심각도 예측
```

### 주요 장점

1. **세그먼트별 독립 인코딩**
   - 각 세그먼트의 특징을 충분히 학습
   - 병렬 처리로 효율적

2. **Attention 기반 통합**
   - 중요한 세그먼트에 높은 가중치 부여
   - 학습 가능한 가중치로 최적화

3. **사전학습 활용**
   - Single File 모델의 가중치 재사용
   - Transfer Learning으로 빠른 수렴

4. **유연한 세그먼트 수**
   - 화자마다 다른 세그먼트 수 처리
   - 동적 패딩 및 마스킹

## 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| Learning Rate | 1e-4 | Adam optimizer |
| Batch Size | 8 | 화자 단위 배치 |
| Max Epochs | 50 | 조기 종료 가능 |
| Max Segments | None | 화자당 최대 세그먼트 수 (None=전체) |
| Precision | 16-mixed | Mixed precision training |
| Freeze Encoder | True | 인코더 동결 여부 |

## 사전학습 모델 활용

### 1. 인코더 동결 모드 (권장)
```bash
python whisper_paragraph_speaker_fusion.py \
    --is_train \
    --pretrained_single_file_ckpt path/to/single_file_model.ckpt \
    --freeze_encoder
```
- Whisper Encoder + Post-processing Layer 동결
- Attention Pooling + Classifier만 학습
- 빠른 학습, 안정적 성능

### 2. Fine-tuning 모드
```bash
python whisper_paragraph_speaker_fusion.py \
    --is_train \
    --pretrained_single_file_ckpt path/to/single_file_model.ckpt
```
- 모든 레이어 학습
- 더 나은 성능 가능성
- 학습 시간 증가

## 데이터 처리

### 입력 데이터 구조
```python
{
    'speaker_id': 'SPK020',
    'severity': 1,
    'segments': [
        {'wav_file': 'SPK020_006_1_seg01.wav', ...},
        {'wav_file': 'SPK020_006_1_seg02.wav', ...},
        ...
    ]
}
```

### Collate 함수
- 배치 내 화자들의 세그먼트 수가 다름
- 최대 세그먼트 수에 맞춰 동적 패딩
- 실제 세그먼트 수(lengths)를 함께 전달

## 평가 지표

### Primary Metrics
- **Macro Accuracy**: 클래스별 균형 정확도
- **Micro Accuracy**: 전체 정확도

### Secondary Metrics
- **Macro F1 Score**
- **Micro F1 Score**
- **Confusion Matrix**
- **클래스별 정확도**

### 평가 단위
- **화자별 평가**: 각 화자의 여러 세그먼트를 통합하여 한 번 예측

## 파일 위치

- **모델 코드**: [whisper_paragraph_speaker_fusion.py](../training/speaker_fusion/whisper_paragraph_speaker_fusion.py)
- **기본 클래스**: [model_components.py](../model_components.py) - `BaseWhisperModel`, `AttentionPooling`
- **데이터셋**: [dataset.py](../dataset.py) - `SpeakerLevelParagraphDataset`

## 모델 비교

| 특징 | Single File Model | Speaker Fusion Model |
|------|------------------|---------------------|
| 입력 단위 | 파일별 | 화자별 (여러 세그먼트) |
| Fusion 방법 | 없음 | Attention Pooling |
| 평가 단위 | 파일별 | 화자별 |
| 학습 복잡도 | 낮음 | 높음 |
| 성능 | 기본 | 향상 가능 |
| 사전학습 | 직접 학습 | Single File 모델 활용 |
