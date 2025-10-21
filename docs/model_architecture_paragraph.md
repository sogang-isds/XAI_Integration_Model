# Whisper Paragraph Model 구조

## 모델 아키텍처 다이어그램 (상세)

```mermaid
flowchart TB
    subgraph Input["입력 레이어"]
        A[Audio Input<br/>Raw Waveform<br/>16kHz]
    end

    subgraph Preprocessing["전처리"]
        B[WhisperFeatureExtractor<br/>Mel Spectrogram 변환<br/>30초 고정 길이]
    end

    subgraph Encoder["Whisper Encoder"]
        C[WhisperModel Encoder<br/>openai/whisper-small<br/>Fine-tuning 가능]
    end

    subgraph PostProcessing["후처리 레이어"]
        D[WhisperPostProcessLayer]
        D1[Linear: 768 → 256]
        D2[LayerNorm<br/>256]
        D3[ReLU]
        D4[Dropout<br/>p=0.3]
        D5[Global Mean Pooling<br/>B, T, 256 → B, 256]
    end

    subgraph Classifier["분류기"]
        E[Classifier Head]
        E1[Linear: 256 → 128]
        E2[LayerNorm<br/>128]
        E3[ReLU]
        E4[Dropout<br/>p=0.3]
        E5[Linear: 128 → 3]
    end

    subgraph Output["출력"]
        F[Logits<br/>3 classes<br/>0: NORMAL<br/>1: MILD-MODERATE<br/>2: SEVERE]
    end

    subgraph Loss["손실 함수"]
        G[CrossEntropyLoss<br/>Class-weighted]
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
    E --> E1
    E1 --> E2
    E2 --> E3
    E3 --> E4
    E4 --> E5
    E5 --> F
    F --> G

    style Input fill:#e1f5ff
    style Preprocessing fill:#fff4e1
    style Encoder fill:#ffe1e1
    style PostProcessing fill:#e1ffe1
    style Classifier fill:#f0e1ff
    style Output fill:#ffe1f5
    style Loss fill:#fff0e1
```

---

## 단순화된 모델 구조도 (발표용)

### 전체 파이프라인 (PPT용)

```mermaid
flowchart LR
    A[음성 파일] --> B[Whisper<br/>Encoder]
    B --> C[후처리<br/>레이어]
    C --> D[분류기]
    D --> E[심각도<br/>예측]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#f3e5f5
    style D fill:#fce4ec
    style E fill:#fff9c4
```

### 단순화된 블록 다이어그램 (PPT용)

```mermaid
flowchart TB
    subgraph input["입력"]
        A[음성 신호<br/>16kHz]
    end

    subgraph feature["특징 추출"]
        B[Mel Spectrogram<br/>변환]
    end

    subgraph encoder["인코딩"]
        C[Whisper Encoder<br/>사전학습 모델]
    end

    subgraph pooling["차원 축소"]
        D[Global Mean Pooling<br/>시간 축 평균]
    end

    subgraph classify["분류"]
        E[분류기<br/>3-class]
    end

    subgraph output["출력"]
        F[정상<br/>경증<br/>중증]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    style input fill:#e1f5ff
    style feature fill:#fff4e1
    style encoder fill:#ffe1e1
    style pooling fill:#e1ffe1
    style classify fill:#f0e1ff
    style output fill:#ffe1f5
```

### 처리 흐름 (PPT용)

```mermaid
graph LR
    A["🎤<br/>음성"] --> B["🔊<br/>Mel<br/>Spectrogram"]
    B --> C["🧠<br/>Whisper<br/>Encoder"]
    C --> D["📊<br/>특징<br/>벡터"]
    D --> E["🎯<br/>분류기"]
    E --> F["✅<br/>심각도<br/>판정"]

    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style B fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style C fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style D fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style E fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    style F fill:#fff9c4,stroke:#f9a825,stroke-width:2px
```

## 모델 구성 요소 상세 설명

### 1. 입력 레이어
- **형식**: Raw Audio Waveform
- **샘플링 레이트**: 16kHz
- **입력 shape**: `(batch_size, audio_length)`

### 2. 전처리 (WhisperFeatureExtractor)
- **변환**: Raw audio → Mel Spectrogram
- **길이**: 30초 고정 (padding/truncation)
- **출력 shape**: `(batch_size, 80, 3000)`
  - 80: Mel filterbank 개수
  - 3000: 30초 * 100 frames/sec

### 3. Whisper Encoder
- **사전학습 모델**: `openai/whisper-small`
- **파라미터**: Fine-tuning 가능 (encoder.train())
- **Hidden size**: 768
- **출력 shape**: `(batch_size, T, 768)`
  - T: 시퀀스 길이 (time steps)

### 4. 후처리 레이어 (WhisperPostProcessLayer)
- **Linear Projection**: 768 → 256
- **Normalization**: LayerNorm (DDP 호환)
- **Activation**: ReLU
- **Regularization**: Dropout (p=0.3)
- **Pooling**: Global Mean Pooling (시간 축 평균)
- **출력 shape**: `(batch_size, 256)`

### 5. 분류기 (Classifier Head)
- **Layer 1**: Linear (256 → 128) + LayerNorm + ReLU + Dropout(0.3)
- **Layer 2**: Linear (128 → 3)
- **출력 shape**: `(batch_size, 3)`

### 6. 손실 함수
- **타입**: CrossEntropyLoss
- **Class weights**: Balanced (클래스 불균형 해소)
- **Reduction**: Mean

## 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| Learning Rate | 1e-4 | Adam optimizer |
| Batch Size | 8 | 단일 GPU 기준 |
| Max Epochs | 50 | 조기 종료 가능 |
| Precision | 16-mixed | Mixed precision training |
| Gradient Clipping | 1.0 | 그래디언트 클리핑 |

## 평가 지표

### Primary Metrics
- **Macro Accuracy**: 클래스별 균형 정확도
- **Micro Accuracy**: 전체 정확도

### Secondary Metrics
- **Macro F1 Score**
- **Micro F1 Score**
- **Confusion Matrix**
- **클래스별 정확도**

## 데이터셋 구조

```
AUDIO_DATA_HOME/split/006_segments/
├── train_006_segments_complete.json
├── valid_006_segments_complete.json
└── test_006_segments_complete.json
```

## 모델 특징

### 장점
1. **사전학습 활용**: Whisper의 강력한 음성 인코딩 능력 활용
2. **Fine-tuning**: Task-specific 성능 향상
3. **DDP 호환**: 멀티 GPU 학습 지원
4. **Class Weight**: 불균형 데이터셋 대응

### 주요 설정
- **Encoder**: Fine-tuning 가능 (requires_grad=True)
- **Decoder**: 사용 안 함 (requires_grad=False)
- **Normalization**: LayerNorm (멀티 GPU 환경 안정성)
- **Pooling**: Global Mean Pooling (시간 축 통합)

## 파일 위치

- **모델 코드**: [whisper_paragraph_model.py](../training/single_file/whisper_paragraph_model.py)
- **기본 클래스**: [model_components.py](../model_components.py)
- **데이터셋**: [dataset.py](../dataset.py)
