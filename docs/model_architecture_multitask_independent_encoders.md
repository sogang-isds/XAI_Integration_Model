# Multi-Task Speaker Fusion Model (Independent Encoders) 구조

## 모델 아키텍처 다이어그램 (상세)

```mermaid
flowchart TB
    subgraph Input["입력 레이어 (화자별 Multi-Task)"]
        A1[Paragraph Segments<br/>N개 세그먼트]
        A2[DDK Tasks<br/>4개 파일<br/>퍼, 터, 커, 퍼터커]
        A3[MPT Tasks<br/>3개 파일<br/>아, 이, 우]
    end

    subgraph Encoder1["Paragraph Whisper Encoder"]
        E1[Paragraph Encoder<br/>독립적 학습<br/>문단 읽기 특화]
        P1[Post-Processing<br/>768 → 256]
    end

    subgraph Encoder2["DDK Whisper Encoder"]
        E2[DDK Encoder<br/>독립적 학습<br/>조음 운동 특화]
        P2[Post-Processing<br/>768 → 256]
    end

    subgraph Encoder3["MPT Whisper Encoder"]
        E3[MPT Encoder<br/>독립적 학습<br/>발성 지속 특화]
        P3[Post-Processing<br/>768 → 256]
    end

    subgraph Task1["Paragraph Processing"]
        T1_1[세그먼트별 인코딩<br/>B*N → B, N, 256]
        T1_2[Attention Pooling<br/>Paragraph]
        T1_3[Task Embedding<br/>B, 256]
    end

    subgraph Task2["DDK Processing"]
        T2_1[4개 태스크 인코딩<br/>B*4 → B, 4, 256]
        T2_2[Attention Pooling<br/>DDK]
        T2_3[Task Embedding<br/>B, 256]
    end

    subgraph Task3["MPT Processing"]
        T3_1[3개 태스크 인코딩<br/>B*3 → B, 3, 256]
        T3_2[Attention Pooling<br/>MPT]
        T3_3[Task Embedding<br/>B, 256]
    end

    subgraph Fusion["Multi-Task Fusion"]
        F1[Concatenation<br/>B, 768]
        F2[Fusion Layer<br/>Linear: 768 → 256<br/>ReLU + Dropout]
        F3[통합 임베딩<br/>B, 256]
    end

    subgraph Classifier["분류기"]
        C[Classifier Head<br/>256 → 128 → 3]
    end

    subgraph Output["출력"]
        O[심각도 예측<br/>0: NORMAL<br/>1: MILD-MODERATE<br/>2: SEVERE]
    end

    A1 --> E1
    E1 --> P1
    P1 --> T1_1
    T1_1 --> T1_2
    T1_2 --> T1_3

    A2 --> E2
    E2 --> P2
    P2 --> T2_1
    T2_1 --> T2_2
    T2_2 --> T2_3

    A3 --> E3
    E3 --> P3
    P3 --> T3_1
    T3_1 --> T3_2
    T3_2 --> T3_3

    T1_3 --> F1
    T2_3 --> F1
    T3_3 --> F1

    F1 --> F2
    F2 --> F3
    F3 --> C
    C --> O

    style Input fill:#e1f5ff
    style Encoder1 fill:#e8f5e9
    style Encoder2 fill:#f3e5f5
    style Encoder3 fill:#fff3e0
    style Task1 fill:#c8e6c9
    style Task2 fill:#e1bee7
    style Task3 fill:#ffe0b2
    style Fusion fill:#fce4ec
    style Classifier fill:#f0e1ff
    style Output fill:#fff9c4
```

---

## 단순화된 모델 구조도 (발표용)

### 전체 파이프라인 - 세로 버전 (PPT용)

```mermaid
flowchart TB
    subgraph inputs["입력"]
        A1["Paragraph<br/>세그먼트"]
        A2["DDK<br/>태스크"]
        A3["MPT<br/>태스크"]
    end

    subgraph encoders["3개 독립 Whisper Encoder"]
        B1["Encoder 1<br/>Paragraph 특화"]
        B2["Encoder 2<br/>DDK 특화"]
        B3["Encoder 3<br/>MPT 특화"]
    end

    subgraph attention["Attention Pooling"]
        C1["Attention 1"]
        C2["Attention 2"]
        C3["Attention 3"]
    end

    subgraph fusion["Fusion"]
        D["Concat<br/>+<br/>FC Layer"]
    end

    subgraph output["출력"]
        E["분류기"]
        F["심각도<br/>예측"]
    end

    A1 --> B1
    A2 --> B2
    A3 --> B3

    B1 --> C1
    B2 --> C2
    B3 --> C3

    C1 --> D
    C2 --> D
    C3 --> D

    D --> E
    E --> F

    style inputs fill:#e3f2fd
    style encoders fill:#fff3e0
    style B1 fill:#c8e6c9
    style B2 fill:#e1bee7
    style B3 fill:#ffe0b2
    style attention fill:#e8f5e9
    style fusion fill:#fce4ec
    style output fill:#f3e5f5
```

### 전체 파이프라인 - 가로 버전 (PPT용)

```mermaid
flowchart LR
    A1[Paragraph<br/>세그먼트] --> B1[Whisper<br/>Encoder 1<br/>Paragraph]
    A2[DDK<br/>태스크] --> B2[Whisper<br/>Encoder 2<br/>DDK]
    A3[MPT<br/>태스크] --> B3[Whisper<br/>Encoder 3<br/>MPT]

    B1 --> C[태스크별<br/>Attention<br/>Pooling]
    B2 --> C
    B3 --> C

    C --> D[Multi-Task<br/>Fusion]
    D --> E[분류기]
    E --> F[심각도<br/>예측]

    style A1 fill:#e8f5e9
    style A2 fill:#f3e5f5
    style A3 fill:#fff3e0
    style B1 fill:#c8e6c9
    style B2 fill:#e1bee7
    style B3 fill:#ffe0b2
    style C fill:#e8f5e9
    style D fill:#fce4ec
    style E fill:#f3e5f5
    style F fill:#fff9c4
```

### 3개 인코더 상세 흐름도 (PPT용)

```mermaid
flowchart TB
    subgraph task1["Task 1: Paragraph"]
        direction TB
        P_IN["📖 문단 읽기<br/>N개 세그먼트"]
        P_ENC["🧠 Paragraph Encoder<br/>자연스러운 발화 특화<br/>억양, 리듬, 유창성"]
        P_ATT["⚡ Attention Pooling<br/>중요 세그먼트 가중치"]
        P_OUT["256-dim<br/>임베딩"]

        P_IN --> P_ENC --> P_ATT --> P_OUT
    end

    subgraph task2["Task 2: DDK"]
        direction TB
        D_IN["🗣️ 조음 운동<br/>퍼, 터, 커, 퍼터커"]
        D_ENC["🧠 DDK Encoder<br/>조음 운동 특화<br/>속도, 정확성, 일관성"]
        D_ATT["⚡ Attention Pooling<br/>중요 태스크 가중치"]
        D_OUT["256-dim<br/>임베딩"]

        D_IN --> D_ENC --> D_ATT --> D_OUT
    end

    subgraph task3["Task 3: MPT"]
        direction TB
        M_IN["🎵 발성 지속<br/>아, 이, 우"]
        M_ENC["🧠 MPT Encoder<br/>발성 지속 특화<br/>안정성, 지속시간"]
        M_ATT["⚡ Attention Pooling<br/>중요 태스크 가중치"]
        M_OUT["256-dim<br/>임베딩"]

        M_IN --> M_ENC --> M_ATT --> M_OUT
    end

    subgraph combine["Multi-Task Fusion"]
        direction TB
        CONCAT["🔀 Concatenation<br/>768-dim"]
        FC["📊 FC Layer<br/>768 → 256"]

        CONCAT --> FC
    end

    subgraph result["최종 분류"]
        CLS["🎯 Classifier<br/>256 → 128 → 3"]
        PRED["✅ 심각도 예측<br/>정상/경증/중증"]

        CLS --> PRED
    end

    P_OUT --> CONCAT
    D_OUT --> CONCAT
    M_OUT --> CONCAT

    FC --> CLS

    style task1 fill:#e8f5e9,stroke:#388e3c,stroke-width:3px
    style task2 fill:#f3e5f5,stroke:#7b1fa2,stroke-width:3px
    style task3 fill:#fff3e0,stroke:#f57c00,stroke-width:3px
    style combine fill:#fce4ec,stroke:#c2185b,stroke-width:3px
    style result fill:#e1f5fe,stroke:#0277bd,stroke-width:3px
```

### Independent Encoders 메커니즘 (PPT용)

```mermaid
flowchart TB
    subgraph inputs["입력 (화자별)"]
        I1["📖 Paragraph<br/>N개 세그먼트"]
        I2["🗣️ DDK<br/>4개 태스크"]
        I3["🎵 MPT<br/>3개 태스크"]
    end

    subgraph encoders["독립적인 인코더"]
        ENC1["Paragraph<br/>Encoder<br/>문단 읽기 특화"]
        ENC2["DDK<br/>Encoder<br/>조음 운동 특화"]
        ENC3["MPT<br/>Encoder<br/>발성 지속 특화"]
    end

    subgraph attention["태스크별 Attention Pooling"]
        ATT1["Attention<br/>Paragraph<br/>→ 256-dim"]
        ATT2["Attention<br/>DDK<br/>→ 256-dim"]
        ATT3["Attention<br/>MPT<br/>→ 256-dim"]
    end

    subgraph fusion["Fusion Layer"]
        CONCAT["Concatenate<br/>768-dim"]
        FC["FC Layer<br/>768 → 256"]
    end

    subgraph output["분류"]
        CLS["Classifier"]
        PRED["정상/경증/중증"]
    end

    I1 --> ENC1
    I2 --> ENC2
    I3 --> ENC3

    ENC1 --> ATT1
    ENC2 --> ATT2
    ENC3 --> ATT3

    ATT1 --> CONCAT
    ATT2 --> CONCAT
    ATT3 --> CONCAT

    CONCAT --> FC
    FC --> CLS
    CLS --> PRED

    style inputs fill:#e1f5ff
    style encoders fill:#fff3e0
    style attention fill:#e8f5e9
    style fusion fill:#fce4ec
    style output fill:#fff9c4
```

### 공유 인코더 vs 독립 인코더 비교 (PPT용)

```mermaid
flowchart TB
    subgraph shared["공유 인코더 모델"]
        S1["Paragraph<br/>DDK<br/>MPT"] --> S2["1개 공유<br/>Encoder"] --> S3["3개 Attention"] --> S4["Fusion"] --> S5["예측"]
    end

    subgraph independent["독립 인코더 모델"]
        I1["Paragraph"] --> I2A["Encoder 1<br/>특화"]
        I1B["DDK"] --> I2B["Encoder 2<br/>특화"]
        I1C["MPT"] --> I2C["Encoder 3<br/>특화"]
        I2A --> I3["3개 Attention"]
        I2B --> I3
        I2C --> I3
        I3 --> I4["Fusion"] --> I5["예측"]
    end

    style shared fill:#ffebee
    style independent fill:#e8f5e9
    style S2 fill:#fff9c4
    style I2A fill:#c8e6c9
    style I2B fill:#e1bee7
    style I2C fill:#ffe0b2
```

### 태스크별 특화 인코더 (PPT용)

```mermaid
flowchart LR
    subgraph para["Paragraph 인코더"]
        P1["문단 읽기<br/>자연스러운<br/>발화 패턴"]
    end

    subgraph ddk["DDK 인코더"]
        D1["조음 운동<br/>속도/정확성<br/>특징 추출"]
    end

    subgraph mpt["MPT 인코더"]
        M1["발성 지속<br/>음성 안정성<br/>특징 추출"]
    end

    subgraph result["결과"]
        R["태스크별<br/>최적화된<br/>특징 벡터"]
    end

    P1 --> R
    D1 --> R
    M1 --> R

    style para fill:#e8f5e9
    style ddk fill:#f3e5f5
    style mpt fill:#fff3e0
    style result fill:#fff9c4
```

### 단순화된 블록 다이어그램 (PPT용)

```mermaid
graph LR
    A["🎤<br/>Multi-Task<br/>음성"] --> B["🧠🧠🧠<br/>3개 독립<br/>Encoder"]
    B --> C["⚡<br/>Attention<br/>Pooling"]
    C --> D["🔀<br/>Fusion<br/>Layer"]
    D --> E["🎯<br/>분류기"]
    E --> F["✅<br/>심각도<br/>판정"]

    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style B fill:#fff3e0,stroke:#f57c00,stroke-width:3px
    style C fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style D fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    style E fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style F fill:#fff9c4,stroke:#f9a825,stroke-width:2px
```

---

## 모델 구성 요소 상세 설명

### 1. 입력 레이어 (동일)

#### Paragraph Task
- **형식**: 화자의 여러 세그먼트 오디오
- **세그먼트 수**: 가변 (max_segments까지)
- **입력 shape**: `(batch_size, num_segments, audio_length)`

#### DDK Task
- **태스크 수**: 4개 고정 (퍼, 터, 커, 퍼터커)
- **입력 shape**: `(batch_size, 4, audio_length)`

#### MPT Task
- **태스크 수**: 3개 고정 (아, 이, 우)
- **입력 shape**: `(batch_size, 3, audio_length)`

### 2. 독립적인 Whisper Encoder (핵심 차별점)

#### Paragraph Whisper Encoder
- **사전학습**: `openai/whisper-small`
- **특화**: Paragraph Speaker Fusion 모델에서 가중치 로드
- **기능**: 문단 읽기 태스크에 특화된 특징 추출
- **출력**: `(B*N_para, T, 768)`

#### DDK Whisper Encoder
- **사전학습**: `openai/whisper-small`
- **특화**: DDK Speaker Fusion 모델에서 가중치 로드
- **기능**: 조음 운동 태스크에 특화된 특징 추출
- **출력**: `(B*4, T, 768)`

#### MPT Whisper Encoder
- **사전학습**: `openai/whisper-small`
- **특화**: MPT Speaker Fusion 모델에서 가중치 로드
- **기능**: 발성 지속 태스크에 특화된 특징 추출
- **출력**: `(B*3, T, 768)`

### 3. 태스크별 후처리 레이어

각 인코더마다 독립적인 WhisperPostProcessLayer 사용:
- **Paragraph Post-Processing**: 768 → 256
- **DDK Post-Processing**: 768 → 256
- **MPT Post-Processing**: 768 → 256

### 4. 태스크별 Attention Pooling (동일)

#### Paragraph Attention Pooling
- **입력**: `(B, N_para, 256)` - N_para는 가변
- **출력**: `(B, 256)` - Paragraph Task Embedding

#### DDK Attention Pooling
- **입력**: `(B, 4, 256)` - 4개 태스크 고정
- **출력**: `(B, 256)` - DDK Task Embedding

#### MPT Attention Pooling
- **입력**: `(B, 3, 256)` - 3개 태스크 고정
- **출력**: `(B, 256)` - MPT Task Embedding

### 5. Multi-Task Fusion Layer (동일)

#### Concatenation
- **입력**: 3개 태스크 임베딩 `(B, 256)` × 3
- **출력**: `(B, 768)` - 3개 임베딩 연결

#### Fusion Layer
```python
Sequential(
    Linear(768, 256),
    ReLU(),
    Dropout(0.1)
)
```

### 6. 분류기 (동일)
- **입력**: `(B, 256)` - 통합 임베딩
- **출력**: `(B, 3)` - 3-class logits

---

## 핵심 차별점: 공유 인코더 vs 독립 인코더

### 공유 인코더 모델
```
모든 태스크 → 1개 공유 Whisper Encoder → 특징 추출
```

**장점:**
- ✅ 파라미터 효율적 (메모리 절약)
- ✅ 태스크 간 지식 공유
- ✅ 빠른 추론 속도

**단점:**
- ❌ 태스크별 특화 학습 제한
- ❌ 태스크 간 간섭 가능성

### 독립 인코더 모델 (본 모델)
```
Paragraph → Paragraph Encoder (특화) → 특징 추출
DDK → DDK Encoder (특화) → 특징 추출
MPT → MPT Encoder (특화) → 특징 추출
```

**장점:**
- ✅ **태스크별 특화된 특징 추출**
- ✅ **사전학습 모델의 가중치 완전 보존**
- ✅ 태스크 간 간섭 없음
- ✅ 각 태스크의 고유 특성 보존

**단점:**
- ❌ 메모리 사용량 3배 증가
- ❌ 추론 속도 감소
- ❌ 파라미터 수 증가

---

## 모델 특징

### 1. 태스크별 특화 학습

각 인코더는 해당 태스크에 최적화된 특징을 학습:

| 인코더 | 특화 태스크 | 학습 특징 |
|-------|-----------|---------|
| Paragraph | 문단 읽기 | 자연스러운 발화 패턴, 억양, 리듬 |
| DDK | 조음 운동 | 빠른 조음 속도, 정확성, 일관성 |
| MPT | 발성 지속 | 음성 안정성, 지속 시간, 호흡 제어 |

### 2. 사전학습 가중치 완전 활용

```python
# Paragraph Encoder: Paragraph Speaker Fusion 모델 가중치
paragraph_whisper_model ← pretrained_paragraph_ckpt

# DDK Encoder: DDK Speaker Fusion 모델 가중치
ddk_whisper_model ← pretrained_ddk_ckpt

# MPT Encoder: MPT Speaker Fusion 모델 가중치
mpt_whisper_model ← pretrained_mpt_ckpt
```

### 3. 계층적 Fusion

- **Level 1**: 세그먼트/파일 단위 Attention (태스크별 독립 인코더)
- **Level 2**: 태스크 단위 Fusion (Concatenation + FC)

---

## 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| Learning Rate | 1e-4 | Adam optimizer |
| Batch Size | 8 | 화자 단위 배치 |
| Max Epochs | 50 | 조기 종료 가능 |
| Max Segments | None | Paragraph 세그먼트 최대 개수 |
| Precision | 16-mixed | Mixed precision training |
| Freeze Encoder | False | 3개 인코더 동결 여부 |

---

## 사전학습 모델 활용 전략

### 1. From Scratch (비권장)
```bash
python whisper_multitask_speaker_fusion_independent_encoders.py \
    --is_train \
    --model_architecture multitask_independent_encoders \
    --max_segments 10
```
- 3개 인코더를 모두 처음부터 학습
- 매우 오랜 학습 시간 필요

### 2. 사전학습 + 인코더 동결 (강력 권장)
```bash
python whisper_multitask_speaker_fusion_independent_encoders.py \
    --is_train \
    --model_architecture multitask_independent_encoders_freeze \
    --max_segments 10 \
    --pretrained_paragraph_ckpt path/to/paragraph_model.ckpt \
    --pretrained_ddk_ckpt path/to/ddk_model.ckpt \
    --pretrained_mpt_ckpt path/to/mpt_model.ckpt \
    --freeze_encoder
```
- 3개 태스크별 Speaker Fusion 모델에서 가중치 로드
- 모든 인코더 동결
- **Fusion Layer + Classifier만 학습**
- 빠른 학습, 최고 성능 기대

### 3. 사전학습 + Fine-tuning
```bash
python whisper_multitask_speaker_fusion_independent_encoders.py \
    --is_train \
    --model_architecture multitask_independent_encoders_finetune \
    --max_segments 10 \
    --pretrained_paragraph_ckpt path/to/paragraph_model.ckpt \
    --pretrained_ddk_ckpt path/to/ddk_model.ckpt \
    --pretrained_mpt_ckpt path/to/mpt_model.ckpt
```
- 3개 태스크별 가중치 로드
- 모든 레이어 학습
- 추가 성능 향상 가능

---

## 메모리 사용량 비교

### 공유 인코더 모델
```
Whisper Encoder: ~244M parameters
Post-Processing: ~197K parameters
Total: ~244M parameters
```

### 독립 인코더 모델
```
Paragraph Encoder: ~244M parameters
DDK Encoder: ~244M parameters
MPT Encoder: ~244M parameters
Post-Processing (×3): ~591K parameters
Total: ~732M parameters (3배)
```

---

## 모델 비교 표

| 특징 | 공유 인코더 | 독립 인코더 (본 모델) |
|------|------------|---------------------|
| 인코더 수 | 1개 | **3개** |
| 파라미터 수 | ~244M | **~732M (3배)** |
| 메모리 사용량 | 기준 | **3배** |
| 태스크 특화 | 제한적 | **최대** |
| 사전학습 활용 | 부분적 | **완전** |
| 태스크 간섭 | 가능 | **없음** |
| 학습 복잡도 | 낮음 | 높음 |
| 추론 속도 | 빠름 | 느림 |
| 성능 잠재력 | 높음 | **매우 높음** |

---

## 언제 사용해야 하는가?

### 독립 인코더 모델 사용 권장 상황:
- ✅ **메모리가 충분한 경우** (GPU RAM ≥ 16GB)
- ✅ **최고 성능이 중요한 경우**
- ✅ **태스크별 사전학습 모델이 있는 경우**
- ✅ **태스크 특성이 매우 다른 경우**
- ✅ **추론 속도보다 정확도가 중요한 경우**

### 공유 인코더 모델 사용 권장 상황:
- ✅ 메모리가 제한적인 경우 (GPU RAM < 16GB)
- ✅ 빠른 추론 속도가 필요한 경우
- ✅ 실시간 애플리케이션
- ✅ 엣지 디바이스 배포

---

## 파일 위치

- **모델 코드**: [whisper_multitask_speaker_fusion_independent_encoders.py](../training/speaker_fusion/whisper_multitask_speaker_fusion_independent_encoders.py)
- **기본 클래스**: [model_components.py](../model_components.py) - `BaseWhisperModel`, `AttentionPooling`, `WhisperPostProcessLayer`
- **데이터셋**: [dataset.py](../dataset.py) - `MultiTaskFusionDataset`

---

## 핵심 요약

### 독립 인코더 모델의 핵심 아이디어

```
각 태스크는 고유한 특성을 가지고 있다
         ↓
태스크별로 특화된 인코더를 사용하면
각 태스크의 특성을 최대한 보존할 수 있다
         ↓
사전학습된 태스크별 모델의 가중치를
완전히 활용하여 최고 성능 달성
```

### 주요 장점
1. **태스크별 최적화**: 각 인코더가 해당 태스크에 특화
2. **사전학습 완전 활용**: 3개 태스크별 모델의 학습 결과 100% 활용
3. **간섭 없음**: 태스크 간 파라미터 공유로 인한 간섭 제거
4. **최고 성능**: 가장 높은 성능 잠재력
