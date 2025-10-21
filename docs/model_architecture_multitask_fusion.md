# Multi-Task Speaker Fusion Model 구조

## 모델 아키텍처 다이어그램 (상세)

```mermaid
flowchart TB
    subgraph Input["입력 레이어 (화자별 Multi-Task)"]
        A1[Paragraph Segments<br/>N개 세그먼트]
        A2[DDK Tasks<br/>4개 파일<br/>퍼, 터, 커, 퍼터커]
        A3[MPT Tasks<br/>3개 파일<br/>아, 이, 우]
    end

    subgraph Encoder["Whisper Encoder (공유)"]
        E[WhisperModel Encoder<br/>openai/whisper-small<br/>모든 태스크 공유]
    end

    subgraph PostProcess["후처리 레이어 (공유)"]
        P[WhisperPostProcessLayer<br/>768 → 256]
    end

    subgraph Task1["Paragraph Task Processing"]
        T1_1[세그먼트별 인코딩<br/>B*N → B, N, 256]
        T1_2[Attention Pooling<br/>Paragraph]
        T1_3[Task Embedding<br/>B, 256]
    end

    subgraph Task2["DDK Task Processing"]
        T2_1[4개 태스크 인코딩<br/>B*4 → B, 4, 256]
        T2_2[Attention Pooling<br/>DDK]
        T2_3[Task Embedding<br/>B, 256]
    end

    subgraph Task3["MPT Task Processing"]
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

    A1 --> E
    A2 --> E
    A3 --> E

    E --> P

    P --> T1_1
    T1_1 --> T1_2
    T1_2 --> T1_3

    P --> T2_1
    T2_1 --> T2_2
    T2_2 --> T2_3

    P --> T3_1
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
    style Encoder fill:#ffe1e1
    style PostProcess fill:#fff4e1
    style Task1 fill:#e8f5e9
    style Task2 fill:#f3e5f5
    style Task3 fill:#fff3e0
    style Fusion fill:#fce4ec
    style Classifier fill:#f0e1ff
    style Output fill:#fff9c4
```

---

## 단순화된 모델 구조도 (발표용)

### 전체 파이프라인 (PPT용)

```mermaid
flowchart LR
    A["화자 음성<br/>3가지 태스크<br/>Paragraph + DDK + MPT"] --> B["공유<br/>Whisper<br/>Encoder"]
    B --> C["태스크별<br/>Attention<br/>Pooling"]
    C --> D["Multi-Task<br/>Fusion"]
    D --> E["분류기"]
    E --> F["심각도<br/>예측"]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#e8f5e9
    style D fill:#fce4ec
    style E fill:#f3e5f5
    style F fill:#fff9c4
```

### Multi-Task Fusion 메커니즘 (PPT용)

```mermaid
flowchart TB
    subgraph inputs["입력 (화자별)"]
        I1["📖 Paragraph<br/>N개 세그먼트"]
        I2["🗣️ DDK<br/>4개 태스크"]
        I3["🎵 MPT<br/>3개 태스크"]
    end

    subgraph encoding["공유 인코더"]
        ENC["Whisper Encoder<br/>사전학습 모델"]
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

    I1 --> ENC
    I2 --> ENC
    I3 --> ENC

    ENC --> ATT1
    ENC --> ATT2
    ENC --> ATT3

    ATT1 --> CONCAT
    ATT2 --> CONCAT
    ATT3 --> CONCAT

    CONCAT --> FC
    FC --> CLS
    CLS --> PRED

    style inputs fill:#e1f5ff
    style encoding fill:#ffe1e1
    style attention fill:#e8f5e9
    style fusion fill:#fce4ec
    style output fill:#fff9c4
```

### 태스크별 처리 과정 (PPT용)

```mermaid
flowchart TB
    subgraph para["Paragraph Task"]
        P1["세그먼트 1<br/>세그먼트 2<br/>...<br/>세그먼트 N"]
        P2["Attention<br/>Pooling"]
        P3["임베딩<br/>256-dim"]
    end

    subgraph ddk["DDK Task"]
        D1["퍼<br/>터<br/>커<br/>퍼터커"]
        D2["Attention<br/>Pooling"]
        D3["임베딩<br/>256-dim"]
    end

    subgraph mpt["MPT Task"]
        M1["아<br/>이<br/>우"]
        M2["Attention<br/>Pooling"]
        M3["임베딩<br/>256-dim"]
    end

    subgraph combine["통합"]
        FUSE["Fusion<br/>768 → 256"]
    end

    P1 --> P2 --> P3
    D1 --> D2 --> D3
    M1 --> M2 --> M3

    P3 --> FUSE
    D3 --> FUSE
    M3 --> FUSE

    style para fill:#e8f5e9
    style ddk fill:#f3e5f5
    style mpt fill:#fff3e0
    style combine fill:#fce4ec
```

### 단순화된 블록 다이어그램 (PPT용)

```mermaid
graph LR
    A["🎤<br/>Multi-Task<br/>음성"] --> B["🧠<br/>공유<br/>Encoder"]
    B --> C["⚡<br/>Attention<br/>Pooling"]
    C --> D["🔀<br/>Fusion<br/>Layer"]
    D --> E["🎯<br/>분류기"]
    E --> F["✅<br/>심각도<br/>판정"]

    style A fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    style B fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    style C fill:#e8f5e9,stroke:#388e3c,stroke-width:2px
    style D fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    style E fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    style F fill:#fff9c4,stroke:#f9a825,stroke-width:2px
```

### 모델 비교 (PPT용)

```mermaid
flowchart TB
    subgraph single["Single Task Model"]
        SF1["1개 태스크<br/>Paragraph만"] --> SF2["Whisper Encoder"] --> SF3["Attention Pooling"] --> SF4["분류기"] --> SF5["예측"]
    end

    subgraph multi["Multi-Task Fusion Model"]
        MF1["3개 태스크<br/>Para + DDK + MPT"] --> MF2["공유 Encoder"] --> MF3["3개 Attention"] --> MF4["Fusion Layer"] --> MF5["분류기"] --> MF6["예측"]
    end

    style single fill:#ffebee
    style multi fill:#e8f5e9
    style MF4 fill:#fff9c4
```

---

## 모델 구성 요소 상세 설명

### 1. 입력 레이어 (화자별 Multi-Task)

#### Paragraph Task
- **형식**: 화자의 여러 세그먼트 오디오
- **세그먼트 수**: 가변 (max_segments까지)
- **입력 shape**: `(batch_size, num_segments, audio_length)`

#### DDK Task (Diadochokinetic)
- **태스크 수**: 4개 고정
  - Task 002: /퍼/
  - Task 003: /터/
  - Task 004: /커/
  - Task 005: /퍼터커/
- **입력 shape**: `(batch_size, 4, audio_length)`

#### MPT Task (Maximum Phonation Time)
- **태스크 수**: 3개 고정
  - Task 001: /아/
  - Task 007: /이/
  - Task 008: /우/
- **입력 shape**: `(batch_size, 3, audio_length)`

### 2. 공유 Whisper Encoder
- **사전학습 모델**: `openai/whisper-small`
- **특징**: 모든 태스크가 동일한 인코더 공유
- **장점**:
  - 파라미터 효율성
  - 태스크 간 지식 공유
  - 일관된 특징 추출

### 3. 공유 후처리 레이어
- **WhisperPostProcessLayer**: 768 → 256
- **모든 태스크에서 동일하게 사용**

### 4. 태스크별 Attention Pooling

#### Paragraph Attention Pooling
- **입력**: `(B, N_para, 256)` - N_para는 가변
- **출력**: `(B, 256)` - Paragraph Task Embedding
- **기능**: 여러 세그먼트를 가중 평균으로 통합

#### DDK Attention Pooling
- **입력**: `(B, 4, 256)` - 4개 태스크 고정
- **출력**: `(B, 256)` - DDK Task Embedding
- **기능**: 4개 DDK 태스크를 가중 평균으로 통합

#### MPT Attention Pooling
- **입력**: `(B, 3, 256)` - 3개 태스크 고정
- **출력**: `(B, 256)` - MPT Task Embedding
- **기능**: 3개 MPT 태스크를 가중 평균으로 통합

### 5. Multi-Task Fusion Layer

#### Concatenation
- **입력**:
  - Paragraph Embedding: `(B, 256)`
  - DDK Embedding: `(B, 256)`
  - MPT Embedding: `(B, 256)`
- **출력**: `(B, 768)` - 3개 임베딩 연결

#### Fusion Layer
```python
Sequential(
    Linear(768, 256),
    ReLU(),
    Dropout(0.1)
)
```
- **기능**: 3개 태스크 임베딩을 통합하여 256차원으로 압축

### 6. 분류기
- **입력**: `(B, 256)` - 통합 임베딩
- **출력**: `(B, 3)` - 3-class logits
- **구조**:
  - Linear: 256 → 128
  - LayerNorm + ReLU + Dropout(0.3)
  - Linear: 128 → 3

### 7. 손실 함수
- **타입**: CrossEntropyLoss
- **Class weights**: Balanced (클래스 불균형 해소)

---

## 모델 특징

### Multi-Task Learning 방식
```
화자 입력:
  ├─ Paragraph (N개 세그먼트)
  ├─ DDK (4개 태스크)
  └─ MPT (3개 태스크)
         ↓
공유 Whisper Encoder
         ↓
태스크별 Attention Pooling
         ↓
Multi-Task Fusion
         ↓
화자 단위 분류
```

### 주요 장점

1. **다양한 음성 태스크 통합**
   - 문단 읽기: 자연스러운 발화 패턴
   - DDK: 조음 운동 능력
   - MPT: 발성 지속 능력

2. **공유 인코더 활용**
   - 파라미터 효율성 향상
   - 태스크 간 상호 보완

3. **계층적 Attention 구조**
   - 세그먼트/파일 단위 중요도 학습
   - 태스크별 특화된 Attention

4. **사전학습 모델 활용**
   - 태스크별 Speaker Fusion 모델에서 가중치 로드
   - Transfer Learning으로 빠른 수렴

5. **유연한 세그먼트 수**
   - Paragraph는 가변 세그먼트 수 처리
   - DDK/MPT는 고정된 태스크 수

---

## 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| Learning Rate | 1e-4 | Adam optimizer |
| Batch Size | 8 | 화자 단위 배치 |
| Max Epochs | 50 | 조기 종료 가능 |
| Max Segments | None | Paragraph 세그먼트 최대 개수 |
| Precision | 16-mixed | Mixed precision training |
| Freeze Encoder | False | 인코더 동결 여부 |

---

## 사전학습 모델 활용

### 1. From Scratch 학습
```bash
python whisper_multitask_speaker_fusion.py \
    --is_train \
    --model_architecture multitask_fusion_scratch \
    --max_segments 10
```
- 사전학습 없이 처음부터 학습
- 모든 레이어 학습
- 충분한 epoch 필요

### 2. 사전학습 + 인코더 동결 (권장)
```bash
python whisper_multitask_speaker_fusion.py \
    --is_train \
    --model_architecture multitask_fusion_freeze \
    --max_segments 10 \
    --pretrained_paragraph_ckpt path/to/paragraph_model.ckpt \
    --pretrained_ddk_ckpt path/to/ddk_model.ckpt \
    --pretrained_mpt_ckpt path/to/mpt_model.ckpt \
    --freeze_encoder
```
- 태스크별 Speaker Fusion 모델에서 가중치 로드
- Whisper Encoder 동결
- Fusion Layer + Classifier만 학습
- 빠른 학습, 안정적 성능

### 3. 사전학습 + Fine-tuning
```bash
python whisper_multitask_speaker_fusion.py \
    --is_train \
    --model_architecture multitask_fusion_finetune \
    --max_segments 10 \
    --pretrained_paragraph_ckpt path/to/paragraph_model.ckpt \
    --pretrained_ddk_ckpt path/to/ddk_model.ckpt \
    --pretrained_mpt_ckpt path/to/mpt_model.ckpt
```
- 태스크별 Speaker Fusion 모델에서 가중치 로드
- 모든 레이어 학습
- 더 나은 성능 가능성

---

## 데이터 처리

### 입력 데이터 구조
```python
{
    'speaker_id': 'SPK020',
    'severity': 1,
    'paragraph_segments': [
        {'wav_file': 'SPK020_006_1_seg01.wav', ...},
        {'wav_file': 'SPK020_006_1_seg02.wav', ...},
        ...
    ],
    'ddk_tasks': {
        '002': {'wav_file': 'SPK020_002_1.wav', ...},
        '003': {'wav_file': 'SPK020_003_1.wav', ...},
        '004': {'wav_file': 'SPK020_004_1.wav', ...},
        '005': {'wav_file': 'SPK020_005_1.wav', ...}
    },
    'mpt_tasks': {
        '001': {'wav_file': 'SPK020_001_1.wav', ...},
        '007': {'wav_file': 'SPK020_007_1.wav', ...},
        '008': {'wav_file': 'SPK020_008_1.wav', ...}
    }
}
```

### Collate 함수
- Paragraph: 세그먼트 수가 다르므로 동적 패딩
- DDK/MPT: 고정된 태스크 수로 배치 스택
- 실제 세그먼트 수(lengths)를 함께 전달

---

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
- **화자별 평가**: 각 화자의 모든 태스크를 통합하여 한 번 예측

---

## 파일 위치

- **모델 코드**: [whisper_multitask_speaker_fusion.py](../training/speaker_fusion/whisper_multitask_speaker_fusion.py)
- **기본 클래스**: [model_components.py](../model_components.py) - `BaseWhisperModel`, `AttentionPooling`
- **데이터셋**: [dataset.py](../dataset.py) - `MultiTaskFusionDataset`

---

## 모델 비교

| 특징 | Single Task | Speaker Fusion | Multi-Task Fusion |
|------|------------|----------------|-------------------|
| 입력 태스크 | 1개 | 1개 (다수 세그먼트) | 3개 (Para + DDK + MPT) |
| Fusion 방법 | 없음 | Attention Pooling | Hierarchical Attention + FC |
| 인코더 | 독립 | 독립 | **공유** |
| 평가 단위 | 파일별 | 화자별 | 화자별 |
| 학습 복잡도 | 낮음 | 중간 | 높음 |
| 정보 풍부도 | 낮음 | 중간 | **높음** |
| 사전학습 활용 | Single File | Single File | **태스크별 Speaker Fusion** |

---

## 핵심 차별점

### 1. 공유 인코더
- 모든 태스크가 동일한 Whisper Encoder 사용
- 태스크 간 지식 공유 및 파라미터 효율성

### 2. 계층적 Fusion
- Level 1: 세그먼트/파일 단위 Attention (태스크별)
- Level 2: 태스크 단위 Fusion (Concatenation + FC)

### 3. 다양한 음성 평가 통합
- **Paragraph**: 자연스러운 발화 능력
- **DDK**: 조음 운동 속도 및 정확성
- **MPT**: 발성 지속 능력

### 4. Transfer Learning 전략
- 3개의 태스크별 사전학습 모델 활용
- Attention Pooling 가중치 재사용
