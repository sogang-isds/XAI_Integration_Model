# Multi-Task Shared Encoder Model 구조

## 모델 개요

**Multi-Task All Tasks Speaker Fusion Model (공유 인코더)**

### 핵심 특징
- **4개 태스크 통합**: Paragraph (006) + Word Reading (009) + DDK (002-005) + MPT (001, 007, 008)
- **공유 Whisper Encoder**: 모든 태스크가 하나의 인코더를 공유하여 파라미터 효율성 극대화
- **태스크별 Attention Pooling**: 각 태스크마다 독립적인 Attention 메커니즘
- **화자 단위 평가**: 모든 태스크의 정보를 통합하여 화자의 심각도 분류

---

## 모델 아키텍처 다이어그램

### 전체 파이프라인 (간략)

```mermaid
flowchart LR
    A["화자 음성<br/>4가지 태스크<br/>Paragraph + Word + DDK + MPT"] --> B["공유<br/>Whisper<br/>Encoder"]
    B --> C["태스크별<br/>Attention<br/>Pooling"]
    C --> D["Fusion<br/>Layer<br/>1024→256"]
    D --> E["분류기<br/>256→3"]
    E --> F["심각도<br/>예측"]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#e8f5e9
    style D fill:#fce4ec
    style E fill:#f3e5f5
    style F fill:#fff9c4
```

### 상세 아키텍처

```mermaid
flowchart TB
    subgraph Input["입력 레이어 (화자별)"]
        A1[Paragraph Segments<br/>N개 세그먼트]
        A2[Word Reading Windows<br/>M개 윈도우]
        A3[DDK Tasks<br/>4개 파일<br/>퍼, 터, 커, 퍼터커]
        A4[MPT Tasks<br/>3개 파일<br/>아, 이, 우]
    end

    subgraph Encoder["공유 Whisper Encoder"]
        E[WhisperModel Encoder<br/>openai/whisper-small<br/>모든 태스크 공유]
    end

    subgraph PostProcess["공유 후처리 레이어"]
        P[WhisperPostProcessLayer<br/>768 → 256]
    end

    subgraph Task1["Paragraph Processing"]
        T1_1[세그먼트별 인코딩<br/>B*N → B, N, 256]
        T1_2[Paragraph Attention Pooling]
        T1_3[Task Embedding<br/>B, 256]
    end

    subgraph Task2["Word Reading Processing"]
        T2_1[윈도우별 인코딩<br/>B*M → B, M, 256]
        T2_2[Word Attention Pooling]
        T2_3[Task Embedding<br/>B, 256]
    end

    subgraph Task3["DDK Processing"]
        T3_1[태스크별 인코딩<br/>B*4 → B, 4, 256]
        T3_2[DDK Attention Pooling]
        T3_3[Task Embedding<br/>B, 256]
    end

    subgraph Task4["MPT Processing"]
        T4_1[태스크별 인코딩<br/>B*3 → B, 3, 256]
        T4_2[MPT Attention Pooling]
        T4_3[Task Embedding<br/>B, 256]
    end

    subgraph Fusion["Multi-Task Fusion"]
        F1[Concatenation<br/>4 × 256 = 1024]
        F2[Fusion Layer<br/>Linear: 1024 → 256<br/>ReLU + Dropout 0.1]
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
    A4 --> E

    E --> P

    P --> T1_1 --> T1_2 --> T1_3
    P --> T2_1 --> T2_2 --> T2_3
    P --> T3_1 --> T3_2 --> T3_3
    P --> T4_1 --> T4_2 --> T4_3

    T1_3 --> F1
    T2_3 --> F1
    T3_3 --> F1
    T4_3 --> F1

    F1 --> F2 --> F3 --> C --> O

    style Input fill:#e1f5ff
    style Encoder fill:#ffe1e1
    style PostProcess fill:#fff4e1
    style Task1 fill:#e8f5e9
    style Task2 fill:#e1ffe1
    style Task3 fill:#f3e5f5
    style Task4 fill:#fff3e0
    style Fusion fill:#fce4ec
    style Classifier fill:#f0e1ff
    style Output fill:#fff9c4
```

### 태스크별 처리 과정

```mermaid
flowchart TB
    subgraph para["Paragraph Task"]
        P1["세그먼트 1<br/>세그먼트 2<br/>...<br/>세그먼트 N"]
        P2["Attention<br/>Pooling"]
        P3["임베딩<br/>256-dim"]
    end

    subgraph word["Word Reading Task"]
        W1["윈도우 1<br/>윈도우 2<br/>...<br/>윈도우 M"]
        W2["Attention<br/>Pooling"]
        W3["임베딩<br/>256-dim"]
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

    subgraph combine["Fusion Layer"]
        FUSE["Concat → FC<br/>1024 → 256"]
    end

    P1 --> P2 --> P3
    W1 --> W2 --> W3
    D1 --> D2 --> D3
    M1 --> M2 --> M3

    P3 --> FUSE
    W3 --> FUSE
    D3 --> FUSE
    M3 --> FUSE

    style para fill:#e8f5e9
    style word fill:#e1ffe1
    style ddk fill:#f3e5f5
    style mpt fill:#fff3e0
    style combine fill:#fce4ec
```

---

## 모델 구성 요소

### 1. 입력 레이어

#### Paragraph Task (Task 006)
- **형식**: 화자의 문단 읽기 세그먼트들
- **세그먼트 수**: 가변 (max_paragraph_segments까지)
- **입력 shape**: `(batch_size, N_para, audio_length)`

#### Word Reading Task (Task 009)
- **형식**: 화자의 단어 읽기 윈도우들
- **윈도우 수**: 가변 (max_word_windows까지)
- **입력 shape**: `(batch_size, N_word, audio_length)`

#### DDK Task (Tasks 002-005)
- **태스크 수**: 4개 고정
  - Task 002: /퍼/
  - Task 003: /터/
  - Task 004: /커/
  - Task 005: /퍼터커/
- **입력 shape**: `(batch_size, 4, audio_length)`

#### MPT Task (Tasks 001, 007, 008)
- **태스크 수**: 3개 고정
  - Task 001: /아/
  - Task 007: /이/
  - Task 008: /우/
- **입력 shape**: `(batch_size, 3, audio_length)`

### 2. 공유 Whisper Encoder
- **사전학습 모델**: `openai/whisper-small`
- **핵심 특징**: **4개 태스크 모두 동일한 인코더 공유**
- **장점**:
  - 파라미터 수 최소화
  - 태스크 간 지식 공유
  - 일관된 특징 추출
- **Hidden size**: 768

### 3. 공유 후처리 레이어
- **WhisperPostProcessLayer**: 768 → 256
- **모든 태스크에서 동일하게 사용**
- **구조**: Linear + LayerNorm + ReLU + Dropout(0.3) + Global Mean Pooling

### 4. 태스크별 Attention Pooling

각 태스크마다 독립적인 Attention Pooling 레이어 보유:

| Attention Pooling | 입력 Shape | 출력 Shape | 기능 |
|------------------|-----------|-----------|------|
| Paragraph | `(B, N_para, 256)` | `(B, 256)` | N개 세그먼트 통합 |
| Word Reading | `(B, N_word, 256)` | `(B, 256)` | M개 윈도우 통합 |
| DDK | `(B, 4, 256)` | `(B, 256)` | 4개 DDK 태스크 통합 |
| MPT | `(B, 3, 256)` | `(B, 256)` | 3개 MPT 태스크 통합 |

### 5. Fusion Layer

```python
# Concatenation: 4개 태스크 임베딩 결합
fused_embedding = torch.cat([
    paragraph_task_embedding,  # (B, 256)
    word_task_embedding,       # (B, 256)
    ddk_task_embedding,        # (B, 256)
    mpt_task_embedding         # (B, 256)
], dim=1)  # → (B, 1024)

# Fusion Layer: 1024 → 256
fusion_layer = Sequential(
    Linear(1024, 256),
    ReLU(),
    Dropout(0.1)
)
```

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

## 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| n_classes | 3 | 심각도 클래스 수 |
| lr | 1e-4 | Learning rate (Adam) |
| batch_size | 4 | 화자 단위 배치 크기 |
| max_epochs | 50 | 최대 에포크 수 |
| max_paragraph_segments | None | Paragraph 최대 세그먼트 수 (None=전체) |
| max_word_windows | None | Word Reading 최대 윈도우 수 (None=전체) |
| n_gpu | 1 | GPU 개수 |
| precision | 16-mixed | Mixed precision training |

---

## 사전학습 모델 활용

### 1. From Scratch 학습

```bash
python training/multi_task_fusion/whisper_multitask_shared_encoder.py \
    --is_train \
    --model_architecture multitask_with_word \
    --batch_size 4 \
    --max_epochs 50
```

- 사전학습 없이 처음부터 학습
- Whisper Encoder와 모든 레이어 함께 학습
- 충분한 에포크 필요

### 2. 사전학습 + Encoder Freeze (권장)

```bash
python training/multi_task_fusion/whisper_multitask_shared_encoder.py \
    --is_train \
    --model_architecture multitask_freeze \
    --batch_size 4 \
    --max_epochs 10 \
    --pretrained_paragraph_ckpt path/to/paragraph_speaker_fusion.ckpt \
    --pretrained_ddk_ckpt path/to/ddk_speaker_fusion.ckpt \
    --pretrained_mpt_ckpt path/to/mpt_speaker_fusion.ckpt \
    --pretrained_word_ckpt path/to/word_speaker_fusion.ckpt \
    --freeze_encoder
```

**로드되는 가중치**:
- 각 태스크별 Speaker Fusion 모델의 **Attention Pooling 레이어**만 로드
- Whisper Encoder는 공유되므로 동결
- **학습 레이어**: Fusion Layer + Classifier만 학습

**장점**:
- 빠른 학습 (적은 에포크)
- 안정적 성능
- 태스크별 사전학습 지식 활용

### 3. 사전학습 + Fine-tuning

```bash
python training/multi_task_fusion/whisper_multitask_shared_encoder.py \
    --is_train \
    --model_architecture multitask_finetune \
    --batch_size 4 \
    --max_epochs 20 \
    --pretrained_paragraph_ckpt path/to/paragraph_speaker_fusion.ckpt \
    --pretrained_ddk_ckpt path/to/ddk_speaker_fusion.ckpt \
    --pretrained_mpt_ckpt path/to/mpt_speaker_fusion.ckpt \
    --pretrained_word_ckpt path/to/word_speaker_fusion.ckpt
```

- 태스크별 Attention Pooling 가중치 로드
- 모든 레이어 학습 (Encoder 포함)
- 더 나은 성능 가능성

---

## 테스트 실행

### 단일 체크포인트 테스트

```bash
python training/multi_task_fusion/whisper_multitask_shared_encoder.py \
    --ckpt_path path/to/checkpoint.ckpt \
    --model_architecture multitask_with_word
```

### 디렉토리의 모든 체크포인트 테스트

```bash
python training/multi_task_fusion/whisper_multitask_shared_encoder.py \
    --test_all_checkpoints \
    --checkpoint_dir checkpoints/multitask/multitask_with_word/exp_YYYYMMDD_HHMMSS/ \
    --model_architecture multitask_with_word
```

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
    'word_windows': [
        {'wav_file': 'SPK020_009_1_win01.wav', ...},
        {'wav_file': 'SPK020_009_1_win02.wav', ...},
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
- **Paragraph/Word**: 세그먼트/윈도우 수가 가변이므로 동적 패딩
- **DDK/MPT**: 고정된 태스크 수로 배치 스택
- 실제 세그먼트/윈도우 수(lengths)를 함께 전달하여 Attention에서 마스킹 처리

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
- **화자별 평가**: 각 화자의 모든 태스크(4가지)를 통합하여 한 번 예측

---

## 주요 특징 및 장점

### 1. 공유 Encoder 아키텍처
- **파라미터 효율성**: 4개 태스크가 하나의 Encoder 공유
- **일관된 특징 추출**: 모든 태스크에서 동일한 음향 특징 추출
- **태스크 간 지식 공유**: Multi-Task Learning 효과

### 2. 4개 태스크 통합
- **Paragraph**: 자연스러운 발화 능력 평가
- **Word Reading**: 단어 읽기 능력 평가
- **DDK**: 조음 운동 속도 및 정확성 평가
- **MPT**: 발성 지속 능력 평가

### 3. 계층적 Fusion 구조
- **Level 1**: 세그먼트/윈도우/태스크 단위 Attention (태스크별)
- **Level 2**: 태스크 단위 Fusion (Concatenation + FC)

### 4. 유연한 세그먼트/윈도우 수
- Paragraph와 Word Reading은 가변 개수 처리
- DDK/MPT는 고정된 태스크 수
- 동적 패딩 및 마스킹 지원

### 5. Transfer Learning 전략
- 4개의 태스크별 사전학습 모델 활용 가능
- Attention Pooling 가중치 재사용
- 빠른 수렴 및 안정적 학습

---

## 파일 위치

- **모델 코드**: [whisper_multitask_shared_encoder.py](../training/multi_task_fusion/whisper_multitask_shared_encoder.py:30)
- **기본 클래스**: [model_components.py](../model_components.py) - `BaseWhisperModel`, `AttentionPooling`
- **데이터셋**: [dataset.py](../dataset.py) - `MultiTaskAllTasksDataset`

---

## 모델 비교

| 특징 | Speaker Fusion | Multi-Task Fusion (3개) | Multi-Task Shared (4개) |
|------|----------------|------------------------|------------------------|
| 입력 태스크 | 1개 (다수 세그먼트) | 3개 (Para + DDK + MPT) | **4개 (Para + Word + DDK + MPT)** |
| Encoder | 독립 | 공유 | **공유** |
| Fusion 방법 | Attention Pooling | Hierarchical Attention | **Hierarchical Attention** |
| 정보 풍부도 | 중간 | 높음 | **매우 높음** |
| 파라미터 효율성 | 보통 | 높음 | **매우 높음** |
| 평가 단위 | 화자별 | 화자별 | 화자별 |

---

## 핵심 차별점

### vs. Multi-Task Fusion (3개 태스크)
- **Word Reading 태스크 추가**: 단어 읽기 능력 평가 추가
- **4개 태스크 통합**: 더 풍부한 음성 정보 활용
- **입력 차원**: 768 (3×256) → 1024 (4×256)

### vs. Multi-Task Multi-Encoder
- **공유 Encoder**: 파라미터 수 대폭 감소
- **일관된 특징 추출**: 모든 태스크에서 동일한 음향 특징
- **학습 안정성**: 단일 Encoder 학습으로 안정적

### vs. Speaker Fusion (단일 태스크)
- **다양한 음성 평가**: 4가지 다른 관점에서 평가
- **정보 보완**: 각 태스크의 약점을 다른 태스크가 보완
- **성능 향상**: 더 많은 정보로 더 정확한 예측

---

## 학습 권장사항

1. **사전학습 활용 + Encoder Freeze 권장**
   - 4개 태스크별 Speaker Fusion 모델 먼저 학습
   - Attention Pooling 가중치 로드
   - Fusion Layer + Classifier만 학습
   - 적은 에포크(10-20)로 빠른 수렴

2. **Max Segments/Windows 설정**
   - GPU 메모리에 따라 조절
   - None으로 설정 시 모든 세그먼트/윈도우 사용
   - 10-20 정도 권장

3. **배치 크기 조절**
   - 4개 태스크 통합으로 메모리 사용량 증가
   - batch_size=4 권장 (GPU 메모리에 따라 조절)

4. **평가 지표 모니터링**
   - Macro Accuracy 우선 모니터링 (클래스 불균형 고려)
   - Confusion Matrix로 클래스별 성능 확인
