# Multi-Task Multi-Encoder Model (4개 독립 인코더) 구조

> **최신 아키텍처 문서** (2025-01-24 업데이트)
>
> 파일: `training/multi_task_fusion/whisper_multitask_multi_encoder.py`

---

## 🎯 모델 개요

**4개 태스크 그룹별로 독립적인 Whisper Encoder를 사용하는 Multi-Task 모델**

### 핵심 특징
- ✅ **4개 독립 인코더**: Paragraph, Word Reading, DDK, MPT
- ✅ **태스크별 특화 학습**: 각 인코더가 해당 태스크에 최적화
- ✅ **사전학습 완전 활용**: Speaker Fusion 모델의 가중치 로드 가능
- ✅ **태스크 간 간섭 제거**: 각 인코더가 독립적으로 작동

---

## 📐 모델 아키텍처 다이어그램

### 전체 파이프라인

```mermaid
flowchart TB
    subgraph Input["입력 레이어 (화자별 Multi-Task)"]
        A1[Paragraph Segments<br/>N개 세그먼트]
        A2[Word Reading Windows<br/>M개 윈도우]
        A3[DDK Tasks<br/>4개 파일<br/>퍼, 터, 커, 퍼터커]
        A4[MPT Tasks<br/>3개 파일<br/>아, 이, 우]
    end

    subgraph Encoder1["Paragraph Whisper Encoder"]
        E1[Paragraph Encoder<br/>독립적 학습<br/>문단 읽기 특화]
        P1[Post-Processing<br/>768 → 256]
    end

    subgraph Encoder2["Word Reading Whisper Encoder"]
        E2[Word Encoder<br/>독립적 학습<br/>단어 읽기 특화]
        P2[Post-Processing<br/>768 → 256]
    end

    subgraph Encoder3["DDK Whisper Encoder"]
        E3[DDK Encoder<br/>독립적 학습<br/>조음 운동 특화]
        P3[Post-Processing<br/>768 → 256]
    end

    subgraph Encoder4["MPT Whisper Encoder"]
        E4[MPT Encoder<br/>독립적 학습<br/>발성 지속 특화]
        P4[Post-Processing<br/>768 → 256]
    end

    subgraph Task1["Paragraph Processing"]
        T1_1[세그먼트별 인코딩<br/>B*N → B, N, 256]
        T1_2[Attention Pooling<br/>Paragraph]
        T1_3[Task Embedding<br/>B, 256]
    end

    subgraph Task2["Word Reading Processing"]
        T2_1[윈도우별 인코딩<br/>B*M → B, M, 256]
        T2_2[Attention Pooling<br/>Word]
        T2_3[Task Embedding<br/>B, 256]
    end

    subgraph Task3["DDK Processing"]
        T3_1[4개 태스크 인코딩<br/>B*4 → B, 4, 256]
        T3_2[Attention Pooling<br/>DDK]
        T3_3[Task Embedding<br/>B, 256]
    end

    subgraph Task4["MPT Processing"]
        T4_1[3개 태스크 인코딩<br/>B*3 → B, 3, 256]
        T4_2[Attention Pooling<br/>MPT]
        T4_3[Task Embedding<br/>B, 256]
    end

    subgraph Fusion["Multi-Task Fusion"]
        F1[Concatenation<br/>B, 1024]
        F2[Fusion Layer<br/>Linear: 1024 → 256<br/>ReLU + Dropout]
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

    A4 --> E4
    E4 --> P4
    P4 --> T4_1
    T4_1 --> T4_2
    T4_2 --> T4_3

    T1_3 --> F1
    T2_3 --> F1
    T3_3 --> F1
    T4_3 --> F1

    F1 --> F2
    F2 --> F3
    F3 --> C
    C --> O

    style Input fill:#e1f5ff
    style Encoder1 fill:#e8f5e9
    style Encoder2 fill:#e3f2fd
    style Encoder3 fill:#f3e5f5
    style Encoder4 fill:#fff3e0
    style Task1 fill:#c8e6c9
    style Task2 fill:#bbdefb
    style Task3 fill:#e1bee7
    style Task4 fill:#ffe0b2
    style Fusion fill:#fce4ec
    style Classifier fill:#f0e1ff
    style Output fill:#fff9c4
```

---

### 단순화된 모델 구조도 (발표용)

```mermaid
flowchart TB
    subgraph inputs["입력 (4개 태스크 그룹)"]
        A1["Paragraph<br/>세그먼트"]
        A2["Word Reading<br/>윈도우"]
        A3["DDK<br/>태스크"]
        A4["MPT<br/>태스크"]
    end

    subgraph encoders["4개 독립 Whisper Encoder"]
        B1["Encoder 1<br/>Paragraph 특화"]
        B2["Encoder 2<br/>Word 특화"]
        B3["Encoder 3<br/>DDK 특화"]
        B4["Encoder 4<br/>MPT 특화"]
    end

    subgraph attention["Attention Pooling"]
        C1["Attention 1"]
        C2["Attention 2"]
        C3["Attention 3"]
        C4["Attention 4"]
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
    A4 --> B4

    B1 --> C1
    B2 --> C2
    B3 --> C3
    B4 --> C4

    C1 --> D
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E
    E --> F

    style inputs fill:#e3f2fd
    style encoders fill:#fff3e0
    style B1 fill:#c8e6c9
    style B2 fill:#bbdefb
    style B3 fill:#e1bee7
    style B4 fill:#ffe0b2
    style attention fill:#e8f5e9
    style fusion fill:#fce4ec
    style output fill:#f3e5f5
```

---

## 🏗️ 모델 구성 요소 상세 설명

### 1. 입력 레이어

#### Paragraph Task (Task 006)
- **형식**: 화자의 여러 세그먼트 오디오
- **세그먼트 수**: 가변 (max_segments까지)
- **입력 shape**: `(batch_size, num_segments, audio_length)`

#### Word Reading Task (Task 009)
- **형식**: 화자의 여러 윈도우 오디오
- **윈도우 수**: 가변 (max_segments까지)
- **입력 shape**: `(batch_size, num_windows, audio_length)`

#### DDK Task (Task 002-005)
- **태스크 수**: 4개 고정 (퍼, 터, 커, 퍼터커)
- **입력 shape**: `(batch_size, 4, audio_length)`

#### MPT Task (Task 001, 007, 008)
- **태스크 수**: 3개 고정 (아, 이, 우)
- **입력 shape**: `(batch_size, 3, audio_length)`

---

### 2. 독립적인 Whisper Encoder (핵심 차별점)

#### Paragraph Whisper Encoder
- **사전학습**: `openai/whisper-small`
- **특화**: Paragraph Speaker Fusion 모델에서 가중치 로드
- **기능**: 문단 읽기 태스크에 특화된 특징 추출
- **출력**: `(B*N_para, T, 768)`

#### Word Reading Whisper Encoder
- **사전학습**: `openai/whisper-small`
- **특화**: Word Reading Speaker Fusion 모델에서 가중치 로드
- **기능**: 단어 읽기 태스크에 특화된 특징 추출
- **출력**: `(B*N_word, T, 768)`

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

---

### 3. 태스크별 후처리 레이어

각 인코더마다 독립적인 WhisperPostProcessLayer 사용:
- **Paragraph Post-Processing**: 768 → 256
- **Word Reading Post-Processing**: 768 → 256
- **DDK Post-Processing**: 768 → 256
- **MPT Post-Processing**: 768 → 256

---

### 4. 태스크별 Attention Pooling

#### Paragraph Attention Pooling
- **입력**: `(B, N_para, 256)` - N_para는 가변
- **출력**: `(B, 256)` - Paragraph Task Embedding

#### Word Reading Attention Pooling
- **입력**: `(B, N_word, 256)` - N_word는 가변
- **출력**: `(B, 256)` - Word Task Embedding

#### DDK Attention Pooling
- **입력**: `(B, 4, 256)` - 4개 태스크 고정
- **출력**: `(B, 256)` - DDK Task Embedding

#### MPT Attention Pooling
- **입력**: `(B, 3, 256)` - 3개 태스크 고정
- **출력**: `(B, 256)` - MPT Task Embedding

---

### 5. Multi-Task Fusion Layer

#### Concatenation
- **입력**: 4개 태스크 임베딩 `(B, 256)` × 4
- **출력**: `(B, 1024)` - 4개 임베딩 연결

#### Fusion Layer
```python
Sequential(
    Linear(1024, 256),
    ReLU(),
    Dropout(0.1)
)
```

---

### 6. 분류기
- **입력**: `(B, 256)` - 통합 임베딩
- **출력**: `(B, 3)` - 3-class logits

---

## 🔄 핵심 차별점: 공유 인코더 vs 독립 인코더

### 공유 인코더 모델 (Shared Encoder)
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

---

### 독립 인코더 모델 (본 모델)
```
Paragraph      → Paragraph Encoder (특화) → 특징 추출
Word Reading   → Word Encoder (특화)      → 특징 추출
DDK            → DDK Encoder (특화)       → 특징 추출
MPT            → MPT Encoder (특화)       → 특징 추출
```

**장점:**
- ✅ **태스크별 특화된 특징 추출**
- ✅ **사전학습 모델의 가중치 완전 보존**
- ✅ 태스크 간 간섭 없음
- ✅ 각 태스크의 고유 특성 보존

**단점:**
- ❌ 메모리 사용량 4배 증가
- ❌ 추론 속도 감소
- ❌ 파라미터 수 증가

---

## 📊 모델 특징

### 1. 태스크별 특화 학습

각 인코더는 해당 태스크에 최적화된 특징을 학습:

| 인코더 | 특화 태스크 | 학습 특징 |
|-------|-----------|---------|
| Paragraph | 문단 읽기 | 자연스러운 발화 패턴, 억양, 리듬 |
| Word Reading | 단어 읽기 | 명료도, 발음 정확성, 속도 |
| DDK | 조음 운동 | 빠른 조음 속도, 정확성, 일관성 |
| MPT | 발성 지속 | 음성 안정성, 지속 시간, 호흡 제어 |

---

### 2. 사전학습 가중치 완전 활용

```python
# Paragraph Encoder: Paragraph Speaker Fusion 모델 가중치
paragraph_whisper_model ← pretrained_paragraph_ckpt

# Word Reading Encoder: Word Reading Speaker Fusion 모델 가중치
word_whisper_model ← pretrained_word_ckpt

# DDK Encoder: DDK Speaker Fusion 모델 가중치
ddk_whisper_model ← pretrained_ddk_ckpt

# MPT Encoder: MPT Speaker Fusion 모델 가중치
mpt_whisper_model ← pretrained_mpt_ckpt
```

---

### 3. 계층적 Fusion

- **Level 1**: 세그먼트/윈도우/파일 단위 Attention (태스크별 독립 인코더)
- **Level 2**: 태스크 그룹 단위 Fusion (Concatenation + FC)

---

## 🎓 학습 파라미터

| 파라미터 | 기본값 | 설명 |
|---------|--------|------|
| Learning Rate | 1e-4 | Adam optimizer |
| Batch Size | 8 | 화자 단위 배치 |
| Max Epochs | 50 | 조기 종료 가능 |
| Max Segments | None | Paragraph/Word 세그먼트 최대 개수 |
| Precision | 16-mixed | Mixed precision training |
| Freeze Encoder | False | 4개 인코더 동결 여부 |

---

## 🚀 사전학습 모델 활용 전략

### 1. From Scratch (비권장)
```bash
python training/multi_task_fusion/whisper_multitask_multi_encoder.py \
    --is_train \
    --model_architecture multi_encoder \
    --max_segments 10
```
- 4개 인코더를 모두 처음부터 학습
- 매우 오랜 학습 시간 필요

---

### 2. 사전학습 + 인코더 동결 (강력 권장) ⭐
```bash
python training/multi_task_fusion/whisper_multitask_multi_encoder.py \
    --is_train \
    --model_architecture multi_encoder_freeze \
    --max_segments 10 \
    --pretrained_paragraph_ckpt checkpoints/speaker_fusion/paragraph/model.ckpt \
    --pretrained_word_ckpt checkpoints/speaker_fusion/word_reading/model.ckpt \
    --pretrained_ddk_ckpt checkpoints/speaker_fusion/task_ddk/model.ckpt \
    --pretrained_mpt_ckpt checkpoints/speaker_fusion/task_mpt/model.ckpt \
    --freeze_encoder
```
- 4개 태스크별 Speaker Fusion 모델에서 가중치 로드
- 모든 인코더 동결
- **Fusion Layer + Classifier만 학습**
- 빠른 학습, 최고 성능 기대

---

### 3. 사전학습 + Fine-tuning
```bash
python training/multi_task_fusion/whisper_multitask_multi_encoder.py \
    --is_train \
    --model_architecture multi_encoder_finetune \
    --max_segments 10 \
    --pretrained_paragraph_ckpt checkpoints/speaker_fusion/paragraph/model.ckpt \
    --pretrained_word_ckpt checkpoints/speaker_fusion/word_reading/model.ckpt \
    --pretrained_ddk_ckpt checkpoints/speaker_fusion/task_ddk/model.ckpt \
    --pretrained_mpt_ckpt checkpoints/speaker_fusion/task_mpt/model.ckpt
```
- 4개 태스크별 가중치 로드
- 모든 레이어 학습
- 추가 성능 향상 가능

---

## 💾 메모리 사용량 비교

### 공유 인코더 모델 (Shared Encoder)
```
Whisper Encoder: ~244M parameters
Post-Processing: ~197K parameters
Total: ~244M parameters
```

### 독립 인코더 모델 (Multi-Encoder)
```
Paragraph Encoder:     ~244M parameters
Word Reading Encoder:  ~244M parameters
DDK Encoder:           ~244M parameters
MPT Encoder:           ~244M parameters
Post-Processing (×4):  ~788K parameters
Total: ~976M parameters (4배)
```

---

## 📊 모델 비교 표

| 특징 | 공유 인코더 | 독립 인코더 (본 모델) |
|------|------------|---------------------|
| 인코더 수 | 1개 | **4개** |
| 파라미터 수 | ~244M | **~976M (4배)** |
| 메모리 사용량 | 기준 | **4배** |
| 태스크 특화 | 제한적 | **최대** |
| 사전학습 활용 | 부분적 | **완전** |
| 태스크 간섭 | 가능 | **없음** |
| 학습 복잡도 | 낮음 | 높음 |
| 추론 속도 | 빠름 | 느림 |
| 성능 잠재력 | 높음 | **매우 높음** |

---

## 🎯 언제 사용해야 하는가?

### 독립 인코더 모델 사용 권장 상황:
- ✅ **메모리가 충분한 경우** (GPU RAM ≥ 24GB)
- ✅ **최고 성능이 중요한 경우**
- ✅ **태스크별 사전학습 모델이 있는 경우**
- ✅ **태스크 특성이 매우 다른 경우**
- ✅ **추론 속도보다 정확도가 중요한 경우**

### 공유 인코더 모델 사용 권장 상황:
- ✅ 메모리가 제한적인 경우 (GPU RAM < 24GB)
- ✅ 빠른 추론 속도가 필요한 경우
- ✅ 실시간 애플리케이션
- ✅ 엣지 디바이스 배포

---

## 📁 파일 위치

- **모델 코드**: [whisper_multitask_multi_encoder.py](../training/multi_task_fusion/whisper_multitask_multi_encoder.py)
- **기본 클래스**: [model_components.py](../model_components.py) - `BaseWhisperModel`, `AttentionPooling`, `WhisperPostProcessLayer`
- **데이터셋**: [dataset.py](../dataset.py) - `MultiTaskMultiEncoderDataset`

---

## 💡 핵심 요약

### 독립 인코더 모델의 핵심 아이디어

```
각 태스크 그룹은 고유한 특성을 가지고 있다
         ↓
태스크별로 특화된 인코더를 사용하면
각 태스크의 특성을 최대한 보존할 수 있다
         ↓
사전학습된 태스크별 모델의 가중치를
완전히 활용하여 최고 성능 달성
```

### 주요 장점
1. **태스크별 최적화**: 각 인코더가 해당 태스크에 특화
2. **사전학습 완전 활용**: 4개 태스크별 모델의 학습 결과 100% 활용
3. **간섭 없음**: 태스크 간 파라미터 공유로 인한 간섭 제거
4. **최고 성능**: 가장 높은 성능 잠재력

---

## 🔗 관련 문서

- [Shared Encoder Architecture](SHARED_ENCODER_ARCHITECTURE.md) - 공유 인코더 모델
- [Independent Encoders (3개)](model_architecture_multitask_independent_encoders.md) - 구버전 3개 인코더 모델
- [Task Definition](TASK_DEFINITION.md) - 태스크 정의 및 코드북
