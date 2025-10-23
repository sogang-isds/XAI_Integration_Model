# Multi-Task Shared Encoder Architecture

## 🏗️ 전체 모델 구조

Multi-Task All Tasks Speaker Fusion 모델의 전체 아키텍처 (Shared Encoder 방식)

---

## 📐 Layer-by-Layer Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                   MULTI-TASK SHARED ENCODER MODEL                               │
│                                                                                 │
│  4개 태스크: Paragraph Reading, Word Reading, DDK, MPT                          │
│  공유 구조: Whisper Encoder + Post-Processing Layer                             │
└─────────────────────────────────────────────────────────────────────────────────┘


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 1: INPUT LAYER (음성 데이터)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Task 1: Paragraph Reading (문단 읽기)
┌────────────────────────────────────────┐
│ Raw Audio Segments                     │
│ Input Shape: (B, N_para, seq_len)      │
│   - B: Batch size                      │
│   - N_para: 세그먼트 수 (가변, max=10)   │
│   - seq_len: 오디오 길이 (가변)          │
│                                        │
│ Example: 문단을 여러 문장으로 분할       │
│   Segment 1: "가을은..."               │
│   Segment 2: "나뭇잎이..."              │
│   Segment 3: "떨어지고..."              │
│   ...                                  │
└────────────────────────────────────────┘
        ↓

Task 2: Word Reading (단어 읽기)
┌────────────────────────────────────────┐
│ Raw Audio Windows                      │
│ Input Shape: (B, N_word, seq_len)      │
│   - N_word: 윈도우 수 (가변, max=10)     │
│                                        │
│ Example: 단어들을 여러 윈도우로 분할     │
│   Window 1: "가을 겨울 봄"              │
│   Window 2: "여름 하늘..."              │
│   ...                                  │
└────────────────────────────────────────┘
        ↓

Task 3: DDK (길항반복운동)
┌────────────────────────────────────────┐
│ Raw Audio Tasks                        │
│ Input Shape: (B, 4, seq_len)           │
│   - 4개 서브태스크 (고정)                │
│                                        │
│ Sub-tasks:                             │
│   DDK[0]: /퍼/ (Task 002)              │
│   DDK[1]: /터/ (Task 003)              │
│   DDK[2]: /커/ (Task 004)              │
│   DDK[3]: /퍼터커/ (Task 005)          │
└────────────────────────────────────────┘
        ↓

Task 4: MPT (연장발성)
┌────────────────────────────────────────┐
│ Raw Audio Tasks                        │
│ Input Shape: (B, 3, seq_len)           │
│   - 3개 서브태스크 (고정)                │
│                                        │
│ Sub-tasks:                             │
│   MPT[0]: /아/ (Task 001)              │
│   MPT[1]: /이/ (Task 007)              │
│   MPT[2]: /우/ (Task 008)              │
└────────────────────────────────────────┘


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 2: FEATURE EXTRACTION (Mel-Spectrogram 변환)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WhisperFeatureExtractor (모든 태스크 공유)
┌────────────────────────────────────────────────────────────┐
│ from transformers import WhisperFeatureExtractor          │
│ "openai/whisper-small"                                     │
│                                                            │
│ Parameters:                                                │
│   - sampling_rate: 16000 Hz                                │
│   - n_fft: 400                                             │
│   - hop_length: 160                                        │
│   - n_mels: 80                                             │
│   - max_length: 30초 (480000 샘플)                         │
│                                                            │
│ Process:                                                   │
│   Raw Audio (seq_len,)                                     │
│      ↓ STFT                                                │
│   Spectrogram (freq, time)                                 │
│      ↓ Mel Filter Bank                                     │
│   Mel-Spectrogram (80, T)                                  │
│      ↓ Log Scale                                           │
│   Log Mel-Spectrogram (80, 3000)                           │
└────────────────────────────────────────────────────────────┘
        ↓
각 태스크별 출력:
- Paragraph: (B*N_para, 80, 3000)
- Word:      (B*N_word, 80, 3000)
- DDK:       (B*4, 80, 3000)
- MPT:       (B*3, 80, 3000)


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 3: WHISPER ENCODER (공유 Transformer - 12 Layers)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WhisperModel.encoder (모든 태스크가 동일한 Encoder 사용)
┌─────────────────────────────────────────────────────────────────────┐
│ from transformers import WhisperModel                               │
│ "openai/whisper-small"                                              │
│                                                                     │
│ Architecture:                                                       │
│   Input: Log Mel-Spectrogram (80, 3000)                            │
│      ↓                                                              │
│   Conv1D (80 → 768, kernel=3, stride=1)                            │
│      ↓                                                              │
│   Conv1D (768 → 768, kernel=3, stride=2)                           │
│      ↓                                                              │
│   Positional Encoding (Sinusoidal)                                 │
│      ↓                                                              │
│   ┌─────────────────────────────────────┐                          │
│   │ Transformer Layer 1                 │                          │
│   │   - Multi-Head Self-Attention (12 heads)                       │
│   │   - Feed-Forward Network (FFN)                                 │
│   │   - Layer Normalization                                        │
│   │   - Residual Connection                                        │
│   └─────────────────────────────────────┘                          │
│      ↓                                                              │
│   Transformer Layers 2~12 (동일 구조 반복)                          │
│      ↓                                                              │
│   Output: Encoder Hidden States                                    │
│   Shape: (B, T, 768)                                                │
│     - T: Time steps (≈1500)                                        │
│     - 768: Hidden dimension (whisper-small)                        │
│                                                                     │
│ Parameters:                                                         │
│   - Total: ~244M (Encoder만 ~39M)                                  │
│   - Hidden size (d_model): 768                                     │
│   - Attention heads: 12                                            │
│   - FFN dim: 3072                                                  │
│   - Layers: 12                                                     │
└─────────────────────────────────────────────────────────────────────┘
        ↓
각 태스크별 출력:
- Paragraph: (B*N_para, 1500, 768)
- Word:      (B*N_word, 1500, 768)
- DDK:       (B*4, 1500, 768)
- MPT:       (B*3, 1500, 768)


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 4: POST-PROCESSING LAYER (공유 차원 축소)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

WhisperPostProcessLayer (모든 태스크 공유)
┌────────────────────────────────────────┐
│ Linear(768 → 256)                      │
│    ↓                                   │
│ LayerNorm(256)                         │
│    ↓                                   │
│ ReLU()                                 │
│    ↓                                   │
│ Dropout(0.3)                           │
│    ↓                                   │
│ Global Mean Pooling (시간 축)           │
│   (B, T, 256) → (B, 256)               │
└────────────────────────────────────────┘
        ↓
각 태스크별 출력:
- Paragraph: (B*N_para, 256)  ← 각 세그먼트별 임베딩
- Word:      (B*N_word, 256)  ← 각 윈도우별 임베딩
- DDK:       (B*4, 256)       ← 각 서브태스크별 임베딩
- MPT:       (B*3, 256)       ← 각 서브태스크별 임베딩


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 5: ATTENTION POOLING (태스크별 독립 - 세그먼트 통합)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

각 태스크마다 별도의 Attention Pooling Layer 사용

┌─────────────────────────────────────────────────────────────────┐
│ Paragraph Attention Pooling                                     │
│                                                                 │
│ Input: Paragraph embeddings (B, N_para, 256)                    │
│   ↓                                                             │
│ Attention Score 계산:                                            │
│   Linear(256 → 128)                                             │
│   Tanh()                                                        │
│   Linear(128 → 1)                                               │
│   → Attention Scores (B, N_para)                                │
│   ↓                                                             │
│ Masking (패딩된 세그먼트 제거)                                     │
│   ↓                                                             │
│ Softmax → Attention Weights (B, N_para)                         │
│   ↓                                                             │
│ Weighted Sum:                                                   │
│   Σ(attention_weight[i] × embedding[i])                         │
│   ↓                                                             │
│ Output: Paragraph Task Embedding (B, 256)                       │
│                                                                 │
│ XAI 정보: paragraph_attention_weights (B, N_para)                │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ Word Attention Pooling (동일 구조)                               │
│ Input:  (B, N_word, 256)                                        │
│ Output: (B, 256)                                                │
│ XAI:    word_attention_weights (B, N_word)                      │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ DDK Attention Pooling (동일 구조)                                │
│ Input:  (B, 4, 256)  ← 4개 서브태스크                            │
│ Output: (B, 256)                                                │
│ XAI:    ddk_attention_weights (B, 4)                            │
│         [/퍼/, /터/, /커/, /퍼터커/] 중 어느 것이 중요?             │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ MPT Attention Pooling (동일 구조)                                │
│ Input:  (B, 3, 256)  ← 3개 서브태스크                            │
│ Output: (B, 256)                                                │
│ XAI:    mpt_attention_weights (B, 3)                            │
│         [/아/, /이/, /우/] 중 어느 것이 중요?                      │
└─────────────────────────────────────────────────────────────────┘

        ↓
4개 Task Embeddings 생성:
- paragraph_task_embedding: (B, 256)
- word_task_embedding:      (B, 256)
- ddk_task_embedding:       (B, 256)
- mpt_task_embedding:       (B, 256)


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 6: TASK FUSION (태스크 결합) ← ✅ SHAP 적용 시작점
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Concatenation (순서 중요!)
┌────────────────────────────────────────────────────────────────┐
│ fused_embedding = torch.cat([                                  │
│     paragraph_task_embedding,  # [0:256]     ← 1번째          │
│     word_task_embedding,       # [256:512]   ← 2번째          │
│     ddk_task_embedding,        # [512:768]   ← 3번째          │
│     mpt_task_embedding         # [768:1024]  ← 4번째          │
│ ], dim=1)                                                      │
│                                                                │
│ Output Shape: (B, 1024)                                        │
│                                                                │
│ 💡 SHAP이 설명하는 입력:                                        │
│    4개 태스크의 256차원 임베딩이 최종 예측에 기여하는 정도          │
└────────────────────────────────────────────────────────────────┘


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 7: FUSION LAYER (특징 결합 및 변환) ← ✅ SHAP 분석 대상
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

self.fusion_layer
┌────────────────────────────────────────┐
│ nn.Sequential(                         │
│     Linear(1024 → 256)                 │
│        ↓                               │
│     ReLU()                             │
│        ↓                               │
│     Dropout(0.1)                       │
│ )                                      │
│                                        │
│ Input:  (B, 1024)  ← 4개 태스크 결합    │
│ Output: (B, 256)   ← 통합 표현          │
│                                        │
│ 역할:                                   │
│ - 태스크 간 상호작용 학습                │
│ - 차원 축소 (1024 → 256)                │
│ - 비선형 변환 (ReLU)                    │
└────────────────────────────────────────┘


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEVEL 8: CLASSIFIER (최종 분류) ← ✅ SHAP 분석 대상
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

self.classifier
┌────────────────────────────────────────┐
│ nn.Sequential(                         │
│     Linear(256 → 128)                  │
│        ↓                               │
│     LayerNorm(128)                     │
│        ↓                               │
│     ReLU()                             │
│        ↓                               │
│     Dropout(0.3)                       │
│        ↓                               │
│     Linear(128 → 3)                    │
│ )                                      │
│                                        │
│ Input:  (B, 256)  ← Fused features     │
│ Output: (B, 3)    ← Logits             │
│                                        │
│ 3개 클래스:                             │
│   - Class 0: NORMAL                    │
│   - Class 1: MILD-MODERATE             │
│   - Class 2: SEVERE                    │
└────────────────────────────────────────┘
        ↓
Softmax
┌────────────────────────────────────────┐
│ Probabilities (B, 3)                   │
│   P(NORMAL)                            │
│   P(MILD-MODERATE)                     │
│   P(SEVERE)                            │
└────────────────────────────────────────┘


━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
XAI 적용 범위
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

┌─────────────────────────────────────────────────────────────────────┐
│ XAI 기법별 설명 범위                                                 │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ 📍 Attention-based XAI:                                             │
│    └─ Level 5: Attention Pooling                                   │
│       → "Paragraph의 어떤 문장이 중요한가?"                           │
│       → "DDK의 /퍼/, /터/, /커/ 중 무엇이 중요한가?"                  │
│                                                                     │
│ 📍 SHAP, Integrated Gradients, LOTO:                               │
│    └─ Level 6-8: Task Fusion + Classifier                          │
│       → "4개 태스크 중 어떤 것이 중요한가?"                           │
│       → Concatenated Embeddings [1024]의 기여도                     │
│                                                                     │
│ ❌ 현재 미구현:                                                      │
│    └─ Level 1-3: Audio Input, Mel-Spectrogram, Whisper Encoder    │
│       → "어떤 시간-주파수 영역이 중요한가?"                           │
│       → "Whisper의 어느 레이어가 중요한가?"                          │
│       → 필요 기법: Grad-CAM, Saliency Map, Layer Conductance       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📊 모델 파라미터 상세

### **전체 구성 요소**

| 구성 요소 | 파라미터 수 | 학습 가능 여부 | 공유 여부 |
|----------|-----------|--------------|----------|
| **Whisper Encoder** | ~39M | ✅ Yes (Finetune 시) | ✅ 4개 태스크 공유 |
| **Whisper Decoder** | ~205M | ❌ No (사용 안 함) | - |
| **WhisperPostProcessLayer** | ~197K | ✅ Yes | ✅ 4개 태스크 공유 |
| **Paragraph Attention Pooling** | ~33K | ✅ Yes | ❌ Paragraph 전용 |
| **Word Attention Pooling** | ~33K | ✅ Yes | ❌ Word 전용 |
| **DDK Attention Pooling** | ~33K | ✅ Yes | ❌ DDK 전용 |
| **MPT Attention Pooling** | ~33K | ✅ Yes | ❌ MPT 전용 |
| **Fusion Layer** | 262K | ✅ Yes | - |
| **Classifier** | 33K | ✅ Yes | - |

**총 파라미터:**
- Freeze 모드: ~0.6M (Encoder 제외)
- Finetune 모드: ~40M (Encoder 포함)

---

## 🔄 데이터 Shape 변환 추적

### **Paragraph Reading 경로 예시 (N개 문장)**

```
Input Audio:
  Segment 1: (seq_len,)  ← Raw waveform (가변 길이)
  Segment 2: (seq_len,)
  Segment 3: (seq_len,)
  ...
  Segment N: (seq_len,)
     ↓
Feature Extraction:
  (N, 80, 3000)  ← Mel-spectrogram
     ↓
Whisper Encoder (각 세그먼트 독립 처리):
  (N, ~1500, 768)  ← Encoder hidden states
     ↓
Post-Processing:
  (N, 256)  ← 각 세그먼트의 임베딩
     ↓
Attention Pooling:
  Attention Weights: [w1, w2, ..., wN]  ← 문장별 중요도 (합=1.0)
  Weighted Sum
     ↓
  (1, 256)  ← Paragraph Task Embedding
```

### **전체 태스크 결합**

```
Batch Size = B (B명의 환자)

Task Embeddings:
├─ Paragraph: (B, 256)
├─ Word:      (B, 256)
├─ DDK:       (B, 256)
└─ MPT:       (B, 256)
     ↓
Concatenation:
  (B, 1024)  ← [Para|Word|DDK|MPT]
             ← [0:256|256:512|512:768|768:1024]
     ↓
Fusion Layer:
  (B, 256)  ← 통합 표현
     ↓
Classifier:
  (B, 3)  ← Logits [NORMAL, MILD-MODERATE, SEVERE]
     ↓
Softmax:
  (B, 3)  ← Class probabilities
```

---

## 🎯 KernelSHAP 적용 레이어 상세

### **SHAP이 설명하는 부분**

```python
# ✅ SHAP 입력: Concatenated Task Embeddings
input_to_shap = [
    paragraph_emb[256],  # Dimension 0~255
    word_emb[256],       # Dimension 256~511
    ddk_emb[256],        # Dimension 512~767
    mpt_emb[256]         # Dimension 768~1023
]  # Total: 1024 dimensions

# ✅ SHAP이 추적하는 레이어
def model_for_shap(embeddings_1024):
    # Layer 1: Fusion
    fused_256 = fusion_layer(embeddings_1024)

    # Layer 2: Classifier
    logits_3 = classifier(fused_256)

    # Layer 3: Softmax
    probs_3 = softmax(logits_3)

    return probs_3

# ✅ SHAP 출력: 각 차원의 기여도
shap_values = {
    'paragraph': [256 values],  # 0~255번째 차원의 기여도
    'word':      [256 values],  # 256~511번째 차원의 기여도
    'ddk':       [256 values],  # 512~767번째 차원의 기여도
    'mpt':       [256 values]   # 768~1023번째 차원의 기여도
}

# 태스크별 평균 SHAP value
task_importance = {
    'paragraph': mean(shap_values['paragraph']),
    'word':      mean(shap_values['word']),
    'ddk':       mean(shap_values['ddk']),
    'mpt':       mean(shap_values['mpt'])
}
```

---

## 🔍 순서 검증 (Concatenation)

### **모델 Forward:**
```python
# Line 403-408
fused_embedding = torch.cat([
    paragraph_task_embedding,  # ← Position 0
    word_task_embedding,       # ← Position 1
    ddk_task_embedding,        # ← Position 2
    mpt_task_embedding         # ← Position 3
], dim=1)
```

### **SHAP Concatenation:**
```python
# xai/shap_xai.py:101-106
combined_embedding = torch.cat([
    task_embeddings['paragraph'],  # ← Position 0 ✅
    task_embeddings['word'],       # ← Position 1 ✅
    task_embeddings['ddk'],        # ← Position 2 ✅
    task_embeddings['mpt']         # ← Position 3 ✅
], dim=1)
```

### **SHAP Deconcatenation:**
```python
# xai/shap_xai.py:276-279
paragraph_emb = concat[:, :256]      # [0:256]   ✅ 일치
word_emb      = concat[:, 256:512]   # [256:512] ✅ 일치
ddk_emb       = concat[:, 512:768]   # [512:768] ✅ 일치
mpt_emb       = concat[:, 768:]      # [768:1024] ✅ 일치
```

### **✅ 검증 결과: 완벽히 일치**

---

## 📐 전체 차원 추적 (Single Patient Example)

```
입력:
├─ Paragraph: N_para개 세그먼트 × (가변 길이)
├─ Word:      N_word개 윈도우 × (가변 길이)
├─ DDK:       4개 서브태스크 × (가변 길이)
└─ MPT:       3개 서브태스크 × (가변 길이)
     ↓
Feature Extraction:
├─ Paragraph: (N_para, 80, 3000)
├─ Word:      (N_word, 80, 3000)
├─ DDK:       (4, 80, 3000)
└─ MPT:       (3, 80, 3000)
     ↓
Whisper Encoder (공유):
├─ Paragraph: (N_para, ~1500, 768)
├─ Word:      (N_word, ~1500, 768)
├─ DDK:       (4, ~1500, 768)
└─ MPT:       (3, ~1500, 768)
     ↓
Post-Processing (공유):
├─ Paragraph: (N_para, 256)
├─ Word:      (N_word, 256)
├─ DDK:       (4, 256)
└─ MPT:       (3, 256)
     ↓
Attention Pooling (각 태스크별):
├─ Paragraph: (1, 256) + Attention[N_para]  ← 문장별 중요도
├─ Word:      (1, 256) + Attention[N_word]  ← 윈도우별 중요도
├─ DDK:       (1, 256) + Attention[4]       ← 서브태스크별 중요도
└─ MPT:       (1, 256) + Attention[3]       ← 서브태스크별 중요도
     ↓
Concatenation:
  (1, 1024)  ← [Para(256)|Word(256)|DDK(256)|MPT(256)]
     ↓
Fusion Layer:
  (1, 256)
     ↓
Classifier:
  (1, 3)  ← Logits [NORMAL, MILD-MODERATE, SEVERE]
     ↓
Softmax:
  (1, 3)  ← Class probabilities
```

---

## 🎯 핵심 설계 특징

### **1. Shared Encoder 장점**
- ✅ **파라미터 효율성**: Whisper Encoder 1개만 사용 (~39M)
- ✅ **지식 공유**: 4개 태스크가 동일한 음성 표현 학습
- ✅ **일관성**: 모든 태스크가 같은 방식으로 처리됨

### **2. Task-Specific Components**
- ✅ **Attention Pooling 4개**: 각 태스크의 특성에 맞게 세그먼트 통합
- ✅ **독립적 학습**: 각 태스크의 중요도 패턴을 별도 학습

### **3. Late Fusion**
- ✅ **태스크 임베딩 레벨에서 결합**: 각 태스크가 독립적으로 특징 추출 완료 후 결합
- ✅ **상호작용 학습**: Fusion Layer에서 태스크 간 시너지 학습
