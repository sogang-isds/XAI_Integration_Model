# Multi-Task Multi-Encoder 모델 - 가로 다이어그램 (PPT용)

> 이모티콘 없는 깔끔한 가로 다이어그램

---

## 버전 1: 전체 플로우 (가로 - 상세)

```mermaid
flowchart LR
    subgraph Input["입력"]
        A1["문단읽기<br/>N개 세그먼트"]
        A2["단어읽기<br/>M개 윈도우"]
        A3["DDK<br/>4개 파일"]
        A4["MPT<br/>3개 파일"]
    end

    subgraph Encoders["4개 독립 Whisper Encoder"]
        E1["Paragraph<br/>Encoder"]
        E2["Word<br/>Encoder"]
        E3["DDK<br/>Encoder"]
        E4["MPT<br/>Encoder"]
    end

    subgraph Attention["Attention Pooling"]
        P1["Attention<br/>256-dim"]
        P2["Attention<br/>256-dim"]
        P3["Attention<br/>256-dim"]
        P4["Attention<br/>256-dim"]
    end

    subgraph Fusion["태스크 융합"]
        F1["Concatenation<br/>1024-dim"]
        F2["Fusion Layer<br/>256-dim"]
    end

    subgraph Output["분류"]
        C["Classifier"]
        O["심각도<br/>예측"]
    end

    A1 --> E1
    A2 --> E2
    A3 --> E3
    A4 --> E4

    E1 --> P1
    E2 --> P2
    E3 --> P3
    E4 --> P4

    P1 --> F1
    P2 --> F1
    P3 --> F1
    P4 --> F1

    F1 --> F2
    F2 --> C
    C --> O

    style Input fill:#e3f2fd
    style Encoders fill:#fff3e0
    style Attention fill:#e8f5e9
    style Fusion fill:#fce4ec
    style Output fill:#f3e5f5
```

---

## 버전 2: 단순화 (가로 - 간결)

```mermaid
flowchart LR
    A["4개 태스크<br/>음성 입력"] --> B["4개 독립<br/>Encoder"]
    B --> C["Attention<br/>Pooling"]
    C --> D["Fusion<br/>Layer"]
    D --> E["Classifier"]
    E --> F["심각도<br/>판정"]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#e8f5e9
    style D fill:#fce4ec
    style E fill:#f3e5f5
    style F fill:#fff9c4
```

---

## 버전 3: 태스크별 구분 명확 (가로)

```mermaid
flowchart LR
    A1["문단읽기"] --> E1["Whisper<br/>Encoder 1"]
    A2["단어읽기"] --> E2["Whisper<br/>Encoder 2"]
    A3["DDK"] --> E3["Whisper<br/>Encoder 3"]
    A4["MPT"] --> E4["Whisper<br/>Encoder 4"]

    E1 --> POST1["후처리<br/>768→256"]
    E2 --> POST2["후처리<br/>768→256"]
    E3 --> POST3["후처리<br/>768→256"]
    E4 --> POST4["후처리<br/>768→256"]

    POST1 --> AP1["Attention<br/>Pooling"]
    POST2 --> AP2["Attention<br/>Pooling"]
    POST3 --> AP3["Attention<br/>Pooling"]
    POST4 --> AP4["Attention<br/>Pooling"]

    AP1 --> P1["Task Emb<br/>256-dim"]
    AP2 --> P2["Task Emb<br/>256-dim"]
    AP3 --> P3["Task Emb<br/>256-dim"]
    AP4 --> P4["Task Emb<br/>256-dim"]

    P1 --> F["Multi-task Fusion<br/>1024→256"]
    P2 --> F
    P3 --> F
    P4 --> F

    F --> C["분류기"]
    C --> O["예측"]

    style A1 fill:#c8e6c9
    style A2 fill:#bbdefb
    style A3 fill:#e1bee7
    style A4 fill:#ffe0b2
    style E1 fill:#c8e6c9
    style E2 fill:#bbdefb
    style E3 fill:#e1bee7
    style E4 fill:#ffe0b2
    style POST1 fill:#c8e6c9
    style POST2 fill:#bbdefb
    style POST3 fill:#e1bee7
    style POST4 fill:#ffe0b2
    style AP1 fill:#c8e6c9
    style AP2 fill:#bbdefb
    style AP3 fill:#e1bee7
    style AP4 fill:#ffe0b2
    style P1 fill:#c8e6c9
    style P2 fill:#bbdefb
    style P3 fill:#e1bee7
    style P4 fill:#ffe0b2
    style F fill:#fce4ec
    style C fill:#f3e5f5
    style O fill:#fff9c4
```

---

## 버전 4: 계층적 구조 (가로 - 2단계)

```mermaid
flowchart LR
    subgraph Level1["Level 1: 태스크별 특징 추출"]
        direction TB
        T1["문단읽기<br/>→ Encoder 1<br/>→ 256-dim"]
        T2["단어읽기<br/>→ Encoder 2<br/>→ 256-dim"]
        T3["DDK<br/>→ Encoder 3<br/>→ 256-dim"]
        T4["MPT<br/>→ Encoder 4<br/>→ 256-dim"]
    end

    subgraph Level2["Level 2: 통합 및 분류"]
        direction TB
        F["Concat + Fusion<br/>1024 → 256"]
        C["Classifier<br/>256 → 3"]
    end

    Level1 --> Level2

    style Level1 fill:#e8f5e9
    style Level2 fill:#fce4ec
```

---

## 버전 5: 인코더 강조 (가로 - 독립성 표현)

```mermaid
flowchart LR
    subgraph T1["Task 1"]
        I1["문단읽기"] --> EN1["독립<br/>Encoder"]
    end

    subgraph T2["Task 2"]
        I2["단어읽기"] --> EN2["독립<br/>Encoder"]
    end

    subgraph T3["Task 3"]
        I3["DDK"] --> EN3["독립<br/>Encoder"]
    end

    subgraph T4["Task 4"]
        I4["MPT"] --> EN4["독립<br/>Encoder"]
    end

    EN1 --> ATT["Attention<br/>Pooling"]
    EN2 --> ATT
    EN3 --> ATT
    EN4 --> ATT

    ATT --> FUS["Fusion"]
    FUS --> CLS["Classifier"]

    style T1 fill:#c8e6c9
    style T2 fill:#bbdefb
    style T3 fill:#e1bee7
    style T4 fill:#ffe0b2
    style ATT fill:#e8f5e9
    style FUS fill:#fce4ec
    style CLS fill:#f3e5f5
```

---

## 버전 6: 비교 다이어그램 (가로 - Shared vs Multi)

```mermaid
flowchart LR
    subgraph Shared["공유 인코더 방식"]
        direction TB
        S1["4개 태스크"] --> S2["1개<br/>공유 Encoder"] --> S3["Fusion"] --> S4["예측"]
    end

    subgraph Multi["독립 인코더 방식"]
        direction TB
        M1["4개 태스크"] --> M2["4개<br/>독립 Encoder"] --> M3["Fusion"] --> M4["예측"]
    end

    style Shared fill:#ffebee
    style Multi fill:#e8f5e9
    style S2 fill:#fff9c4
    style M2 fill:#ffe0b2
```

---

## 버전 7: 데이터 흐름 중심 (가로 - Shape 표시)

```mermaid
flowchart LR
    A["입력<br/>4개 태스크"] --> B["Encoder<br/>각 768-dim"]
    B --> C["Post-Process<br/>각 256-dim"]
    C --> D["Concat<br/>1024-dim"]
    D --> E["Fusion<br/>256-dim"]
    E --> F["Classifier<br/>3-class"]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#e8f5e9
    style D fill:#fce4ec
    style E fill:#f3e5f5
    style F fill:#fff9c4
```

---

## 버전 8: 최소형 (가로 - 핵심만)

```mermaid
flowchart LR
    A["음성 입력"] --> B["4개<br/>독립 Encoder"]
    B --> C["Fusion"]
    C --> D["심각도<br/>분류"]

    style A fill:#e3f2fd
    style B fill:#fff3e0
    style C fill:#fce4ec
    style D fill:#fff9c4
```

---

---

## 버전 9: 단일 파일 학습 (Shape 정보 포함)

```mermaid
flowchart LR
    A["음성 파일<br/>(B, seq_len)"] --> FE["Feature<br/>Extractor<br/>(B, 80, 3000)"]
    FE --> B["Whisper<br/>Encoder<br/>(B, ~1500, 768)"]
    B --> C["후처리 레이어<br/>Linear+Pool<br/>(B, 256)"]
    C --> D["분류기<br/>FC Layers<br/>(B, 3)"]
    D --> E["심각도 예측<br/>Softmax<br/>(B, 3)"]

    style A fill:#e3f2fd
    style FE fill:#fff9c4
    style B fill:#fff3e0
    style C fill:#f3e5f5
    style D fill:#fce4ec
    style E fill:#e8f5e9
```

**설명**:
- **B**: Batch size
- **seq_len**: 가변 길이 오디오 (최대 30초)
- **80**: Mel-frequency bins
- **3000**: Time steps (30초 고정)
- **~1500**: Whisper Encoder 출력 time steps
- **768**: Whisper hidden dimension (whisper-small)
- **256**: 후처리 후 임베딩 차원
- **3**: 심각도 클래스 수 (Normal, Mild-Moderate, Severe)

---

## 버전 10: Speaker Fusion (Shape 정보 포함)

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
    style F fill:#fff9c4
```

**설명**:
- **B**: Batch size (화자 수)
- **N**: 세그먼트 수 (화자별 가변, 예: 문단의 문장 수)
- **B*N**: 모든 세그먼트를 배치로 처리
- **Reshape**: 세그먼트별 임베딩을 화자별로 재구성
- **Attention Pooling**: 세그먼트 중요도를 학습하여 화자 단위 임베딩 생성

---

## 사용 가이드

### PPT 슬라이드별 추천

| 슬라이드 용도 | 추천 버전 | 이유 |
|-------------|---------|------|
| 개요 소개 | 버전 2, 8 | 간결하고 이해하기 쉬움 |
| 아키텍처 상세 설명 | 버전 1, 3 | 태스크별 구분 명확 |
| 독립 인코더 강조 | 버전 5 | 각 태스크의 독립성 표현 |
| 비교 설명 | 버전 6 | Shared vs Multi 비교 |
| 데이터 흐름 설명 | 버전 7 | Shape 변환 과정 명시 |
| 간단한 요약 | 버전 8 | 핵심 구조만 표현 |
| 단일 파일 학습 설명 | 버전 9 | Shape 정보 포함 |
| Speaker Fusion 설명 | 버전 10 | Late Fusion 메커니즘 명시 |

### Mermaid를 이미지로 변환하는 방법

1. **온라인 도구 사용**:
   - https://mermaid.live/
   - 코드 복사 → 붙여넣기 → PNG/SVG 다운로드

2. **VS Code 확장**:
   - Mermaid Preview 설치
   - 미리보기 → 스크린샷

3. **CLI 도구**:
   ```bash
   npm install -g @mermaid-js/mermaid-cli
   mmdc -i diagram.mmd -o diagram.png
   ```
