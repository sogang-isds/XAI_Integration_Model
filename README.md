# XAI Integration Model

Whisper 모델을 활용한 음성 인식 기반 발화 장애 분류 프로젝트

## 프로젝트 개요

이 프로젝트는 Whisper 모델을 활용하여 DDK(Diadochokinetic), MPT(Maximum Phonation Time), 문단읽기, 단어읽기 등 다양한 음성 태스크에서 마비말장애(Dysarthria)를 분류하는 모델을 제공합니다.

**방법론 상세 설명**: [METHODOLOGY.md](docs/METHODOLOGY.md)에서 Multi-Input Multi-Instance Learning 접근 방식, 모델 아키텍처, 데이터 구조에 대한 자세한 내용을 확인하실 수 있습니다.

### 주요 태스크

| 코드 | 태스크 분류 | 서브태스크 | 설명 |
|-----|------------|-----------|------|
| 001 | MPT | 아 | 연장발성 /아/ |
| 002 | DDK | 퍼 | 길항반복운동 /퍼/ |
| 003 | DDK | 터 | 길항반복운동 /터/ |
| 004 | DDK | 커 | 길항반복운동 /커/ |
| 005 | DDK | 퍼터커 | 길항반복운동 /퍼터커/ |
| 006 | 문단읽기 | 문단 | 가을문단 읽기 |
| 007 | MPT | 이 | 연장발성 /이/ |
| 008 | MPT | 우 | 연장발성 /우/ |
| 009 | 단어읽기 | 30개 단어 | 단어 읽기 |

## 환경 설정

### 1. 저장소 클론

```bash
git clone <repository-url>
cd XAI_Integration_Model
```

### 2. 필수 요구사항

- Python 3.12 이상
- [uv](https://github.com/astral-sh/uv) 패키지 매니저

### 3. uv 설치

#### Linux/macOS
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### Windows (PowerShell)
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 4. Python 환경 설정

```bash
# Python 3.12 설치 (uv가 자동으로 처리)
uv python install 3.12

# 가상환경 생성 및 활성화
uv venv
source .venv/bin/activate  # Linux/macOS
# 또는
.venv\Scripts\activate     # Windows
```

### 5. 의존성 설치

```bash
# 모든 의존성 자동 설치
uv sync
```

### 6. 환경 변수 설정

프로젝트 루트 디렉토리에 `.env` 파일을 생성하고 필요한 환경 변수를 설정하세요:

```bash
# .env 파일 예시
PYTHONPATH=/path/to/XAI_Integration_Model
```

## 사용 방법

### 기본 실행

```bash
python main.py
```

### 모델 학습

```bash
# 멀티태스크 공유 인코더 (주력 모델)
python training/multi_task_fusion/whisper_multitask_shared_encoder.py

# 태스크별 단일 파일 모델 (baseline)
python training/single_file/whisper_ddk_model.py
python training/single_file/whisper_paragraph_model.py
```

예제 스크립트로도 실행할 수 있습니다.

```bash
python examples/01_basic_training.py
```

### 모델 테스트

```bash
# 테스트셋 평가
python examples/02_inference.py --ckpt_path checkpoints/best_model.ckpt

# 태스크 조합별 성능 측정
python training/multi_task_fusion/test_partial_tasks.py
```

### 파일 기반 추론

JSON 설정으로 개별 화자의 오디오를 입력받아 추론합니다.

```bash
python examples/03_file_inference.py \
  --config examples/config_single.json \
  --ckpt_path checkpoints/best_model.ckpt
```

### 설명가능성(XAI) 분석

```bash
python xai_instance_analysis.py      # 개별 예측 설명
python xai_global_analysis.py        # 전역 특징 중요도
python xai_contrastive_analysis.py   # 대조 분석
```

### 음성 인식 추론

```bash
python whisper_inference.py
```

## 프로젝트 구조

```
XAI_Integration_Model/
├── docs/                      # 방법론 및 아키텍처 문서 (11개)
│   ├── METHODOLOGY.md        # 방법론 상세 설명
│   ├── SHARED_ENCODER_ARCHITECTURE.md
│   └── model_architecture_*.md
├── training/                  # 학습 스크립트
│   ├── single_file/          # 태스크별 단일 파일 모델 (baseline)
│   ├── speaker_fusion/       # 태스크 내 화자 레벨 융합
│   ├── multi_task_fusion/    # 태스크 간 융합 (주력)
│   └── variants/             # 융합 구조 변형 8종 (참고 구현)
├── xai/                       # 설명가능성 모듈
│   ├── attention_xai.py      # 어텐션 기반
│   ├── gradient_xai.py       # 그래디언트 기반
│   ├── perturbation_xai.py   # 섭동 기반
│   ├── contrastive_xai.py    # 대조 분석
│   ├── shap_xai.py           # SHAP 기반 (extra: shap)
│   └── visualization.py      # 시각화
├── examples/                  # 학습·추론 예제
├── scripts/                   # 유틸리티 스크립트
├── dataset.py                 # 데이터셋 관리
├── model_components.py        # 모델 컴포넌트
├── training_utils.py          # 학습 유틸리티
├── common.py                  # 공통 설정
├── LICENSE                    # Apache License 2.0
├── pyproject.toml            # 프로젝트 설정 및 의존성
└── README.md                 # 프로젝트 문서 (본 파일)
```

학습 전략 세 가지의 비교와 변형 구조별 설명은
[training/variants/README.md](training/variants/README.md)를 참조하세요.

## 주요 의존성

- **PyTorch 2.8.0+**: 딥러닝 프레임워크
- **PyTorch Lightning 2.5.5+**: 모델 학습 프레임워크
- **Transformers 4.56.2+**: Whisper 모델 지원
- **TorchAudio 2.8.0+**: 오디오 처리
- **Librosa 0.11.0+**: 음성 신호 처리
- **scikit-learn 1.7.2+**: 머신러닝 유틸리티
- **matplotlib & seaborn**: 시각화

### 선택적 의존성 (extras)

| Extra | 패키지 | 용도 | 라이선스 |
|---|---|---|---|
| `shap` | shap | SHAP 기반 XAI (`xai/shap_xai.py`) | MIT |
| `viz` | umap-learn | 임베딩 차원축소 시각화 | BSD-3 |

```bash
uv sync --extra shap --extra viz
```

`scripts/embedding_comparison.py`는 사전 추출된 eGeMAPS 특징 CSV를
(`data/egemaps_features.csv`) 입력으로 받습니다. 추출에는
[openSMILE](https://github.com/audeering/opensmile)을 별도로 사용하세요.
openSMILE은 audEERING Research License(비상업 전용)이므로 이 저장소의 의존성에는
포함하지 않았습니다.

## 개발 가이드라인

**패키지 관리**: 의존성 추가는 `uv add`를 사용합니다. `pyproject.toml`과 `uv.lock`이
함께 갱신되어 재현 가능한 환경이 유지됩니다.

```bash
uv add package-name
```

**Python 실행 환경**: 프로젝트 가상환경에서 실행합니다.

```bash
source .venv/bin/activate && python script.py
```

**성능 보고**: 심각도 분류는 MILD-MODERATE 클래스에 치우친 불균형 문제이므로, 모델 실험
결과에는 **macro accuracy와 micro accuracy를 함께** 보고합니다. 한쪽만으로는 다수 클래스
편향이나 소수 클래스 성능 저하를 놓칠 수 있습니다. 클래스별 precision/recall/F1과 혼동
행렬도 함께 제시하는 것을 권장합니다.

**커밋 메시지**: `타입: 간결한 설명` 형식을 사용합니다.
(`feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`)

## 문제 해결

### 1. CUDA 관련 오류
GPU를 사용하는 경우 CUDA 호환성을 확인하세요:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 2. 패키지 의존성 오류
의존성을 다시 설치하세요:
```bash
uv sync --reinstall
```

### 3. Python 버전 문제
올바른 Python 버전을 사용하고 있는지 확인하세요:
```bash
python --version  # 3.12 이상이어야 함
```

## 라이선스

이 프로젝트의 코드는 [Apache License 2.0](LICENSE)으로 배포됩니다.

기본 의존성(`uv sync`)은 모두 Apache-2.0과 호환되는 라이선스입니다. 비상업 제약이 있는
패키지는 의존성에 포함하지 않았습니다.

## 데이터

**학습 및 평가에 사용한 음성 데이터는 공개하지 않습니다.** 마비말장애 환자의 발화는
생체·건강 정보에 해당하며, 수집 당시 IRB 승인 범위와 피험자 동의 조항에 따라 재배포가
제한됩니다.

이 저장소는 모델 구조, 학습 코드, 설명가능성(XAI) 분석 코드와 집계 수준의 실험 결과만
포함합니다. 데이터를 직접 준비하려면 코드가 기대하는 디렉토리 구조와 메타데이터 스키마를
[docs/METHODOLOGY.md](docs/METHODOLOGY.md)에서 확인하세요.

예제 설정 파일(`examples/config_*.json`)의 화자 ID는 `SPK001` 형태의 합성 식별자이며,
실제 피험자와 대응하지 않습니다.