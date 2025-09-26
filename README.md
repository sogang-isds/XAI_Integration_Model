# XAI Integration Model

Whisper 모델을 활용한 음성 인식 기반 발화 장애 분류 프로젝트

## 프로젝트 개요

이 프로젝트는 Whisper 모델을 활용하여 DDK(Diadochokinetic), MPT(Maximum Phonation Time), 문단읽기, 단어읽기 등 다양한 음성 태스크에서 발화 장애를 분류하는 모델을 제공합니다.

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
# DDK 태스크 모델 학습
python whisper_ddk_model.py

# 문단읽기 태스크 모델 학습
python whisper_paragraph_model.py
```

### 모델 테스트

```bash
python test.py
```

### 음성 인식 추론

```bash
python whisper_inference.py
```

## 프로젝트 구조

```
XAI_Integration_Model/
├── main.py                    # 메인 실행 파일
├── dataset.py                 # 데이터셋 관리
├── whisper_ddk_model.py       # DDK 태스크 모델
├── whisper_paragraph_model.py # 문단읽기 태스크 모델
├── whisper_inference.py       # 음성 인식 추론
├── test.py                    # 모델 테스트
├── get_features.py            # 특징 추출
├── confusion_matrix.py        # 성능 평가
├── common.py                  # 공통 유틸리티
├── pyproject.toml            # 프로젝트 설정 및 의존성
├── uv.lock                   # 의존성 잠금 파일
└── README.md                 # 프로젝트 문서
```

## 주요 의존성

- **PyTorch 2.8.0+**: 딥러닝 프레임워크
- **PyTorch Lightning 2.5.5+**: 모델 학습 프레임워크
- **Transformers 4.56.2+**: Whisper 모델 지원
- **TorchAudio 2.8.0+**: 오디오 처리
- **Librosa 0.11.0+**: 음성 신호 처리
- **scikit-learn 1.7.2+**: 머신러닝 유틸리티
- **matplotlib & seaborn**: 시각화

## 개발 가이드라인

### 패키지 관리
- **반드시 `uv add` 명령어를 사용하여 새로운 패키지를 설치하세요**
- `pip install`은 사용하지 마세요

```bash
# ✅ 올바른 방법
uv add package-name

# ❌ 잘못된 방법
pip install package-name
```

### Git 커밋 메시지 규칙
- 커밋 메시지에 불필요한 메타 정보를 포함하지 마세요
- 다음 형식을 따르세요:

```
타입: 간결한 설명

- 변경사항 1
- 변경사항 2
```

**커밋 타입:**
- `feat`: 새로운 기능 추가
- `fix`: 버그 수정
- `docs`: 문서 수정
- `style`: 코드 포맷팅
- `refactor`: 코드 리팩토링
- `test`: 테스트 코드
- `chore`: 빌드 업무, 패키지 매니저 설정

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

## 라이센스

이 프로젝트의 라이센스는 별도로 명시되어 있습니다.