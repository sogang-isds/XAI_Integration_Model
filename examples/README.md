# 예제 (Examples)

Multi-Task Shared Encoder 모델을 사용하는 방법을 보여주는 예제 스크립트 모음입니다.

## 📋 예제 목록

### [01_basic_training.py](01_basic_training.py)
모델을 처음부터 학습하는 기본 예제

**사용법:**
```bash
# 기본 학습
python examples/01_basic_training.py --mode basic

# 커스텀 설정 학습
python examples/01_basic_training.py --mode custom

# 학습 재개
python examples/01_basic_training.py --mode resume --resume_ckpt checkpoints/model.ckpt
```

---

### [02_inference.py](02_inference.py)
학습된 모델로 테스트 데이터셋 평가

**사용법:**
```bash
# 단순 추론
python examples/02_inference.py --ckpt_path checkpoints/best_model.ckpt --mode simple

# 예측 결과 저장
python examples/02_inference.py --ckpt_path checkpoints/best_model.ckpt --mode save

# 오분류 분석
python examples/02_inference.py --ckpt_path checkpoints/best_model.ckpt --mode analyze
```

---

### [03_file_inference.py](03_file_inference.py) ⭐ 신규
**JSON 설정 파일로 화자의 태스크별 오디오 파일을 입력받아 추론 수행**

#### JSON 설정 파일 형식

**단일 화자 (전체):**
```json
{
  "speaker_id": "SPK013",
  "tasks": {
    "paragraph": "/path/to/paragraph.wav",       // 필수
    "word": "/path/to/word.wav",                // 필수
    "ddk_puh": "/path/to/ddk_puh.wav",          // 선택
    "ddk_tuh": "/path/to/ddk_tuh.wav",          // 선택
    "ddk_kuh": "/path/to/ddk_kuh.wav",          // 선택
    "ddk_pataka": "/path/to/ddk_pataka.wav",    // 선택
    "mpt_ah": "/path/to/mpt_ah.wav",            // 선택
    "mpt_ee": "/path/to/mpt_ee.wav",            // 선택
    "mpt_oo": "/path/to/mpt_oo.wav"             // 선택
  },
  "metadata": {                                  // 선택 (추론에 불필요)
    "severity": 0,
    "severity_label": "정상",
    "gender_label": "여성",
    "age": 53
  }
}
```

**단일 화자 (최소 구성 - 레이블 없음):**
```json
{
  "speaker_id": "NEW_PATIENT",
  "tasks": {
    "paragraph": "/path/to/paragraph.wav",
    "word": "/path/to/word.wav"
  }
}
```

**배치 (여러 화자):**
```json
{
  "speakers": [
    {
      "speaker_id": "SPK013",
      "tasks": { ... }
    },
    {
      "speaker_id": "SPK014",
      "tasks": { ... }
    }
  ]
}
```

#### 태스크 키 설명

| 키 | 태스크 코드 | 설명 | 필수 여부 |
|----|------------|------|-----------|
| `paragraph` | 006 | 문단 읽기 | ✅ 필수 |
| `word` | 009 | 단어 읽기 | ✅ 필수 |
| `ddk_puh` | 002 | DDK 퍼 | ⚪ 선택 |
| `ddk_tuh` | 003 | DDK 터 | ⚪ 선택 |
| `ddk_kuh` | 004 | DDK 커 | ⚪ 선택 |
| `ddk_pataka` | 005 | DDK 퍼터커 | ⚪ 선택 |
| `mpt_ah` | 001 | MPT 아 | ⚪ 선택 |
| `mpt_ee` | 007 | MPT 이 | ⚪ 선택 |
| `mpt_oo` | 008 | MPT 우 | ⚪ 선택 |

> **참고:**
> - **선택 태스크가 누락된 경우**: 해당 태스크는 0으로 채워집니다
> - **metadata 필드는 선택 사항**: 레이블 정보 없이도 추론 가능 (새로운 환자 데이터 분석 시 유용)
> - **최소 필수 구성**: `speaker_id`, `tasks.paragraph`, `tasks.word`만 있으면 추론 가능

#### 사용법

```bash
# 단일 화자 추론
python examples/03_file_inference.py \
  --config config_single.json \
  --ckpt_path checkpoints/best_model.ckpt

# 배치 추론
python examples/03_file_inference.py \
  --config config_batch.json \
  --ckpt_path checkpoints/best_model.ckpt
```

---

### [evaluate_test_set.py](evaluate_test_set.py) 📊 신규
**테스트 데이터셋 전체에 대한 모델 성능 평가**

**03_file_inference.py의 추론 로직을 직접 재사용**하여 전체 테스트 세트 성능을 평가합니다.
기존 테스트 과정과 동일한 성능을 보임을 확인하기 위한 스크립트입니다.

#### 주요 기능
- ✅ **03_file_inference.py 코드 재사용**: `load_audio_files()`, `predict_speaker()` 함수 직접 import
- ✅ 테스트 세트 전체 화자에 대한 자동 추론
- ✅ 성능 지표 계산: **Macro Accuracy**, **Micro Accuracy** (필수)
- ✅ 추가 지표: Precision, Recall, F1-Score (Macro/Weighted)
- ✅ Confusion Matrix 및 클래스별 성능
- ✅ 결과 JSON 저장 기능

#### 사용법

```bash
# 기본 평가 (결과 출력만)
python examples/evaluate_test_set.py \
  --ckpt_path checkpoints/best_model.ckpt

# 결과 저장
python examples/evaluate_test_set.py \
  --ckpt_path checkpoints/best_model.ckpt \
  --save_results \
  --output_path evaluation_results/test_set_results.json

# 또는 스크립트 사용
bash examples/run_evaluation.sh
```

#### 출력 예시

```
======================================================================
테스트 세트 성능 평가 결과
======================================================================

📊 전체 성능 지표:
  Micro Accuracy:    0.8500
  Macro Accuracy:    0.8333
  Precision (Macro): 0.8421
  Recall (Macro):    0.8333
  F1-Score (Macro):  0.8298

📈 클래스별 성능:

  NORMAL:
    Accuracy:  0.9000
    Precision: 0.9474
    Recall:    0.9000
    F1-Score:  0.9231
    Support:   20

  MILD-MODERATE:
    Accuracy:  0.8000
    Precision: 0.8000
    Recall:    0.8000
    F1-Score:  0.8000
    Support:   15

  SEVERE:
    Accuracy:  0.8000
    Precision: 0.7778
    Recall:    0.8000
    F1-Score:  0.7778
    Support:   10

🔢 Confusion Matrix:
                    Predicted
                NORMAL  MILD-MOD  SEVERE
  Actual NORMAL      18         2       0
  Actual MILD-MOD     2        12       1
  Actual SEVERE       1         1       8
```

---

### [create_config.py](create_config.py) 🛠️
JSON 설정 파일 생성 헬퍼 스크립트

**주요 기능:**
- 기존 데이터셋에서 화자 파일 경로 자동 추출
- 단일 화자 및 배치 설정 파일 생성
- 사용 가능한 화자 목록 조회

#### 사용법

```bash
# 1. 화자 목록 확인
python examples/create_config.py --list

# 2. 예제 설정 파일 생성
python examples/create_config.py --example

# 3. 단일 화자 설정 파일 생성
python examples/create_config.py \
  --speaker_id SPK013 \
  --output my_config.json

# 4. 배치 설정 파일 생성
python examples/create_config.py \
  --batch SPK013 SPK014 SPK015 \
  --output my_batch_config.json
```

---

## 🚀 빠른 시작 (Quick Start)

### 옵션 1: 자동 실행 스크립트 (권장)

```bash
./examples/run_inference_example.sh checkpoints/best_model.ckpt
```

이 스크립트는 다음을 자동으로 수행합니다:
1. ✅ 화자 목록 조회
2. ✅ 예제 설정 파일 생성
3. ✅ 단일 화자 추론 실행
4. ✅ 배치 추론 실행

---

### 옵션 2: 수동 실행

```bash
# 1단계: 화자 목록 확인
python examples/create_config.py --list

# 2단계: 설정 파일 생성
python examples/create_config.py \
  --speaker_id SPK013 \
  --output config.json

# 3단계: 추론 실행
python examples/03_file_inference.py \
  --config config.json \
  --ckpt_path checkpoints/best_model.ckpt
```

---

## 📁 디렉토리 구조

```
examples/
├── README.md                    # 이 파일
├── 01_basic_training.py         # 학습 예제
├── 02_inference.py              # 테스트 데이터셋 평가 예제
├── 03_file_inference.py         # 파일 입력 추론 예제
├── evaluate_test_set.py         # 테스트 세트 전체 성능 평가 (신규)
├── audio_utils.py               # 오디오 처리 유틸리티 (신규)
├── create_config.py             # JSON 설정 파일 생성 스크립트
├── run_inference_example.sh     # 추론 예제 자동 실행 스크립트
├── run_evaluation.sh            # 성능 평가 실행 스크립트 (신규)
├── run_single_inference.sh      # 단일 화자 추론 스크립트 (신규)
├── config_single.json           # 단일 화자 설정 (전체 태스크 + 메타데이터)
├── config_batch.json            # 배치 설정 예제
├── config_no_label.json         # 레이블 없는 설정 예제 (신규)
└── config_minimal.json          # 최소 구성 설정 예제 (신규)
```

---

## 💡 사용 예시

### 예시 1: 새로운 환자 데이터 추론

```bash
# 1. 수동으로 JSON 설정 파일 작성
cat > patient_001.json <<EOF
{
  "speaker_id": "patient_001",
  "tasks": {
    "paragraph": "/data/patient_001/paragraph.wav",
    "word": "/data/patient_001/word.wav",
    "ddk_puh": "/data/patient_001/ddk_puh.wav"
  }
}
EOF

# 2. 추론 실행
python examples/03_file_inference.py \
  --config patient_001.json \
  --ckpt_path checkpoints/best_model.ckpt
```

### 예시 2: 기존 데이터셋 화자 추론

```bash
# 1. 자동으로 설정 파일 생성
python examples/create_config.py \
  --speaker_id SPK013 \
  --output dudn002_config.json

# 2. 추론 실행
python examples/03_file_inference.py \
  --config dudn002_config.json \
  --ckpt_path checkpoints/best_model.ckpt
```

### 예시 3: 여러 환자 배치 추론

```bash
# 1. 배치 설정 파일 생성
python examples/create_config.py \
  --batch SPK013 SPK014 SPK015 \
  --output batch_inference.json

# 2. 배치 추론 실행
python examples/03_file_inference.py \
  --config batch_inference.json \
  --ckpt_path checkpoints/best_model.ckpt
```

---

## 📊 출력 예시

```
============================================================
파일 입력 추론
============================================================
설정 파일: examples/config_single.json
체크포인트: checkpoints/best_model.ckpt

화자 수: 1명

============================================================
모델 로드 중...
============================================================
✓ 모델 로드 완료 (디바이스: cuda)

[1/1]

============================================================
화자 추론: SPK013
============================================================

오디오 파일 로드 중...
  - 문단 읽기: SPK013_006_1.wav
    세그먼트 수: 3
  - 단어 읽기: SPK013_009_1.wav
    윈도우 수: 5
  - DDK 태스크:
    ✓ ddk_puh: SPK013_002_1.wav
    ✓ ddk_tuh: SPK013_003_1.wav
    ✓ ddk_kuh: SPK013_004_1.wav
    ✓ ddk_pataka: SPK013_005_1.wav
  - MPT 태스크:
    ✓ mpt_ah: SPK013_001_1.wav
    ✓ mpt_ee: SPK013_007_1.wav
    ✓ mpt_oo: SPK013_008_1.wav
✓ 오디오 파일 로드 완료

추론 실행 중...

============================================================
추론 결과
============================================================

화자 ID: SPK013

예측 심각도: NORMAL (0)
신뢰도: 0.9234

클래스별 확률:
  NORMAL          [████████████████████████████████████] 0.9234
  MILD-MODERATE   [███░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 0.0654
  SEVERE          [█░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 0.0112

프로그램 종료
```

---

## ❓ 문제 해결

### Q: "체크포인트를 찾을 수 없습니다" 오류
**A:** 체크포인트 경로가 올바른지 확인하세요. 상대 경로 또는 절대 경로로 지정할 수 있습니다.

### Q: "필수 태스크가 없습니다" 오류
**A:** JSON 설정에 `paragraph`와 `word` 태스크가 반드시 필요합니다.

### Q: "파일을 찾을 수 없습니다" 오류
**A:** JSON에 지정된 파일 경로가 실제로 존재하는지 확인하세요.

### Q: create_config.py에서 "화자를 찾을 수 없습니다" 오류
**A:** `--list` 옵션으로 사용 가능한 화자를 먼저 확인하세요.

---

## 📝 추가 정보

- **모델 아키텍처**: Multi-Task Shared Encoder with Speaker-Level Fusion
- **입력 형식**: 16kHz, 모노 WAV 파일
- **출력**: 3개 클래스 (NORMAL, MILD-MODERATE, SEVERE)

자세한 내용은 메인 저장소의 [README.md](../README.md)를 참고하세요.
