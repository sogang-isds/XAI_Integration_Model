#!/bin/bash
# 03_file_inference.py 실행 예제 스크립트

set -e  # 오류 발생 시 중단

echo "=========================================="
echo "파일 입력 추론 예제 실행"
echo "=========================================="

# 체크포인트 경로 확인
CKPT_PATH=${1:-"checkpoints/best_model.ckpt"}

if [ ! -f "$CKPT_PATH" ]; then
    echo "❌ 오류: 체크포인트 파일을 찾을 수 없습니다: $CKPT_PATH"
    echo ""
    echo "사용법:"
    echo "  ./examples/run_inference_example.sh [checkpoint_path]"
    echo ""
    echo "예시:"
    echo "  ./examples/run_inference_example.sh checkpoints/my_model.ckpt"
    exit 1
fi

echo "체크포인트: $CKPT_PATH"
echo ""

# 1. 사용 가능한 화자 목록 출력
echo "=========================================="
echo "1. 사용 가능한 화자 목록 확인"
echo "=========================================="
python examples/create_config.py --list
echo ""

# 2. 예제 설정 파일 생성
echo "=========================================="
echo "2. 예제 설정 파일 생성"
echo "=========================================="
python examples/create_config.py --example
echo ""

# 3. 단일 화자 추론 실행
echo "=========================================="
echo "3. 단일 화자 추론 실행"
echo "=========================================="
python examples/03_file_inference.py \
    --config examples/config_single.json \
    --ckpt_path $CKPT_PATH
echo ""

# 4. 배치 추론 실행
echo "=========================================="
echo "4. 배치 추론 실행"
echo "=========================================="
python examples/03_file_inference.py \
    --config examples/config_batch.json \
    --ckpt_path $CKPT_PATH
echo ""

echo "=========================================="
echo "모든 예제 실행 완료!"
echo "=========================================="
