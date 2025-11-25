#!/usr/bin/env python3
"""
파일 입력 추론 예제

이 스크립트는 JSON 설정 파일로 화자의 태스크별 오디오 파일 경로를 입력받아 추론을 수행합니다.

사용법:
    # 단일 화자
    python examples/03_file_inference.py --config speaker_config.json --ckpt_path checkpoints/best_model.ckpt

    # 배치 추론
    python examples/03_file_inference.py --config batch_config.json --ckpt_path checkpoints/best_model.ckpt

JSON 형식:
    단일 화자:
    {
      "speaker_id": "SPK013",
      "tasks": {
        "paragraph": "/path/to/paragraph.wav",  // 필수
        "word": "/path/to/word.wav",           // 필수
        "ddk_puh": "/path/to/ddk_puh.wav",     // 선택
        "ddk_tuh": "/path/to/ddk_tuh.wav",     // 선택
        "ddk_kuh": "/path/to/ddk_kuh.wav",     // 선택
        "ddk_pataka": "/path/to/ddk_pataka.wav", // 선택
        "mpt_ah": "/path/to/mpt_ah.wav",       // 선택
        "mpt_ee": "/path/to/mpt_ee.wav",       // 선택
        "mpt_oo": "/path/to/mpt_oo.wav"        // 선택
      }
    }

    배치:
    {
      "speakers": [
        { "speaker_id": "...", "tasks": {...} },
        { "speaker_id": "...", "tasks": {...} }
      ]
    }
"""

import sys
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import json
from argparse import Namespace

from training.multi_task_fusion.whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel
from dataset import prepare_data
from audio_utils import segment_audio_with_sliding_window


# 태스크 매핑
TASK_KEYS = {
    'paragraph': '006',   # 문단 읽기 (필수)
    'word': '009',        # 단어 읽기 (선택)
    'ddk_puh': '002',     # DDK 퍼
    'ddk_tuh': '003',     # DDK 터
    'ddk_kuh': '004',     # DDK 커
    'ddk_pataka': '005',  # DDK 퍼터커
    'mpt_ah': '001',      # MPT 아
    'mpt_ee': '007',      # MPT 이
    'mpt_oo': '008',      # MPT 우
}

REQUIRED_TASKS = ['paragraph']  # 최소 구성: paragraph만 필수


def validate_config(config):
    """설정 파일 검증"""

    # 단일 화자 또는 배치 확인
    if 'speaker_id' in config:
        # 단일 화자 모드
        speakers = [config]
    elif 'speakers' in config:
        # 배치 모드
        speakers = config['speakers']
    else:
        raise ValueError("설정 파일에 'speaker_id' 또는 'speakers' 키가 필요합니다")

    # 각 화자 검증
    for speaker in speakers:
        if 'speaker_id' not in speaker:
            raise ValueError("각 화자는 'speaker_id'가 필요합니다")

        if 'tasks' not in speaker:
            raise ValueError(f"화자 {speaker['speaker_id']}에 'tasks'가 필요합니다")

        tasks = speaker['tasks']

        # 필수 태스크 확인
        for required in REQUIRED_TASKS:
            if required not in tasks:
                raise ValueError(
                    f"화자 {speaker['speaker_id']}: 필수 태스크 '{required}'가 없습니다"
                )

            # 파일 존재 확인
            file_path = Path(tasks[required])
            if not file_path.exists():
                raise FileNotFoundError(
                    f"화자 {speaker['speaker_id']}: '{required}' 파일을 찾을 수 없습니다: {file_path}"
                )

    return speakers


def load_audio_files(tasks, model):
    """
    JSON 설정에서 오디오 파일을 로드하고 XAI_DATA 방식으로 세그먼테이션

    처리 방식:
    - Paragraph (006): Raw audio 슬라이딩 윈도우 (30초, 오버랩 없음, 무음 감지) → 모델 내부 Whisper encoding
    - Word (009): Raw audio 슬라이딩 윈도우 (20초, 50% 오버랩, 무음 감지) → 모델 내부 Whisper encoding
    - DDK/MPT: 기존 방식 유지
    """
    print("\n오디오 파일 로드 중...")

    # === Paragraph Reading (Task 006) ===
    paragraph_path = tasks['paragraph']
    print(f"  - 문단 읽기: {Path(paragraph_path).name}")

    # Raw audio 로드
    paragraph_audio = prepare_data(paragraph_path, pad_size=None)

    # 슬라이딩 윈도우 세그먼테이션 (30초, 오버랩 없음, 무음 감지)
    paragraph_segments_audio = segment_audio_with_sliding_window(
        paragraph_audio,
        window_size=30.0,
        overlap=0.0,
        use_silence_detection=True,  # 무음 감지 활성화
        silence_thresh=-40,
        min_silence_len=300,
        snap_range=5.0
    )

    print(f"    윈도우 수: {len(paragraph_segments_audio)}")

    # === Word Reading (Task 009) ===
    if 'word' in tasks and tasks['word']:
        word_path = tasks['word']
        print(f"  - 단어 읽기: {Path(word_path).name}")

        # Raw audio 로드
        word_audio = prepare_data(word_path, pad_size=None)

        # 슬라이딩 윈도우 세그먼테이션 (20초, 50% 오버랩, 무음 감지)
        word_windows_audio = segment_audio_with_sliding_window(
            word_audio,
            window_size=20.0,
            overlap=0.5,
            use_silence_detection=True,
            silence_thresh=-40,
            min_silence_len=300,
            snap_range=5.0
        )

        print(f"    윈도우 수: {len(word_windows_audio)}")
    else:
        # word 태스크 없음 - 더미 윈도우 1개 생성 (20초 = 320000 samples)
        print(f"  - 단어 읽기: 없음 (0으로 채움)")
        word_windows_audio = [torch.zeros(320000)]
        print(f"    윈도우 수: {len(word_windows_audio)}")

    # === DDK Tasks (002-005) ===
    print("  - DDK 태스크:")
    ddk_tasks = ['ddk_puh', 'ddk_tuh', 'ddk_kuh', 'ddk_pataka']
    ddk_audios = []

    for task_key in ddk_tasks:
        if task_key in tasks and tasks[task_key]:
            file_path = Path(tasks[task_key])
            if file_path.exists():
                audio = prepare_data(str(file_path), pad_size=None)
                ddk_audios.append(audio)
                print(f"    ✓ {task_key}: {file_path.name}")
            else:
                ddk_audios.append(torch.zeros(16000 * 15))
                print(f"    ✗ {task_key}: 파일 없음 (0으로 채움)")
        else:
            ddk_audios.append(torch.zeros(16000 * 15))

    # 4개 태스크로 패딩/자르기
    while len(ddk_audios) < 4:
        ddk_audios.append(torch.zeros(16000 * 15))

    ddk_audios_batch = torch.stack([
        torch.nn.functional.pad(audio, (0, max(0, 16000*15 - len(audio))))[:16000*15]
        for audio in ddk_audios[:4]
    ])

    # === MPT Tasks (001, 007, 008) ===
    print("  - MPT 태스크:")
    mpt_tasks = ['mpt_ah', 'mpt_ee', 'mpt_oo']
    mpt_audios = []

    for task_key in mpt_tasks:
        if task_key in tasks and tasks[task_key]:
            file_path = Path(tasks[task_key])
            if file_path.exists():
                audio = prepare_data(str(file_path), pad_size=None)
                mpt_audios.append(audio)
                print(f"    ✓ {task_key}: {file_path.name}")
            else:
                mpt_audios.append(torch.zeros(16000 * 15))
                print(f"    ✗ {task_key}: 파일 없음 (0으로 채움)")
        else:
            mpt_audios.append(torch.zeros(16000 * 15))

    # 3개 태스크로 패딩/자르기
    while len(mpt_audios) < 3:
        mpt_audios.append(torch.zeros(16000 * 15))

    mpt_audios_batch = torch.stack([
        torch.nn.functional.pad(audio, (0, max(0, 16000*15 - len(audio))))[:16000*15]
        for audio in mpt_audios[:3]
    ])

    print("✓ 오디오 파일 로드 완료\n")

    return {
        'paragraph_segments': paragraph_segments_audio,
        'word_windows': word_windows_audio,
        'ddk_audios': ddk_audios_batch,
        'mpt_audios': mpt_audios_batch
    }


def predict_speaker(model, speaker_config):
    """단일 화자 추론"""

    speaker_id = speaker_config['speaker_id']
    tasks = speaker_config['tasks']

    print("\n" + "="*60)
    print(f"화자 추론: {speaker_id}")
    print("="*60)

    # 오디오 파일 로드
    audio_data = load_audio_files(tasks, model)

    # 텐서로 변환 및 GPU로 이동
    device = model.device

    # Paragraph segments를 텐서로 스택 (B=1, N_para, T)
    paragraph_audios_list = torch.stack(audio_data['paragraph_segments']).unsqueeze(0).to(device)

    # Word windows를 텐서로 스택 (B=1, N_word, T)
    word_audios_list = torch.stack(audio_data['word_windows']).unsqueeze(0).to(device)

    # DDK/MPT 배치
    ddk_audios_batch = audio_data['ddk_audios'].unsqueeze(0).to(device)
    mpt_audios_batch = audio_data['mpt_audios'].unsqueeze(0).to(device)

    # Lengths 계산
    paragraph_lengths = torch.tensor([len(audio_data['paragraph_segments'])], device=device)
    word_lengths = torch.tensor([len(audio_data['word_windows'])], device=device)

    # 추론 수행
    print("\n추론 실행 중...")
    with torch.no_grad():
        logits = model(
            paragraph_audios_list,
            paragraph_lengths,
            word_audios_list,
            word_lengths,
            ddk_audios_batch,
            mpt_audios_batch
        )

        # 확률 및 예측
        probabilities = torch.softmax(logits, dim=-1)
        prediction = torch.argmax(probabilities, dim=-1)

    # 결과 출력
    severity_map = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

    print("\n" + "="*60)
    print("추론 결과")
    print("="*60)
    print(f"\n화자 ID: {speaker_id}")
    print(f"\n예측 심각도: {severity_map[prediction.item()]} ({prediction.item()})")
    print(f"신뢰도: {probabilities[0, prediction].item():.4f}")

    print("\n클래스별 확률:")
    for class_id in range(3):
        class_name = severity_map[class_id]
        prob = probabilities[0, class_id].item()
        bar_length = int(prob * 40)
        bar = "█" * bar_length + "░" * (40 - bar_length)
        print(f"  {class_name:15s} [{bar}] {prob:.4f}")

    return {
        'speaker_id': speaker_id,
        'prediction': prediction.item(),
        'predicted_label': severity_map[prediction.item()],
        'confidence': probabilities[0, prediction].item(),
        'probabilities': {
            'NORMAL': probabilities[0, 0].item(),
            'MILD-MODERATE': probabilities[0, 1].item(),
            'SEVERE': probabilities[0, 2].item(),
        }
    }


def main(config_path, checkpoint_path):
    """메인 함수"""

    print("="*60)
    print("파일 입력 추론")
    print("="*60)
    print(f"설정 파일: {config_path}")
    print(f"체크포인트: {checkpoint_path}")

    # 설정 파일 로드
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)

    # 설정 검증
    speakers = validate_config(config)

    print(f"\n화자 수: {len(speakers)}명")

    # 모델 로드
    print("\n" + "="*60)
    print("모델 로드 중...")
    print("="*60)

    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        checkpoint_path,
        strict=False
    )
    model.eval()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"✓ 모델 로드 완료 (디바이스: {device})")

    # 추론 수행
    results = []
    for i, speaker_config in enumerate(speakers, 1):
        print(f"\n[{i}/{len(speakers)}]")
        result = predict_speaker(model, speaker_config)
        results.append(result)

    # 전체 결과 요약 (배치 모드인 경우)
    if len(speakers) > 1:
        print("\n" + "="*60)
        print("배치 추론 결과 요약")
        print("="*60)

        severity_map = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

        for result in results:
            print(f"\n{result['speaker_id']}: {result['predicted_label']} (신뢰도: {result['confidence']:.4f})")

        # 클래스별 분포
        prediction_counts = {0: 0, 1: 0, 2: 0}
        for result in results:
            prediction_counts[result['prediction']] += 1

        print("\n예측 분포:")
        for class_id, count in prediction_counts.items():
            print(f"  {severity_map[class_id]}: {count}명")

    print("\n프로그램 종료")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="파일 입력 추론 예제")
    parser.add_argument('--config', type=str, required=True,
                       help='화자 설정 JSON 파일 경로')
    parser.add_argument('--ckpt_path', type=str, required=True,
                       help='체크포인트 파일 경로')

    args = parser.parse_args()

    main(args.config, args.ckpt_path)
