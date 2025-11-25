#!/usr/bin/env python3
"""
03_file_inference.py용 JSON 설정 파일 생성 스크립트

이 스크립트는 기존 데이터셋에서 화자의 태스크 파일 경로를 읽어
JSON 설정 파일을 자동으로 생성합니다.

사용법:
    # 화자 목록 확인
    python examples/create_config.py --list

    # 단일 화자 설정 파일 생성
    python examples/create_config.py --speaker_id SPK013 --output single_config.json

    # 배치 설정 파일 생성
    python examples/create_config.py --batch SPK013 SPK014 SPK018 --output batch_config.json
"""

import json
import argparse
from pathlib import Path


# 데이터 경로
DATA_ROOT = Path("${AUDIO_DATA_HOME}")
JSON_FILE = DATA_ROOT / "split/all_files/test_all_files_v1.9.2.json"

# 태스크 매핑
TASK_MAPPING = {
    '001': 'mpt_ah',      # MPT 아
    '002': 'ddk_puh',     # DDK 퍼
    '003': 'ddk_tuh',     # DDK 터
    '004': 'ddk_kuh',     # DDK 커
    '005': 'ddk_pataka',  # DDK 퍼터커
    '006': 'paragraph',   # 문단 읽기 (필수)
    '007': 'mpt_ee',      # MPT 이
    '008': 'mpt_oo',      # MPT 우
    '009': 'word',        # 단어 읽기 (필수)
}


def load_speaker_files(speaker_id):
    """JSON에서 특정 화자의 모든 태스크 파일 경로 가져오기"""

    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    speaker_files = {}
    speaker_info = None

    # 각 태스크별로 화자 파일 찾기
    for task_code, task_data in data['by_task'].items():
        task_num = task_code.split('_')[1]  # 'task_001' -> '001'

        for file_info in task_data['files']:
            if file_info['speaker_id'] == speaker_id:
                wav_path = DATA_ROOT / file_info['wav']

                if wav_path.exists():
                    task_key = TASK_MAPPING[task_num]
                    speaker_files[task_key] = str(wav_path)

                    # 화자 정보 저장
                    if speaker_info is None:
                        speaker_info = {
                            'severity': file_info['severity'],
                            'severity_label': file_info['severity_label'],
                            'gender_label': file_info['gender_label'],
                            'age': file_info['age'],
                        }
                break

    return speaker_files, speaker_info


def create_single_config(speaker_id, output_file=None):
    """단일 화자 설정 파일 생성"""

    print(f"설정 파일 생성: {speaker_id}")

    # 화자 파일 로드
    tasks, info = load_speaker_files(speaker_id)

    if not tasks:
        print(f"❌ 화자를 찾을 수 없습니다: {speaker_id}")
        return None

    # 화자 정보 출력
    print(f"  - 심각도: {info['severity']} ({info['severity_label']})")
    print(f"  - 성별/나이: {info['gender_label']} {info['age']}세")
    print(f"  - 태스크 수: {len(tasks)}개")

    # 설정 생성
    config = {
        "speaker_id": speaker_id,
        "tasks": tasks,
        "metadata": info
    }

    # 파일 저장
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"✓ 저장: {output_file}")

        # 실행 명령어 안내
        print(f"\n실행 명령어:")
        print(f"python examples/03_file_inference.py \\")
        print(f"  --config {output_file} \\")
        print(f"  --ckpt_path checkpoints/best_model.ckpt")

    return config


def create_batch_config(speaker_ids, output_file=None):
    """배치 설정 파일 생성"""

    print(f"배치 설정 파일 생성: {len(speaker_ids)}명")

    speakers = []

    for speaker_id in speaker_ids:
        print(f"\n화자: {speaker_id}")

        tasks, info = load_speaker_files(speaker_id)

        if not tasks:
            print(f"  ❌ 화자를 찾을 수 없습니다")
            continue

        print(f"  - 심각도: {info['severity']} ({info['severity_label']})")
        print(f"  - 태스크 수: {len(tasks)}개")

        speakers.append({
            "speaker_id": speaker_id,
            "tasks": tasks,
            "metadata": info
        })

    # 설정 생성
    config = {
        "speakers": speakers
    }

    # 파일 저장
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"\n✓ 저장: {output_file}")
        print(f"  화자 수: {len(speakers)}명")

        # 실행 명령어 안내
        print(f"\n실행 명령어:")
        print(f"python examples/03_file_inference.py \\")
        print(f"  --config {output_file} \\")
        print(f"  --ckpt_path checkpoints/best_model.ckpt")

    return config


def list_available_speakers(limit=20):
    """사용 가능한 화자 목록 출력"""

    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 화자별로 그룹화
    speaker_info = {}

    for task_code, task_data in data['by_task'].items():
        for file_info in task_data['files']:
            speaker_id = file_info['speaker_id']

            if speaker_id not in speaker_info:
                speaker_info[speaker_id] = {
                    'severity': file_info['severity'],
                    'severity_label': file_info['severity_label'],
                    'gender_label': file_info['gender_label'],
                    'age': file_info['age'],
                    'tasks': []
                }

            speaker_info[speaker_id]['tasks'].append(task_code)

    # 출력
    print("="*60)
    print("사용 가능한 화자 목록 (테스트 세트)")
    print("="*60)

    severity_map = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

    for i, (speaker_id, info) in enumerate(list(speaker_info.items())[:limit], 1):
        severity_eng = severity_map.get(info['severity'], 'Unknown')
        print(f"{i:2d}. {speaker_id:10s} | "
              f"심각도: {info['severity']}({severity_eng:15s}) | "
              f"{info['gender_label']} {info['age']}세 | "
              f"태스크: {len(info['tasks'])}개")

    if len(speaker_info) > limit:
        print(f"\n... 외 {len(speaker_info) - limit}명")

    print(f"\n전체 화자 수: {len(speaker_info)}명")


def create_example_configs():
    """예제 설정 파일 생성"""

    print("="*60)
    print("예제 설정 파일 생성")
    print("="*60)

    # 단일 화자 예제
    print("\n[1] 단일 화자 설정")
    create_single_config("SPK013", "examples/config_single.json")

    # 배치 예제
    print("\n[2] 배치 설정")
    create_batch_config(
        ["SPK013", "SPK014", "SPK018"],
        "examples/config_batch.json"
    )

    print("\n"+"="*60)
    print("예제 설정 파일 생성 완료!")
    print("="*60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JSON 설정 파일 생성")
    parser.add_argument('--speaker_id', type=str, default=None,
                       help='화자 ID (단일 모드)')
    parser.add_argument('--batch', nargs='+', default=None,
                       help='화자 ID 목록 (배치 모드)')
    parser.add_argument('--output', type=str, default=None,
                       help='출력 파일 경로')
    parser.add_argument('--list', action='store_true',
                       help='사용 가능한 화자 목록 출력')
    parser.add_argument('--example', action='store_true',
                       help='예제 설정 파일 생성')

    args = parser.parse_args()

    if args.list:
        # 화자 목록 출력
        list_available_speakers()

    elif args.example:
        # 예제 설정 파일 생성
        create_example_configs()

    elif args.speaker_id:
        # 단일 화자 설정 생성
        create_single_config(args.speaker_id, args.output)

    elif args.batch:
        # 배치 설정 생성
        create_batch_config(args.batch, args.output)

    else:
        print("오류: --speaker_id, --batch, --list, 또는 --example 중 하나를 지정해야 합니다.")
        print("\n사용 예시:")
        print("  화자 목록:     python examples/create_config.py --list")
        print("  예제 생성:     python examples/create_config.py --example")
        print("  단일 화자:     python examples/create_config.py --speaker_id SPK013 --output config.json")
        print("  배치:          python examples/create_config.py --batch SPK013 SPK014 --output batch.json")
