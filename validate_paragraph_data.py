#!/usr/bin/env python3
"""
문단읽기 데이터셋 검증 스크립트
각 화자당 6개의 세그먼트가 있는지 확인합니다.
"""

import json
import os

# .env 파일에서 AUDIO_DATA_HOME 읽기
def load_env_var():
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                if line.startswith('AUDIO_DATA_HOME='):
                    return line.strip().split('=', 1)[1]
    return os.path.join(os.path.dirname(__file__), 'data')

AUDIO_DATA_HOME = load_env_var()

def validate_paragraph_dataset():
    """
    문단읽기 데이터셋에서 각 화자당 세그먼트 수가 6개인지 검증
    """
    # 파일 경로 설정
    segments_base = os.path.join(AUDIO_DATA_HOME, "split/006_segments")
    metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

    datasets = {
        'train': os.path.join(segments_base, "train_006_segments_complete.json"),
        'valid': os.path.join(segments_base, "valid_006_segments_complete.json"),
        'test': os.path.join(segments_base, "test_006_segments_complete.json")
    }

    # 메타데이터 로드
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    total_speakers = len(metadata)
    print(f"전체 화자 수: {total_speakers}")

    all_validation_passed = True

    for dataset_name, json_path in datasets.items():
        print(f"\n=== {dataset_name.upper()} 데이터셋 검증 ===")

        # 세그먼트 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            segment_data = json.load(f)

        speakers_in_dataset = segment_data['speaker']
        dataset_speakers = len(speakers_in_dataset)

        # 각 화자별 세그먼트 수 계산
        segments_per_speaker = {}
        total_segments = 0

        for speaker_id, segments in speakers_in_dataset.items():
            segment_count = len(segments)
            segments_per_speaker[speaker_id] = segment_count
            total_segments += segment_count

        # 예상 데이터 수 계산 (화자 수 * 6)
        expected_total = dataset_speakers * 6

        print(f"데이터셋 내 화자 수: {dataset_speakers}")
        print(f"총 세그먼트 수: {total_segments}")
        print(f"예상 세그먼트 수 (화자 수 * 6): {expected_total}")

        # 검증 결과
        if total_segments == expected_total:
            print("✅ 검증 통과: 총 데이터 수가 올바릅니다.")
        else:
            print("❌ 검증 실패: 총 데이터 수가 예상과 다릅니다.")
            all_validation_passed = False

        # 각 화자별 세그먼트 수 검증
        speakers_with_wrong_segments = []
        for speaker_id, count in segments_per_speaker.items():
            if count != 6:
                speakers_with_wrong_segments.append((speaker_id, count))

        if not speakers_with_wrong_segments:
            print("✅ 검증 통과: 모든 화자가 정확히 6개의 세그먼트를 가지고 있습니다.")
        else:
            print(f"❌ 검증 실패: {len(speakers_with_wrong_segments)}명의 화자가 6개가 아닌 세그먼트를 가지고 있습니다:")
            for speaker_id, count in speakers_with_wrong_segments:
                print(f"  - 화자 {speaker_id}: {count}개 세그먼트")
            all_validation_passed = False

        # 세그먼트 수 분포 출력
        segment_counts = {}
        for count in segments_per_speaker.values():
            segment_counts[count] = segment_counts.get(count, 0) + 1

        print("세그먼트 수별 화자 분포:")
        for count, speaker_count in sorted(segment_counts.items()):
            print(f"  {count}개 세그먼트: {speaker_count}명")

    print(f"\n=== 전체 검증 결과 ===")
    if all_validation_passed:
        print("✅ 모든 데이터셋이 검증을 통과했습니다!")
    else:
        print("❌ 일부 데이터셋에서 문제가 발견되었습니다.")

    return all_validation_passed

if __name__ == "__main__":
    validate_paragraph_dataset()