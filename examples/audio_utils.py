#!/usr/bin/env python3
"""
오디오 처리 유틸리티 함수

XAI_DATA의 검증된 슬라이딩 윈도우 및 무음 감지 로직을 이식
"""

from pydub import AudioSegment
from pydub.silence import detect_silence
import torch
import numpy as np
from typing import List, Tuple, Optional


def detect_silence_segments(
    audio: torch.Tensor,
    sample_rate: int = 16000,
    min_silence_len: int = 300,
    silence_thresh: int = -40
) -> List[Tuple[float, float]]:
    """
    무음 구간 감지

    Args:
        audio: torch.Tensor, 1D 오디오 시퀀스
        sample_rate: 샘플링 레이트
        min_silence_len: 최소 무음 길이 (ms)
        silence_thresh: 무음 임계값 (dBFS)

    Returns:
        [(start_sec, end_sec), ...] 초 단위 무음 구간 리스트
    """
    # torch → numpy → int16
    audio_np = audio.cpu().numpy()
    audio_int16 = (audio_np * 32767).astype(np.int16)

    # pydub AudioSegment 생성
    audio_segment = AudioSegment(
        audio_int16.tobytes(),
        frame_rate=sample_rate,
        sample_width=2,
        channels=1
    )

    # 무음 구간 감지
    silence_ranges = detect_silence(
        audio_segment,
        min_silence_len=min_silence_len,
        silence_thresh=silence_thresh
    )

    # 밀리초 → 초 변환
    return [(start/1000.0, end/1000.0) for start, end in silence_ranges]


def find_nearest_silence(
    target_time: float,
    silence_segments: List[Tuple[float, float]],
    search_range: float = 5.0
) -> Optional[float]:
    """
    목표 시간에서 가장 가까운 무음 구간의 중간 지점 찾기

    Args:
        target_time: 목표 시간 (초)
        silence_segments: 무음 구간 리스트 [(start, end), ...]
        search_range: 탐색 범위 (초)

    Returns:
        가장 가까운 무음 구간의 중간점 (초), 없으면 None
    """
    min_distance = float('inf')
    nearest_point = None

    for start, end in silence_segments:
        mid_point = (start + end) / 2.0

        # 탐색 범위 내에 있는지 확인
        if abs(mid_point - target_time) <= search_range:
            distance = abs(mid_point - target_time)
            if distance < min_distance:
                min_distance = distance
                nearest_point = mid_point

    return nearest_point


def segment_audio_with_sliding_window(
    audio: torch.Tensor,
    window_size: float = 20.0,
    overlap: float = 0.5,
    sample_rate: int = 16000,
    use_silence_detection: bool = True,
    silence_thresh: int = -40,
    min_silence_len: int = 300,
    snap_range: float = 5.0
) -> List[torch.Tensor]:
    """
    슬라이딩 윈도우 방식으로 오디오 세그먼테이션 (무음 감지 기반 경계 조정 포함)

    Args:
        audio: torch.Tensor, 1D 오디오 시퀀스
        window_size: 윈도우 크기 (초)
        overlap: 오버랩 비율 (0.0~1.0)
        sample_rate: 샘플링 레이트
        use_silence_detection: 무음 감지 사용 여부
        silence_thresh: 무음 임계값 (dBFS)
        min_silence_len: 최소 무음 길이 (ms)
        snap_range: 경계 조정 범위 (초)

    Returns:
        세그먼트 리스트 [segment1, segment2, ...]
    """
    total_duration = audio.size(0) / sample_rate
    window_samples = int(window_size * sample_rate)
    stride = window_size * (1.0 - overlap)

    # 너무 짧은 오디오 처리
    if total_duration < window_size * 0.5:
        # 패딩
        if audio.size(0) < window_samples:
            padding = torch.zeros(window_samples - audio.size(0))
            return [torch.cat([audio, padding])]
        else:
            return [audio[:window_samples]]

    # 무음 구간 감지
    silence_segments = []
    if use_silence_detection:
        silence_segments = detect_silence_segments(
            audio, sample_rate, min_silence_len, silence_thresh
        )

    # 슬라이딩 윈도우 생성
    segments = []
    start_time = 0.0
    window_idx = 0

    while start_time < total_duration:
        end_time = min(start_time + window_size, total_duration)

        # 너무 짧은 윈도우 건너뛰기 (50% 미만)
        if end_time - start_time < window_size * 0.5:
            break

        # 경계 조정 (무음 감지 사용 시)
        adjusted_start = start_time
        adjusted_end = end_time

        if use_silence_detection and silence_segments:
            # 시작 지점 조정 (첫 윈도우 제외)
            if window_idx > 0:
                nearest = find_nearest_silence(start_time, silence_segments, snap_range)
                if nearest is not None:
                    adjusted_start = nearest

            # 끝 지점 조정 (마지막 윈도우 제외)
            if end_time < total_duration:
                nearest = find_nearest_silence(end_time, silence_segments, snap_range)
                if nearest is not None:
                    adjusted_end = nearest

        # 샘플 인덱스 변환
        start_sample = int(adjusted_start * sample_rate)
        end_sample = int(adjusted_end * sample_rate)
        end_sample = min(end_sample, audio.size(0))

        segment = audio[start_sample:end_sample]

        # 패딩 처리
        if segment.size(0) < window_samples:
            padding = torch.zeros(window_samples - segment.size(0))
            segment = torch.cat([segment, padding])
        elif segment.size(0) > window_samples:
            # 너무 길면 자르기
            segment = segment[:window_samples]

        segments.append(segment)
        start_time += stride
        window_idx += 1

    # 세그먼트가 없는 경우 처리
    if not segments:
        if audio.size(0) >= window_samples:
            return [audio[:window_samples]]
        else:
            padding = torch.zeros(window_samples - audio.size(0))
            return [torch.cat([audio, padding])]

    return segments
