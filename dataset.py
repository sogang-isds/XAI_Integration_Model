from get_features import get_features, my_padding
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader
import os
import glob
import json
import warnings


def prepare_data(wav, pad_size = 15):
    """
    First time setup of the dataset
    """
    # 기존 API 사용시 경고 무시하고 안정적인 로딩
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, sr = torchaudio.load(wav, format=None)

    # 샘플링 레이트 변환
    if sr != 16000:
        y = torchaudio.functional.resample(y, orig_freq=sr, new_freq=16000)

    # 채널 평균 (스테레오 -> 모노)
    if y.dim() > 1 and y.size(0) > 1:
        y = y.mean(0)
    elif y.dim() > 1: # 이미 모노인 경우
        y = y.squeeze(0)

    # 패딩
    y = my_padding(y, 16000*pad_size)

    return y


# ============================================================================
# 베이스 데이터셋 클래스 계층 구조
# ============================================================================

class BaseAudioDataset(Dataset):
    """
    모든 오디오 데이터셋의 추상 베이스 클래스
    공통 기능: JSON 로드, 메타데이터 처리, 통계 출력
    """
    def __init__(self, json_path, metadata_path, base_audio_path):
        self.base_audio_path = base_audio_path

        # JSON 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        # 데이터셋 타입 추출
        self.dataset_type = self._get_dataset_type(json_path)

        # 샘플 리스트 (서브클래스에서 채움)
        self.samples = []

    def _get_dataset_type(self, json_path):
        """파일명에서 데이터셋 타입 추출"""
        if "train" in json_path:
            return "Training"
        elif "valid" in json_path:
            return "Validation"
        elif "test" in json_path:
            return "Test"
        return "Unknown"

    def _should_print(self):
        """DDP 환경에서 rank 0에서만 출력"""
        return int(os.environ.get('LOCAL_RANK', 0)) == 0

    def _print_severity_distribution(self, severity_counts, unit="samples"):
        """심각도 분포 출력"""
        if not self._should_print():
            return

        severity_labels = {0: "NORMAL", 1: "MILD-MODERATE", 2: "SEVERE"}
        print(f"[{self.dataset_type} Dataset] Severity distribution:")
        for severity_code, count in sorted(severity_counts.items()):
            severity_name = severity_labels.get(severity_code, f"Unknown({severity_code})")
            print(f"  {severity_code}({severity_name}): {count} {unit}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        raise NotImplementedError("Subclasses must implement __getitem__")


class SingleFileDataset(BaseAudioDataset):
    """
    단일 파일 단위 데이터셋 베이스 클래스
    각 샘플이 하나의 오디오 파일을 반환
    """
    def __init__(self, json_path, metadata_path, base_audio_path, task_codes, pad_size=15):
        super().__init__(json_path, metadata_path, base_audio_path)
        self.task_codes = task_codes
        self.pad_size = pad_size
        self._build_samples()
        self._print_statistics()

    def _build_samples(self):
        """샘플 리스트 구성 (서브클래스에서 오버라이드 가능)"""
        for task_code in self.task_codes:
            task_key = f"task_{task_code}"
            if task_key in self.data.get('by_task', {}):
                for file_info in self.data['by_task'][task_key]['files']:
                    self.samples.append({
                        'speaker_id': file_info['speaker_id'],
                        'task_code': task_code,
                        'wav': file_info['wav'],
                        'severity': file_info['severity']
                    })

    def _print_statistics(self):
        """데이터셋 통계 출력"""
        if not self._should_print():
            return

        print(f"[{self.dataset_type} Dataset] Loaded {len(self.samples)} files from tasks: {', '.join(self.task_codes)}")

        # 태스크별 분포
        task_counts = {}
        for sample in self.samples:
            task_code = sample['task_code']
            task_counts[task_code] = task_counts.get(task_code, 0) + 1

        print(f"[{self.dataset_type} Dataset] Task distribution:")
        for task_code, count in sorted(task_counts.items()):
            print(f"  Task {task_code}: {count} files")

        # 심각도 분포
        severity_counts = {}
        for sample in self.samples:
            severity = sample['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        self._print_severity_distribution(severity_counts, "files")

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 오디오 파일 경로 구성
        audio_path = os.path.join(self.base_audio_path, sample['wav'])

        # 오디오 로드 및 전처리
        audio = prepare_data(audio_path, pad_size=self.pad_size)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        return audio, label


class SpeakerLevelDataset(BaseAudioDataset):
    """
    화자 단위 데이터셋 베이스 클래스
    화자별로 여러 오디오 파일을 리스트로 반환
    """
    def __init__(self, json_path, metadata_path, base_audio_path, max_items=None, pad_size=15):
        super().__init__(json_path, metadata_path, base_audio_path)
        self.max_items = max_items
        self.pad_size = pad_size
        self._build_samples()
        self._print_statistics()

    def _build_samples(self):
        """샘플 리스트 구성 (서브클래스에서 오버라이드)"""
        raise NotImplementedError("Subclasses must implement _build_samples")

    def _print_statistics(self):
        """데이터셋 통계 출력"""
        if not self._should_print():
            return

        total_items = sum(len(s['items']) for s in self.samples)
        avg_items = total_items / len(self.samples) if len(self.samples) > 0 else 0

        print(f"[{self.dataset_type} Dataset] Loaded {len(self.samples)} speakers with {total_items} total items")
        print(f"[{self.dataset_type} Dataset] Average items per speaker: {avg_items:.2f}")
        if self.max_items:
            print(f"[{self.dataset_type} Dataset] Maximum items per speaker: {self.max_items}")

        # 심각도 분포
        severity_counts = {}
        for sample in self.samples:
            severity = sample['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        self._print_severity_distribution(severity_counts, "speakers")

    def __getitem__(self, idx):
        """화자별 여러 아이템 반환 (서브클래스에서 오버라이드 가능)"""
        sample = self.samples[idx]

        # 화자의 모든 아이템 로드
        item_audios = []
        for item in sample['items']:
            audio_path = os.path.join(self.base_audio_path, item['wav_file'] if 'wav_file' in item else item['wav'])
            audio = prepare_data(audio_path, pad_size=self.pad_size)
            item_audios.append(audio)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        # 세그먼트들을 리스트로 반환 (collate_fn에서 패딩 처리)
        return item_audios, label, sample['speaker_id']



class DDKFusionDataset(Dataset):
    def __init__(self, json_path, metadata_path, base_audio_path, task_codes=['002', '003', '004', '005']):
        """
        DDK 태스크(002-005) 융합용 데이터셋
        json_path: complete_files JSON 파일 경로
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        task_codes: 사용할 태스크 코드 리스트
        """
        # complete_files 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path
        self.task_codes = task_codes

        # 화자별 태스크 데이터 수집
        speaker_task_data = {}

        for task_code in task_codes:
            task_key = f"task_{task_code}"
            if task_key in data['by_task']:
                for file_info in data['by_task'][task_key]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_task_data:
                        speaker_task_data[speaker_id] = {}
                    speaker_task_data[speaker_id][task_code] = file_info

        # 모든 태스크가 있는 화자만 샘플로 추가
        self.samples = []
        for speaker_id, tasks in speaker_task_data.items():
            if len(tasks) == len(task_codes):  # 모든 태스크가 있는 경우만
                sample = {
                    'speaker_id': speaker_id,
                    'severity': tasks[task_codes[0]]['severity']  # 첫 번째 태스크에서 severity 가져오기
                }

                # 각 태스크별 파일 경로 추가
                for task_code in task_codes:
                    audio_path = os.path.join(base_audio_path, tasks[task_code]['wav'])
                    sample[f'task_{task_code}_path'] = audio_path

                self.samples.append(sample)

        # DDP 환경에서는 rank 0에서만 출력
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            # 데이터셋 종류 확인 (파일명에서 추출)
            dataset_type = "Unknown"
            if "train" in json_path:
                dataset_type = "Training"
            elif "valid" in json_path:
                dataset_type = "Validation"
            elif "test" in json_path:
                dataset_type = "Test"

            print(f"[{dataset_type} Dataset] Loaded {len(self.samples)} speakers with complete DDK tasks")

            # 심각도 분포 출력
            severity_counts = {}
            for sample in self.samples:
                severity = sample['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1

            # 심각도 라벨명과 함께 출력
            severity_labels = {0: "NORMAL", 1: "MILD-MODERATE", 2: "SEVERE"}
            print(f"[{dataset_type} Dataset] Severity distribution:")
            for severity_code, count in sorted(severity_counts.items()):
                severity_name = severity_labels.get(severity_code, f"Unknown({severity_code})")
                print(f"  {severity_code}({severity_name}): {count} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 4개 DDK 태스크 오디오 로드
        audios = []
        for task_code in self.task_codes:
            audio_path = sample[f'task_{task_code}_path']
            audio = prepare_data(audio_path, pad_size=15)
            audios.append(audio)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        # audios를 하나의 텐서로 결합 (4개 오디오를 채널 차원에 쌓기)
        # [4, T] 형태로 반환
        combined_audio = torch.stack(audios, dim=0)

        return combined_audio, label, sample['speaker_id']


class DDKSingleFileDataset(SingleFileDataset):
    """DDK 태스크(002-005) 단일 파일용 데이터셋"""
    def __init__(self, json_path, metadata_path, base_audio_path, task_codes=['002', '003', '004', '005']):
        super().__init__(json_path, metadata_path, base_audio_path, task_codes, pad_size=15)


class MPTSingleFileDataset(SingleFileDataset):
    """MPT 태스크(001, 007, 008) 단일 파일용 데이터셋"""
    def __init__(self, json_path, metadata_path, base_audio_path, task_codes=['001', '007', '008']):
        super().__init__(json_path, metadata_path, base_audio_path, task_codes, pad_size=15)


class ParagraphDataset(BaseAudioDataset):
    """문단읽기 태스크(006)용 데이터셋"""
    def __init__(self, json_path, metadata_path, base_audio_path, pad_size=15):
        super().__init__(json_path, metadata_path, base_audio_path)
        self.pad_size = pad_size
        self._build_samples()
        self._print_statistics()

    def _build_samples(self):
        """세그먼트 기반 샘플 리스트 구성"""
        for speaker_id, segments in self.data.get('speaker', {}).items():
            if speaker_id in self.metadata:
                severity = self.metadata[speaker_id]['severity']
                for segment in segments:
                    self.samples.append({
                        'speaker_id': speaker_id,
                        'segment': segment,
                        'severity': severity
                    })

    def _print_statistics(self):
        """데이터셋 통계 출력"""
        if not self._should_print():
            return

        num_speakers = len(set(s['speaker_id'] for s in self.samples))
        print(f"[{self.dataset_type} Dataset] Loaded {len(self.samples)} segments from {num_speakers} speakers")

        # 심각도 분포
        severity_counts = {}
        for sample in self.samples:
            severity = sample['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        self._print_severity_distribution(severity_counts, "samples")

    def __getitem__(self, idx):
        sample = self.samples[idx]
        segment = sample['segment']

        # 오디오 파일 경로 구성
        audio_path = os.path.join(self.base_audio_path, segment['wav_file'])

        # 오디오 로드 및 전처리
        audio = prepare_data(audio_path, pad_size=self.pad_size)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        return audio, label


class WordReadingDataset(BaseAudioDataset):
    """단어읽기 태스크(009)용 데이터셋"""
    def __init__(self, json_path, metadata_path, base_audio_path, pad_size=15):
        super().__init__(json_path, metadata_path, base_audio_path)
        self.pad_size = pad_size
        self._build_samples()
        self._print_statistics()

    def _build_samples(self):
        """윈도우 기반 샘플 리스트 구성"""
        for speaker_id, windows in self.data.get('speaker', {}).items():
            if speaker_id in self.metadata:
                severity = self.metadata[speaker_id]['severity']
                for window in windows:
                    self.samples.append({
                        'speaker_id': speaker_id,
                        'window': window,
                        'severity': severity
                    })

    def _print_statistics(self):
        """데이터셋 통계 출력"""
        if not self._should_print():
            return

        num_speakers = len(set(s['speaker_id'] for s in self.samples))
        print(f"[{self.dataset_type} Dataset] Loaded {len(self.samples)} windows from {num_speakers} speakers")

        # 심각도 분포
        severity_counts = {}
        for sample in self.samples:
            severity = sample['severity']
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        self._print_severity_distribution(severity_counts, "samples")

    def __getitem__(self, idx):
        sample = self.samples[idx]
        window = sample['window']

        # 오디오 파일 경로 구성
        audio_path = os.path.join(self.base_audio_path, window['wav_file'])

        # 오디오 로드 및 전처리
        audio = prepare_data(audio_path, pad_size=self.pad_size)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        return audio, label


class SpeakerLevelWordReadingDataset(Dataset):
    """
    화자 단위 단어읽기 데이터셋 (Late Fusion용)
    화자별로 여러 윈도우를 하나의 샘플로 제공
    """
    def __init__(self, json_path, metadata_path, base_audio_path, max_windows=None):
        """
        json_path: 분할된 윈도우 JSON 파일 경로
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        max_windows: 화자당 최대 윈도우 수 (None이면 모두 사용)
        """
        # 윈도우 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            self.window_data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path
        self.max_windows = max_windows

        # 화자별로 샘플 구성
        self.samples = []
        for speaker_id, windows in self.window_data['speaker'].items():
            if speaker_id in self.metadata:
                severity = self.metadata[speaker_id]['severity']

                # max_windows 적용
                if self.max_windows is not None:
                    windows = windows[:self.max_windows]

                self.samples.append({
                    'speaker_id': speaker_id,
                    'windows': windows,
                    'severity': severity
                })

        # DDP 환경에서는 rank 0에서만 출력
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            # 데이터셋 종류 확인
            dataset_type = "Unknown"
            if "train" in json_path:
                dataset_type = "Training"
            elif "valid" in json_path:
                dataset_type = "Validation"
            elif "test" in json_path:
                dataset_type = "Test"

            total_windows = sum(len(s['windows']) for s in self.samples)
            avg_windows = total_windows / len(self.samples) if len(self.samples) > 0 else 0

            print(f"[{dataset_type} Dataset] Loaded {len(self.samples)} speakers with {total_windows} total windows")
            print(f"[{dataset_type} Dataset] Average windows per speaker: {avg_windows:.2f}")
            if self.max_windows:
                print(f"[{dataset_type} Dataset] Maximum windows per speaker: {self.max_windows}")

            # 심각도 분포 출력
            severity_counts = {}
            for sample in self.samples:
                severity = sample['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1

            severity_labels = {0: "NORMAL", 1: "MILD-MODERATE", 2: "SEVERE"}
            print(f"[{dataset_type} Dataset] Severity distribution:")
            for severity_code, count in sorted(severity_counts.items()):
                severity_name = severity_labels.get(severity_code, f"Unknown({severity_code})")
                print(f"  {severity_code}({severity_name}): {count} speakers")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 화자의 모든 윈도우 로드
        window_audios = []
        for window in sample['windows']:
            audio_path = os.path.join(self.base_audio_path, window['wav_file'])
            audio = prepare_data(audio_path, pad_size=15)
            window_audios.append(audio)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        # 윈도우들을 리스트로 반환 (collate_fn에서 패딩 처리)
        return window_audios, label, sample['speaker_id']


class SpeakerLevelParagraphDataset(Dataset):
    """
    화자 단위 문단읽기 데이터셋 (Late Fusion용)
    화자별로 여러 세그먼트를 하나의 샘플로 제공
    """
    def __init__(self, json_path, metadata_path, base_audio_path, max_segments=None):
        """
        json_path: 분할된 세그먼트 JSON 파일 경로
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        max_segments: 화자당 최대 세그먼트 수 (None이면 모두 사용)
        """
        # 세그먼트 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            self.segment_data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path
        self.max_segments = max_segments

        # 화자별로 샘플 구성
        self.samples = []
        for speaker_id, segments in self.segment_data['speaker'].items():
            if speaker_id in self.metadata:
                severity = self.metadata[speaker_id]['severity']

                # max_segments 적용
                if self.max_segments is not None:
                    segments = segments[:self.max_segments]

                self.samples.append({
                    'speaker_id': speaker_id,
                    'segments': segments,
                    'severity': severity
                })

        # DDP 환경에서는 rank 0에서만 출력
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            # 데이터셋 종류 확인
            dataset_type = "Unknown"
            if "train" in json_path:
                dataset_type = "Training"
            elif "valid" in json_path:
                dataset_type = "Validation"
            elif "test" in json_path:
                dataset_type = "Test"

            total_segments = sum(len(s['segments']) for s in self.samples)
            avg_segments = total_segments / len(self.samples) if len(self.samples) > 0 else 0

            print(f"[{dataset_type} Dataset] Loaded {len(self.samples)} speakers with {total_segments} total segments")
            print(f"[{dataset_type} Dataset] Average segments per speaker: {avg_segments:.2f}")
            if self.max_segments:
                print(f"[{dataset_type} Dataset] Maximum segments per speaker: {self.max_segments}")

            # 심각도 분포 출력
            severity_counts = {}
            for sample in self.samples:
                severity = sample['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1

            severity_labels = {0: "NORMAL", 1: "MILD-MODERATE", 2: "SEVERE"}
            print(f"[{dataset_type} Dataset] Severity distribution:")
            for severity_code, count in sorted(severity_counts.items()):
                severity_name = severity_labels.get(severity_code, f"Unknown({severity_code})")
                print(f"  {severity_code}({severity_name}): {count} speakers")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 화자의 모든 세그먼트 로드
        segment_audios = []
        for segment in sample['segments']:
            audio_path = os.path.join(self.base_audio_path, segment['wav_file'])
            audio = prepare_data(audio_path, pad_size=15)
            segment_audios.append(audio)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        # 세그먼트들을 리스트로 반환 (collate_fn에서 패딩 처리)
        return segment_audios, label, sample['speaker_id']


class MultiTaskFusionDataset(Dataset):
    """
    Multi-Task Fusion 데이터셋 (Paragraph + DDK + MPT)
    화자별로 Paragraph 세그먼트, DDK 4개 태스크, MPT 3개 태스크를 하나의 샘플로 제공
    """
    def __init__(self, paragraph_json, complete_files_json, metadata_path, base_audio_path,
                 max_segments=None, ddk_task_codes=['002', '003', '004', '005'],
                 mpt_task_codes=['001', '007', '008']):
        """
        paragraph_json: Paragraph 세그먼트 JSON 파일 경로
        complete_files_json: complete_files JSON 파일 경로 (DDK + MPT 포함)
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        max_segments: Paragraph 세그먼트 최대 개수 (None이면 모두 사용)
        ddk_task_codes: 사용할 DDK 태스크 코드 리스트
        mpt_task_codes: 사용할 MPT 태스크 코드 리스트
        """
        # Paragraph 세그먼트 데이터 로드
        with open(paragraph_json, 'r', encoding='utf-8') as f:
            self.paragraph_data = json.load(f)

        # complete_files 데이터 로드 (DDK + MPT 포함)
        with open(complete_files_json, 'r', encoding='utf-8') as f:
            complete_data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path
        self.max_segments = max_segments
        self.ddk_task_codes = ddk_task_codes
        self.mpt_task_codes = mpt_task_codes

        # Paragraph 윈도우는 split/006_windows 안에 있음
        self.paragraph_segments_base = os.path.join(base_audio_path, "split", "006_windows")

        # DDK 태스크별 화자 데이터 수집
        speaker_ddk_data = {}
        for task_code in ddk_task_codes:
            task_key = f"task_{task_code}"
            if task_key in complete_data['by_task']:
                for file_info in complete_data['by_task'][task_key]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_ddk_data:
                        speaker_ddk_data[speaker_id] = {}
                    speaker_ddk_data[speaker_id][task_code] = file_info

        # MPT 태스크별 화자 데이터 수집
        speaker_mpt_data = {}
        for task_code in mpt_task_codes:
            task_key = f"task_{task_code}"
            if task_key in complete_data['by_task']:
                for file_info in complete_data['by_task'][task_key]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_mpt_data:
                        speaker_mpt_data[speaker_id] = {}
                    speaker_mpt_data[speaker_id][task_code] = file_info

        # Paragraph, DDK, MPT 모두 있는 화자만 샘플로 추가
        self.samples = []
        for speaker_id, paragraph_segments in self.paragraph_data['speaker'].items():
            # Paragraph, DDK, MPT 모두 있고, 모든 태스크가 있는 경우만
            if (speaker_id in self.metadata and
                speaker_id in speaker_ddk_data and
                speaker_id in speaker_mpt_data):
                ddk_tasks = speaker_ddk_data[speaker_id]
                mpt_tasks = speaker_mpt_data[speaker_id]

                if (len(ddk_tasks) == len(ddk_task_codes) and
                    len(mpt_tasks) == len(mpt_task_codes)):  # 모든 태스크가 있는 경우
                    severity = self.metadata[speaker_id]['severity']

                    # max_segments 적용
                    if self.max_segments is not None:
                        paragraph_segments = paragraph_segments[:self.max_segments]

                    sample = {
                        'speaker_id': speaker_id,
                        'paragraph_segments': paragraph_segments,
                        'severity': severity
                    }

                    # DDK 태스크별 파일 경로 추가
                    for task_code in ddk_task_codes:
                        audio_path = os.path.join(base_audio_path, ddk_tasks[task_code]['wav'])
                        sample[f'ddk_task_{task_code}_path'] = audio_path

                    # MPT 태스크별 파일 경로 추가
                    for task_code in mpt_task_codes:
                        audio_path = os.path.join(base_audio_path, mpt_tasks[task_code]['wav'])
                        sample[f'mpt_task_{task_code}_path'] = audio_path

                    self.samples.append(sample)

        # DDP 환경에서는 rank 0에서만 출력
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            # 데이터셋 종류 확인
            dataset_type = "Unknown"
            if "train" in paragraph_json:
                dataset_type = "Training"
            elif "valid" in paragraph_json:
                dataset_type = "Validation"
            elif "test" in paragraph_json:
                dataset_type = "Test"

            total_paragraph_segments = sum(len(s['paragraph_segments']) for s in self.samples)
            avg_segments = total_paragraph_segments / len(self.samples) if len(self.samples) > 0 else 0

            print(f"[{dataset_type} Dataset] Multi-Task Fusion (Paragraph + DDK + MPT)")
            print(f"[{dataset_type} Dataset] Loaded {len(self.samples)} speakers with Paragraph, DDK, and MPT data")
            print(f"[{dataset_type} Dataset] Total paragraph segments: {total_paragraph_segments}")
            print(f"[{dataset_type} Dataset] Average paragraph segments per speaker: {avg_segments:.2f}")
            if self.max_segments:
                print(f"[{dataset_type} Dataset] Maximum paragraph segments per speaker: {self.max_segments}")
            print(f"[{dataset_type} Dataset] DDK tasks: {ddk_task_codes}")
            print(f"[{dataset_type} Dataset] MPT tasks: {mpt_task_codes}")

            # 심각도 분포 출력
            severity_counts = {}
            for sample in self.samples:
                severity = sample['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1

            severity_labels = {0: "NORMAL", 1: "MILD-MODERATE", 2: "SEVERE"}
            print(f"[{dataset_type} Dataset] Severity distribution:")
            for severity_code, count in sorted(severity_counts.items()):
                severity_name = severity_labels.get(severity_code, f"Unknown({severity_code})")
                print(f"  {severity_code}({severity_name}): {count} speakers")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Paragraph 세그먼트 로드
        paragraph_audios = []
        for segment in sample['paragraph_segments']:
            audio_path = os.path.join(self.paragraph_segments_base, segment['wav_file'])
            audio = prepare_data(audio_path, pad_size=15)
            paragraph_audios.append(audio)

        # DDK 태스크 로드
        ddk_audios = []
        for task_code in self.ddk_task_codes:
            audio_path = sample[f'ddk_task_{task_code}_path']
            audio = prepare_data(audio_path, pad_size=15)
            ddk_audios.append(audio)

        # MPT 태스크 로드
        mpt_audios = []
        for task_code in self.mpt_task_codes:
            audio_path = sample[f'mpt_task_{task_code}_path']
            audio = prepare_data(audio_path, pad_size=15)
            mpt_audios.append(audio)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        # Paragraph는 리스트로, DDK와 MPT는 텐서로 반환
        # DDK: [4, T] 형태
        # MPT: [3, T] 형태
        ddk_audios_tensor = torch.stack(ddk_audios, dim=0)
        mpt_audios_tensor = torch.stack(mpt_audios, dim=0)

        return paragraph_audios, ddk_audios_tensor, mpt_audios_tensor, label, sample['speaker_id']


class MPTFusionDataset(Dataset):
    def __init__(self, json_path, metadata_path, base_audio_path, task_codes=['001', '007', '008']):
        """
        MPT 태스크(001, 007, 008) 융합용 데이터셋
        json_path: complete_files JSON 파일 경로
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        task_codes: 사용할 태스크 코드 리스트
        """
        # complete_files 데이터 로드
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path
        self.task_codes = task_codes

        # 화자별 태스크 데이터 수집
        speaker_task_data = {}

        for task_code in task_codes:
            task_key = f"task_{task_code}"
            if task_key in data['by_task']:
                for file_info in data['by_task'][task_key]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_task_data:
                        speaker_task_data[speaker_id] = {}
                    speaker_task_data[speaker_id][task_code] = file_info

        # 모든 태스크가 있는 화자만 샘플로 추가
        self.samples = []
        for speaker_id, tasks in speaker_task_data.items():
            if len(tasks) == len(task_codes):  # 모든 태스크가 있는 경우만
                sample = {
                    'speaker_id': speaker_id,
                    'severity': tasks[task_codes[0]]['severity']  # 첫 번째 태스크에서 severity 가져오기
                }

                # 각 태스크별 파일 경로 추가
                for task_code in task_codes:
                    audio_path = os.path.join(base_audio_path, tasks[task_code]['wav'])
                    sample[f'task_{task_code}_path'] = audio_path

                self.samples.append(sample)

        # DDP 환경에서는 rank 0에서만 출력
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            # 데이터셋 종류 확인 (파일명에서 추출)
            dataset_type = "Unknown"
            if "train" in json_path:
                dataset_type = "Training"
            elif "valid" in json_path:
                dataset_type = "Validation"
            elif "test" in json_path:
                dataset_type = "Test"

            print(f"[{dataset_type} Dataset] Loaded {len(self.samples)} speakers with complete MPT tasks")

            # 심각도 분포 출력
            severity_counts = {}
            for sample in self.samples:
                severity = sample['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1

            # 심각도 라벨명과 함께 출력
            severity_labels = {0: "NORMAL", 1: "MILD-MODERATE", 2: "SEVERE"}
            print(f"[{dataset_type} Dataset] Severity distribution:")
            for severity_code, count in sorted(severity_counts.items()):
                severity_name = severity_labels.get(severity_code, f"Unknown({severity_code})")
                print(f"  {severity_code}({severity_name}): {count} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 3개 MPT 태스크 오디오 로드
        audios = []
        for task_code in self.task_codes:
            audio_path = sample[f'task_{task_code}_path']
            audio = prepare_data(audio_path, pad_size=15)
            audios.append(audio)

        # 라벨
        label = torch.tensor(sample['severity'], dtype=torch.long)

        # audios를 하나의 텐서로 결합 (3개 오디오를 채널 차원에 쌓기)
        # [3, T] 형태로 반환
        combined_audio = torch.stack(audios, dim=0)

        return combined_audio, label, sample['speaker_id']


class MultiTaskAllTasksDataset(Dataset):
    """
    Multi-Task All Tasks Fusion 데이터셋 (전체 태스크 통합)
    화자별로 Paragraph 세그먼트, Word Reading 윈도우, DDK 4개 태스크, MPT 3개 태스크를 하나의 샘플로 제공

    포함 태스크:
    - Paragraph Reading (Task 006)
    - Word Reading (Task 009)
    - DDK (Tasks 002, 003, 004, 005)
    - MPT (Tasks 001, 007, 008)
    """
    def __init__(self, paragraph_json, word_json, complete_files_json, metadata_path, base_audio_path,
                 max_paragraph_segments=None, max_word_windows=None,
                 ddk_task_codes=['002', '003', '004', '005'],
                 mpt_task_codes=['001', '007', '008']):
        """
        paragraph_json: Paragraph 세그먼트 JSON 파일 경로
        word_json: Word Reading 윈도우 JSON 파일 경로
        complete_files_json: complete_files JSON 파일 경로 (DDK + MPT 포함)
        metadata_path: 화자 메타데이터 JSON 파일 경로
        base_audio_path: 오디오 파일 베이스 경로
        max_paragraph_segments: Paragraph 세그먼트 최대 개수 (None이면 모두 사용)
        max_word_windows: Word Reading 윈도우 최대 개수 (None이면 모두 사용)
        ddk_task_codes: 사용할 DDK 태스크 코드 리스트
        mpt_task_codes: 사용할 MPT 태스크 코드 리스트
        """
        # Paragraph 세그먼트 데이터 로드
        with open(paragraph_json, 'r', encoding='utf-8') as f:
            self.paragraph_data = json.load(f)

        # Word Reading 윈도우 데이터 로드
        with open(word_json, 'r', encoding='utf-8') as f:
            self.word_data = json.load(f)

        # complete_files 데이터 로드 (DDK + MPT 포함)
        with open(complete_files_json, 'r', encoding='utf-8') as f:
            complete_data = json.load(f)

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.base_audio_path = base_audio_path
        self.max_paragraph_segments = max_paragraph_segments
        self.max_word_windows = max_word_windows
        self.ddk_task_codes = ddk_task_codes
        self.mpt_task_codes = mpt_task_codes

        # Paragraph 윈도우는 split/006_windows 안에 있음
        self.paragraph_segments_base = os.path.join(base_audio_path, "split", "006_windows")

        # Word Reading 윈도우는 split/009_windows 안에 있음
        self.word_windows_base = os.path.join(base_audio_path, "split", "009_windows")

        # DDK 태스크별 화자 데이터 수집
        speaker_ddk_data = {}
        for task_code in ddk_task_codes:
            task_key = f"task_{task_code}"
            if task_key in complete_data['by_task']:
                for file_info in complete_data['by_task'][task_key]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_ddk_data:
                        speaker_ddk_data[speaker_id] = {}
                    speaker_ddk_data[speaker_id][task_code] = file_info

        # MPT 태스크별 화자 데이터 수집
        speaker_mpt_data = {}
        for task_code in mpt_task_codes:
            task_key = f"task_{task_code}"
            if task_key in complete_data['by_task']:
                for file_info in complete_data['by_task'][task_key]['files']:
                    speaker_id = file_info['speaker_id']
                    if speaker_id not in speaker_mpt_data:
                        speaker_mpt_data[speaker_id] = {}
                    speaker_mpt_data[speaker_id][task_code] = file_info

        # Word Reading 화자 데이터 수집
        speaker_word_data = {}
        for speaker_id, windows in self.word_data['speaker'].items():
            speaker_word_data[speaker_id] = windows

        # Paragraph, DDK, MPT, Word Reading 모두 있는 화자만 샘플로 추가
        self.samples = []
        for speaker_id, paragraph_segments in self.paragraph_data['speaker'].items():
            # 모든 태스크가 있는 경우만
            if (speaker_id in self.metadata and
                speaker_id in speaker_ddk_data and
                speaker_id in speaker_mpt_data and
                speaker_id in speaker_word_data):
                ddk_tasks = speaker_ddk_data[speaker_id]
                mpt_tasks = speaker_mpt_data[speaker_id]
                word_windows = speaker_word_data[speaker_id]

                if (len(ddk_tasks) == len(ddk_task_codes) and
                    len(mpt_tasks) == len(mpt_task_codes) and
                    len(word_windows) > 0):  # 모든 태스크가 있는 경우
                    severity = self.metadata[speaker_id]['severity']

                    # max_segments/windows 적용
                    if self.max_paragraph_segments is not None:
                        paragraph_segments = paragraph_segments[:self.max_paragraph_segments]

                    if self.max_word_windows is not None:
                        word_windows = word_windows[:self.max_word_windows]

                    sample = {
                        'speaker_id': speaker_id,
                        'paragraph_segments': paragraph_segments,
                        'word_windows': word_windows,
                        'severity': severity
                    }

                    # DDK 태스크별 파일 경로 추가
                    for task_code in ddk_task_codes:
                        audio_path = os.path.join(base_audio_path, ddk_tasks[task_code]['wav'])
                        sample[f'ddk_task_{task_code}_path'] = audio_path

                    # MPT 태스크별 파일 경로 추가
                    for task_code in mpt_task_codes:
                        audio_path = os.path.join(base_audio_path, mpt_tasks[task_code]['wav'])
                        sample[f'mpt_task_{task_code}_path'] = audio_path

                    self.samples.append(sample)

        # DDP 환경에서는 rank 0에서만 출력
        if int(os.environ.get('LOCAL_RANK', 0)) == 0:
            # 데이터셋 종류 확인
            dataset_type = "Unknown"
            if "train" in paragraph_json:
                dataset_type = "Train"
            elif "valid" in paragraph_json:
                dataset_type = "Validation"
            elif "test" in paragraph_json:
                dataset_type = "Test"

            print(f"\n[{dataset_type} Dataset] MultiTaskAllTasks 데이터셋 로딩 완료")
            print(f"  - 총 화자 수: {len(self.samples)}명")
            print(f"  - 화자당 태스크: Paragraph + Word Reading + DDK({len(ddk_task_codes)}개 태스크) + MPT({len(mpt_task_codes)}개 태스크)")
            print(f"  - 총 태스크 수: {1 + 1 + len(ddk_task_codes) + len(mpt_task_codes)}개 (Paragraph 1개 + Word 1개 + DDK {len(ddk_task_codes)}개 + MPT {len(mpt_task_codes)}개)")

            # 심각도별 분포 출력
            from collections import Counter
            severity_counts = Counter([s['severity'] for s in self.samples])
            severity_names = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}
            print(f"  - 심각도 분포:")
            for severity_code in sorted(severity_counts.keys()):
                count = severity_counts[severity_code]
                name = severity_names.get(severity_code, f"Unknown({severity_code})")
                print(f"      {name}: {count}명")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        speaker_id = sample['speaker_id']
        severity = sample['severity']

        # Paragraph 세그먼트 로드
        paragraph_audios = []
        for seg_info in sample['paragraph_segments']:
            seg_path = os.path.join(self.paragraph_segments_base, seg_info['wav_file'])
            audio = self._load_audio(seg_path)
            paragraph_audios.append(audio)

        # Word Reading 윈도우 로드
        word_audios = []
        for win_info in sample['word_windows']:
            win_path = os.path.join(self.word_windows_base, win_info['wav_file'])
            audio = self._load_audio(win_path)
            word_audios.append(audio)

        # DDK 태스크 로드
        ddk_audios = []
        for task_code in self.ddk_task_codes:
            audio_path = sample[f'ddk_task_{task_code}_path']
            audio = self._load_audio(audio_path)
            ddk_audios.append(audio)

        # MPT 태스크 로드
        mpt_audios = []
        for task_code in self.mpt_task_codes:
            audio_path = sample[f'mpt_task_{task_code}_path']
            audio = self._load_audio(audio_path)
            mpt_audios.append(audio)

        return paragraph_audios, word_audios, ddk_audios, mpt_audios, severity, speaker_id

    def _load_audio(self, audio_path):
        """오디오 파일 로드"""
        waveform, sample_rate = torchaudio.load(audio_path)
        # 모노로 변환 (필요시)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        # 16kHz로 리샘플링 (필요시)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        return waveform.squeeze(0)