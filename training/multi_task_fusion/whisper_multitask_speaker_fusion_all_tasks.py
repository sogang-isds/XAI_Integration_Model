import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import os
import sys
import warnings

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# torchaudio의 deprecation 경고 억제
# 이 경고들은 torchaudio 2.9의 내부 구현 변경에 대한 것으로, 현재 코드에는 영향 없음
# 참고: https://github.com/pytorch/audio/issues/3902
warnings.filterwarnings('ignore', message='.*StreamingMediaDecoder.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torchcodec.*', category=UserWarning)

from argparse import ArgumentParser
from dataset import Dataset
from common import AUDIO_DATA_HOME
from training_utils import (
    is_rank_zero, create_checkpoint_directory, find_checkpoints_in_directory,
    test_all_checkpoints, DetailedModelCheckpoint
)
from model_components import BaseWhisperModel, AttentionPooling
from torch.nn.utils.rnn import pad_sequence
import json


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

        # Paragraph 세그먼트는 split/006_segments 안에 있음
        self.paragraph_segments_base = os.path.join(base_audio_path, "split", "006_segments")

        # Word Reading 윈도우는 split/009_segments 안에 있음
        self.word_windows_base = os.path.join(base_audio_path, "split", "009_segments")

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
        import torchaudio
        waveform, sample_rate = torchaudio.load(audio_path)
        # 모노로 변환 (필요시)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        # 16kHz로 리샘플링 (필요시)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        return waveform.squeeze(0)


class MultiTaskAllTasksSpeakerFusionModel(BaseWhisperModel):
    """
    Multi-Task All Tasks Speaker Fusion 모델 (전체 태스크 통합)

    포함 태스크 (4개):
    - Paragraph Reading (Task 006): 문단 읽기
    - Word Reading (Task 009): 단어 읽기
    - DDK (Tasks 002-005): 길항반복운동 4개
    - MPT (Tasks 001, 007, 008): 연장발성 3개

    아키텍처 (공유 인코더):
    1. Paragraph segments -> Shared Whisper Encoder -> Attention Pooling -> Task Embedding [256]
    2. Word Reading windows -> Shared Whisper Encoder -> Attention Pooling -> Task Embedding [256]
    3. DDK tasks (4개) -> Shared Whisper Encoder -> Attention Pooling -> Task Embedding [256]
    4. MPT tasks (3개) -> Shared Whisper Encoder -> Attention Pooling -> Task Embedding [256]
    5. Concat [1024] -> FC [256] -> Classifier
    """

    def __init__(self, args=None):
        super().__init__(args)

        # Paragraph용 Attention Pooling
        self.paragraph_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )

        # DDK용 Attention Pooling
        self.ddk_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )

        # MPT용 Attention Pooling
        self.mpt_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )

        # Word Reading용 Attention Pooling
        self.word_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )

        # Fusion Layer: [1024] -> [256] (4개 태스크)
        self.fusion_layer = torch.nn.Sequential(
            torch.nn.Linear(1024, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )

        # Classifier는 BaseWhisperModel에서 이미 정의됨 (input_dim=256)

        # 테스트용 화자 ID 저장
        self.test_speaker_ids = []

        # 사전학습된 모델 가중치 로드 (선택적)
        pretrained_models_loaded = False
        if hasattr(args, 'pretrained_paragraph_ckpt') and args.pretrained_paragraph_ckpt:
            self.load_pretrained_paragraph_weights(args.pretrained_paragraph_ckpt)
            pretrained_models_loaded = True

        if hasattr(args, 'pretrained_ddk_ckpt') and args.pretrained_ddk_ckpt:
            self.load_pretrained_ddk_weights(args.pretrained_ddk_ckpt)
            pretrained_models_loaded = True

        if hasattr(args, 'pretrained_mpt_ckpt') and args.pretrained_mpt_ckpt:
            self.load_pretrained_mpt_weights(args.pretrained_mpt_ckpt)
            pretrained_models_loaded = True

        if hasattr(args, 'pretrained_word_ckpt') and args.pretrained_word_ckpt:
            self.load_pretrained_word_weights(args.pretrained_word_ckpt)
            pretrained_models_loaded = True

        # Encoder freeze 설정 (선택적)
        if hasattr(args, 'freeze_encoder') and args.freeze_encoder:
            if pretrained_models_loaded:
                self.freeze_whisper_encoder()
            else:
                if is_rank_zero():
                    print("\n⚠️  Warning: --freeze_encoder가 설정되었지만 사전학습 모델이 로드되지 않았습니다.")
                    print("    from scratch 학습 시에는 encoder를 freeze하지 않는 것을 권장합니다.")
                    print("    Encoder를 freeze하지 않고 진행합니다.")

        # From scratch 학습 안내 메시지
        if not pretrained_models_loaded and is_rank_zero():
            print("\n🚀 From Scratch 학습 모드")
            print("   - 사전학습된 모델 없이 처음부터 학습을 시작합니다.")
            print("   - Whisper Encoder와 모든 레이어가 함께 학습됩니다.")
            print("   - 권장사항: 충분한 epoch 수와 적절한 learning rate 설정")

    def load_pretrained_paragraph_weights(self, ckpt_path):
        """Paragraph Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained Paragraph weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict']

        # Paragraph Attention Pooling 가중치 로드
        paragraph_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in paragraph_attention_keys:
            new_key = key.replace('attention_pooling', 'paragraph_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def load_pretrained_ddk_weights(self, ckpt_path):
        """DDK Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained DDK weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict']

        # DDK Attention Pooling 가중치 로드
        ddk_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in ddk_attention_keys:
            new_key = key.replace('attention_pooling', 'ddk_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def load_pretrained_mpt_weights(self, ckpt_path):
        """MPT Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained MPT weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict']

        # MPT Attention Pooling 가중치 로드
        mpt_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in mpt_attention_keys:
            new_key = key.replace('attention_pooling', 'mpt_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def load_pretrained_word_weights(self, ckpt_path):
        """Word Reading Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained Word Reading weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict']

        # Word Reading Attention Pooling 가중치 로드
        word_attention_keys = [k for k in state_dict.keys() if 'attention_pooling' in k]
        for key in word_attention_keys:
            new_key = key.replace('attention_pooling', 'word_attention_pooling')
            if new_key in self.state_dict():
                self.state_dict()[new_key].copy_(state_dict[key])
                if is_rank_zero():
                    print(f"  ✓ Loaded: {key} -> {new_key}")

    def freeze_whisper_encoder(self):
        """Whisper Encoder와 post-processing layer 동결"""
        if is_rank_zero():
            print("\n❄️  Freezing Whisper Encoder and post-processing layer")

        for param in self.whisper_model.encoder.parameters():
            param.requires_grad = False

        for param in self.post_whisper_layer.parameters():
            param.requires_grad = False

        if is_rank_zero():
            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.parameters())
            print(f"  - 전체 파라미터: {total_params:,}")
            print(f"  - 학습 가능 파라미터: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성
        paragraph_segments_base = os.path.join(AUDIO_DATA_HOME, "split/006_segments")
        word_segments_base = os.path.join(AUDIO_DATA_HOME, "split/009_segments")
        complete_files_base = os.path.join(AUDIO_DATA_HOME, "split/complete_files")
        metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋
            train_paragraph_json = os.path.join(paragraph_segments_base, "train_006_segments_complete.json")
            valid_paragraph_json = os.path.join(paragraph_segments_base, "valid_006_segments_complete.json")
            train_word_json = os.path.join(word_segments_base, "train_009_windows_complete.json")
            valid_word_json = os.path.join(word_segments_base, "valid_009_windows_complete.json")
            train_complete_files_json = os.path.join(complete_files_base, "train_complete_files_v1.9.2.json")
            valid_complete_files_json = os.path.join(complete_files_base, "valid_complete_files_v1.9.2.json")

            self.train_dataset = MultiTaskAllTasksDataset(
                train_paragraph_json, train_word_json, train_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_paragraph_segments=self.hparams.max_paragraph_segments,
                max_word_windows=self.hparams.max_word_windows
            )
            self.valid_dataset = MultiTaskAllTasksDataset(
                valid_paragraph_json, valid_word_json, valid_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_paragraph_segments=self.hparams.max_paragraph_segments,
                max_word_windows=self.hparams.max_word_windows
            )

            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
            self.setup_class_weights(train_labels)

        if stage == "test" or stage is None:
            # 테스트용 데이터셋
            test_paragraph_json = os.path.join(paragraph_segments_base, "test_006_segments_complete.json")
            test_word_json = os.path.join(word_segments_base, "test_009_windows_complete.json")
            test_complete_files_json = os.path.join(complete_files_base, "test_complete_files_v1.9.2.json")

            self.test_dataset = MultiTaskAllTasksDataset(
                test_paragraph_json, test_word_json, test_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_paragraph_segments=self.hparams.max_paragraph_segments,
                max_word_windows=self.hparams.max_word_windows
            )

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

    def forward(self, paragraph_audios_list, paragraph_lengths,
                word_audios_list, word_lengths,
                ddk_audios_batch, mpt_audios_batch):
        """
        Args:
            paragraph_audios_list: 패딩된 Paragraph 세그먼트 리스트 (B, N_para, T)
            paragraph_lengths: 각 화자의 실제 Paragraph 세그먼트 수 (B,)
            word_audios_list: 패딩된 Word Reading 윈도우 리스트 (B, N_word, T)
            word_lengths: 각 화자의 실제 Word Reading 윈도우 수 (B,)
            ddk_audios_batch: DDK 태스크 오디오 배치 (B, 4, T)
            mpt_audios_batch: MPT 태스크 오디오 배치 (B, 3, T)
        Returns:
            logits: 분류 결과 (B, n_classes)
        """
        batch_size = len(paragraph_lengths)

        # === 1. Paragraph 처리 (공유 Encoder 사용) ===
        max_paragraph_segments = paragraph_audios_list.size(1)
        paragraph_all_segments = paragraph_audios_list.reshape(
            batch_size * max_paragraph_segments, -1
        )

        # Feature extraction - Paragraph
        paragraph_audio_list = []
        for i in range(batch_size * max_paragraph_segments):
            audio_sample = paragraph_all_segments[i].squeeze().cpu().numpy()
            paragraph_audio_list.append(audio_sample)

        paragraph_inputs = self.feature_extractor(
            paragraph_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        paragraph_input_features = paragraph_inputs.input_features.to(self.device)

        # Whisper encoder (공유) - Paragraph
        paragraph_whisper_output = self.whisper_model.encoder(paragraph_input_features).last_hidden_state

        # Post-processing (공유) - Paragraph
        paragraph_embeddings = self.post_whisper_layer(paragraph_whisper_output)
        paragraph_embeddings = paragraph_embeddings.reshape(batch_size, max_paragraph_segments, -1)

        # Attention Pooling - Paragraph
        paragraph_task_embedding, _ = self.paragraph_attention_pooling(paragraph_embeddings, paragraph_lengths)

        # === 2. Word Reading 처리 (공유 Encoder 사용) ===
        max_word_windows = word_audios_list.size(1)
        word_all_windows = word_audios_list.reshape(
            batch_size * max_word_windows, -1
        )

        # Feature extraction - Word
        word_audio_list = []
        for i in range(batch_size * max_word_windows):
            audio_sample = word_all_windows[i].squeeze().cpu().numpy()
            word_audio_list.append(audio_sample)

        word_inputs = self.feature_extractor(
            word_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        word_input_features = word_inputs.input_features.to(self.device)

        # Whisper encoder (공유) - Word
        word_whisper_output = self.whisper_model.encoder(word_input_features).last_hidden_state

        # Post-processing (공유) - Word
        word_embeddings = self.post_whisper_layer(word_whisper_output)
        word_embeddings = word_embeddings.reshape(batch_size, max_word_windows, -1)

        # Attention Pooling - Word
        word_task_embedding, _ = self.word_attention_pooling(word_embeddings, word_lengths)

        # === 3. DDK 처리 (공유 Encoder 사용) ===
        num_ddk_tasks = 4
        ddk_all_tasks = ddk_audios_batch.reshape(batch_size * num_ddk_tasks, -1)

        # Feature extraction - DDK
        ddk_audio_list = []
        for i in range(batch_size * num_ddk_tasks):
            audio_sample = ddk_all_tasks[i].squeeze().cpu().numpy()
            ddk_audio_list.append(audio_sample)

        ddk_inputs = self.feature_extractor(
            ddk_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        ddk_input_features = ddk_inputs.input_features.to(self.device)

        # Whisper encoder (공유) - DDK
        ddk_whisper_output = self.whisper_model.encoder(ddk_input_features).last_hidden_state

        # Post-processing (공유) - DDK
        ddk_embeddings = self.post_whisper_layer(ddk_whisper_output)
        ddk_embeddings = ddk_embeddings.reshape(batch_size, num_ddk_tasks, -1)

        # Attention Pooling - DDK
        ddk_lengths = torch.tensor([4] * batch_size, device=self.device)
        ddk_task_embedding, _ = self.ddk_attention_pooling(ddk_embeddings, ddk_lengths)

        # === 4. MPT 처리 (공유 Encoder 사용) ===
        num_mpt_tasks = 3
        mpt_all_tasks = mpt_audios_batch.reshape(batch_size * num_mpt_tasks, -1)

        # Feature extraction - MPT
        mpt_audio_list = []
        for i in range(batch_size * num_mpt_tasks):
            audio_sample = mpt_all_tasks[i].squeeze().cpu().numpy()
            mpt_audio_list.append(audio_sample)

        mpt_inputs = self.feature_extractor(
            mpt_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        mpt_input_features = mpt_inputs.input_features.to(self.device)

        # Whisper encoder (공유) - MPT
        mpt_whisper_output = self.whisper_model.encoder(mpt_input_features).last_hidden_state

        # Post-processing (공유) - MPT
        mpt_embeddings = self.post_whisper_layer(mpt_whisper_output)
        mpt_embeddings = mpt_embeddings.reshape(batch_size, num_mpt_tasks, -1)

        # Attention Pooling - MPT
        mpt_lengths = torch.tensor([3] * batch_size, device=self.device)
        mpt_task_embedding, _ = self.mpt_attention_pooling(mpt_embeddings, mpt_lengths)

        # === 5. Task Fusion ===
        # 4개 태스크 임베딩 결합: [B, 256] * 4 -> [B, 1024]
        fused_embedding = torch.cat([
            paragraph_task_embedding,
            word_task_embedding,
            ddk_task_embedding,
            mpt_task_embedding
        ], dim=1)

        # Fusion layer: [B, 1024] -> [B, 256]
        fused_features = self.fusion_layer(fused_embedding)

        # Classification: [B, 256] -> [B, n_classes]
        logits = self.classifier(fused_features)

        return logits

    def _shared_step(self, batch):
        paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

        # 각 화자의 실제 세그먼트/윈도우 수 계산
        paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=self.device)
        word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=self.device)

        # 패딩 처리 - Paragraph
        max_paragraph_segments = max(paragraph_lengths)
        padded_paragraph = []

        # 먼저 모든 세그먼트의 최대 길이를 찾음
        max_audio_len_paragraph = max(seg.size(0) for segs in paragraph_audios_list for seg in segs)

        for segs in paragraph_audios_list:
            # 각 세그먼트를 최대 길이로 패딩
            padded_segs_list = []
            for seg in segs:
                if seg.size(0) < max_audio_len_paragraph:
                    pad_len = max_audio_len_paragraph - seg.size(0)
                    seg = torch.cat([seg, torch.zeros(pad_len, device=seg.device)])
                padded_segs_list.append(seg)

            # 세그먼트 수 패딩
            if len(segs) < max_paragraph_segments:
                padding_count = max_paragraph_segments - len(segs)
                device = segs[0].device if len(segs) > 0 else 'cpu'
                zero_seg = torch.zeros(max_audio_len_paragraph, device=device)
                padded_segs_list.extend([zero_seg] * padding_count)

            padded_paragraph.append(torch.stack(padded_segs_list))

        padded_paragraph = torch.stack(padded_paragraph).to(self.device)

        # 패딩 처리 - Word Reading
        max_word_windows = max(word_lengths)
        padded_word = []

        # 먼저 모든 윈도우의 최대 길이를 찾음
        max_audio_len_word = max(win.size(0) for wins in word_audios_list for win in wins)

        for wins in word_audios_list:
            # 각 윈도우를 최대 길이로 패딩
            padded_wins_list = []
            for win in wins:
                if win.size(0) < max_audio_len_word:
                    pad_len = max_audio_len_word - win.size(0)
                    win = torch.cat([win, torch.zeros(pad_len, device=win.device)])
                padded_wins_list.append(win)

            # 윈도우 수 패딩
            if len(wins) < max_word_windows:
                padding_count = max_word_windows - len(wins)
                device = wins[0].device if len(wins) > 0 else 'cpu'
                zero_win = torch.zeros(max_audio_len_word, device=device)
                padded_wins_list.extend([zero_win] * padding_count)

            padded_word.append(torch.stack(padded_wins_list))

        padded_word = torch.stack(padded_word).to(self.device)

        # DDK와 MPT 패딩
        ddk_audios_batch = []
        max_audio_len_ddk = max(audio.size(0) for ddk in ddk_audios for audio in ddk)
        for ddk in ddk_audios:
            padded_ddk_list = []
            for audio in ddk:
                if audio.size(0) < max_audio_len_ddk:
                    pad_len = max_audio_len_ddk - audio.size(0)
                    audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                padded_ddk_list.append(audio)
            ddk_audios_batch.append(torch.stack(padded_ddk_list))
        ddk_audios_batch = torch.stack(ddk_audios_batch).to(self.device)

        mpt_audios_batch = []
        max_audio_len_mpt = max(audio.size(0) for mpt in mpt_audios for audio in mpt)
        for mpt in mpt_audios:
            padded_mpt_list = []
            for audio in mpt:
                if audio.size(0) < max_audio_len_mpt:
                    pad_len = max_audio_len_mpt - audio.size(0)
                    audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                padded_mpt_list.append(audio)
            mpt_audios_batch.append(torch.stack(padded_mpt_list))
        mpt_audios_batch = torch.stack(mpt_audios_batch).to(self.device)

        # Forward pass
        logits = self(padded_paragraph, paragraph_lengths,
                     padded_word, word_lengths,
                     ddk_audios_batch, mpt_audios_batch)

        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)
        return loss, y, preds

    def training_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.train_metrics.update(preds, y)
        return loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute(), on_step=False, on_epoch=True, sync_dist=True)
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.val_metrics.update(preds, y)
        self.validation_step_outputs.append({"y": y, "preds": preds})
        return {"val_loss": loss, "y": y, "preds": preds}

    def on_validation_epoch_end(self):
        val_metrics_result = self.val_metrics.compute()
        self.log_dict(val_metrics_result, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.validation_step_outputs.clear()
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        loss, y, preds = self._shared_step(batch)
        self.test_metrics.update(preds, y)

        # 화자 ID 저장 및 test_step_outputs에 추가
        _, _, _, _, _, speaker_ids = batch

        # 배치의 각 샘플에 대해 개별적으로 저장 (y와 preds의 길이와 일치하도록)
        batch_size = y.size(0)
        for i in range(batch_size):
            speaker_id = speaker_ids[i] if i < len(speaker_ids) else "unknown"
            self.test_speaker_ids.append(speaker_id)
            # BaseWhisperModel.on_test_epoch_end에서 'wav_file' 키를 기대하므로 speaker_id를 wav_file로 저장
            self.test_step_outputs.append({
                "y": y[i:i+1],
                "preds": preds[i:i+1],
                "wav_file": speaker_id
            })

        return {"test_loss": loss, "y": y, "preds": preds}

    def get_wav_file_from_batch(self, batch_idx):
        """테스트 시 화자 ID 반환"""
        if batch_idx < len(self.test_speaker_ids):
            return self.test_speaker_ids[batch_idx]
        return "unknown"

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            collate_fn=lambda x: self._collate_fn(x),
            persistent_workers=True,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=lambda x: self._collate_fn(x),
            persistent_workers=True,
            pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            collate_fn=lambda x: self._collate_fn(x),
            persistent_workers=True,
            pin_memory=True
        )

    def _collate_fn(self, batch):
        """배치 데이터 collate"""
        paragraph_audios_list = [item[0] for item in batch]
        word_audios_list = [item[1] for item in batch]
        ddk_audios = [item[2] for item in batch]
        mpt_audios = [item[3] for item in batch]
        severities = torch.tensor([item[4] for item in batch], dtype=torch.long)
        speaker_ids = [item[5] for item in batch]

        return paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, severities, speaker_ids


def main():
    parser = ArgumentParser()

    # 모델 하이퍼파라미터
    parser.add_argument("--n_classes", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--max_paragraph_segments", type=int, default=None)
    parser.add_argument("--max_word_windows", type=int, default=None)

    # GPU 설정
    parser.add_argument("--n_gpu", type=int, default=1)

    # 학습 모드
    parser.add_argument("--is_train", action="store_true")
    parser.add_argument("--is_multi_task", type=bool, default=True)

    # Pretrained 모델 경로
    parser.add_argument("--pretrained_paragraph_ckpt", type=str, default=None)
    parser.add_argument("--pretrained_ddk_ckpt", type=str, default=None)
    parser.add_argument("--pretrained_mpt_ckpt", type=str, default=None)
    parser.add_argument("--pretrained_word_ckpt", type=str, default=None)

    # Freeze encoder
    parser.add_argument("--freeze_encoder", action="store_true")

    # 모델 아키텍처
    parser.add_argument("--model_architecture", type=str, default="multitask_with_word")

    # 테스트 관련
    parser.add_argument("--test_all_checkpoints", action="store_true")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)

    args = parser.parse_args()

    # 모델 생성
    model = MultiTaskAllTasksSpeakerFusionModel(args)

    # DDP 전략 설정
    ddp_strategy = DDPStrategy(
        find_unused_parameters=False,
        static_graph=True
    )

    if args.is_train:
        # 체크포인트 디렉토리 생성
        checkpoint_dir, experiment_id = create_checkpoint_directory(
            task_code="multitask",
            is_multi_task=args.is_multi_task,
            model_architecture=args.model_architecture,
            script_path=__file__
        )

        if is_rank_zero():
            print(f"\n📁 체크포인트 저장 경로: {checkpoint_dir}")
            print(f"🆔 실험 ID: {experiment_id}\n")

        # 학습 메타데이터
        training_metadata = {
            "experiment_info": {
                "task_code": "multitask",
                "is_multi_task": args.is_multi_task,
                "model_architecture": args.model_architecture,
                "experiment_id": experiment_id,
                "checkpoint_directory": checkpoint_dir
            },
            "model_details": {
                "model_type": "Multi-Task All Tasks Speaker Fusion (전체 태스크 통합)",
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": not args.freeze_encoder,
                "decoder_trainable": False,
                "fusion_method": "Shared Encoder + Task-specific Attention Pooling",
                "max_paragraph_segments": args.max_paragraph_segments,
                "max_word_windows": args.max_word_windows,
                "num_ddk_tasks": 4,
                "num_mpt_tasks": 3
            },
            "data_preprocessing": {
                "sampling_rate": 16000,
                "max_audio_length_seconds": 30,
                "padding": "max_length",
                "truncation": True,
                "aggregation_level": "speaker"
            },
            "task_info": {
                "paragraph_task": "006",
                "word_reading_task": "009",
                "ddk_tasks": ['002', '003', '004', '005'],
                "mpt_tasks": ['001', '007', '008'],
                "task_type": "Multi-Task All Tasks (전체 태스크 통합)"
            }
        }

        # 파일명에 모델 아키텍처 정보 포함
        filename_template = f"{args.model_architecture}-{{epoch:02d}}-{{val_macro_acc:.4f}}"

        checkpoint_callback = DetailedModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=filename_template,
            save_top_k=5,
            monitor="val_macro_acc",
            mode="max",
            save_weights_only=True,
            training_metadata=training_metadata
        )

        # 실제 trainer 생성 (학습 모드)
        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            accelerator="gpu",
            devices=args.n_gpu,
            callbacks=[checkpoint_callback],
            precision="16-mixed",
            enable_progress_bar=True,
            enable_model_summary=True,
            strategy=ddp_strategy,
            log_every_n_steps=10,
            gradient_clip_val=1.0
        )

        # 학습 시작
        trainer.fit(model)

    else:
        # 테스트 모드
        trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            precision="16-mixed",
            enable_progress_bar=True,
            enable_model_summary=False
        )

        if args.test_all_checkpoints and args.checkpoint_dir:
            # 디렉토리의 모든 체크포인트 테스트
            test_checkpoint_dir = args.checkpoint_dir
            if os.path.exists(test_checkpoint_dir):
                checkpoint_files = find_checkpoints_in_directory(test_checkpoint_dir)
                if checkpoint_files:
                    test_all_checkpoints(trainer, model, checkpoint_files)
                elif is_rank_zero():
                    print("❌ 테스트할 체크포인트가 없습니다.")
                    print(f"디렉토리 확인: {test_checkpoint_dir}")
        elif args.ckpt_path:
            # 특정 체크포인트로 테스트
            trainer.test(model, ckpt_path=args.ckpt_path)
        else:
            if is_rank_zero():
                print("Warning: No checkpoint path provided for testing. Using untrained model.")
            trainer.test(model)


if __name__ == "__main__":
    main()
