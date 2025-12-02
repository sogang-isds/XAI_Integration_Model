"""
Multi-Task Retrieval Model

유사 음성 검색 + 심각도 분류를 위한 하이브리드 모델
- 태스크별 Post-Processing Layer (DDK, MPT, Paragraph, Word)
- Dual Pooling (Attention + Mean) 으로 음향적 특성 보존
- Embedding Projection Head (256 -> 128) + L2 정규화
- Ordinal-Aware Contrastive Loss + CrossEntropy 결합
"""

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import os
import sys
import warnings

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

# torchaudio의 deprecation 경고 억제
warnings.filterwarnings('ignore', message='.*StreamingMediaDecoder.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torchcodec.*', category=UserWarning)

from argparse import ArgumentParser
from dataset import MultiTaskAllTasksDataset
from common import AUDIO_DATA_HOME
from training_utils import (
    is_rank_zero, create_checkpoint_directory, find_checkpoints_in_directory,
    test_all_checkpoints, DetailedModelCheckpoint
)
from model_components import BaseWhisperModel, DualPooling
from training.multi_task_fusion.multi_level_retrieval.ordinal_contrastive_loss import HybridLoss


class TaskSpecificPostProcessing(torch.nn.Module):
    """
    태스크별 Post-Processing Layer

    각 태스크의 특성에 맞게 Whisper 임베딩을 변환:
    - DDK: 조음 속도, 규칙성 특화
    - MPT: 안정성, 떨림 특화
    - Paragraph: 운율, 억양 특화
    - Word: 명료도, 발음 특화
    """

    def __init__(self, input_dim=1280, hidden_dim=512, output_dim=256, dropout_rate=0.1):
        """
        Args:
            input_dim: Whisper encoder 출력 차원 (small=768, medium=1024, large=1280)
            hidden_dim: 중간 레이어 차원
            output_dim: 출력 임베딩 차원
            dropout_rate: Dropout 비율
        """
        super(TaskSpecificPostProcessing, self).__init__()

        self.layers = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(hidden_dim, output_dim),
            torch.nn.LayerNorm(output_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate)
        )

    def forward(self, x):
        """
        Args:
            x: Whisper encoder 출력, shape (B*N, T, input_dim)

        Returns:
            output: 변환된 임베딩, shape (B*N, output_dim)
        """
        # 시퀀스 차원에 대해 평균 풀링 후 레이어 통과
        x_pooled = x.mean(dim=1)  # (B*N, input_dim)
        return self.layers(x_pooled)


class EmbeddingProjectionHead(torch.nn.Module):
    """
    Embedding Projection Head

    태스크 임베딩을 검색용 저차원 공간으로 매핑하고 L2 정규화
    """

    def __init__(self, input_dim=256, output_dim=128, dropout_rate=0.1):
        """
        Args:
            input_dim: 입력 임베딩 차원
            output_dim: 출력 임베딩 차원 (검색용)
            dropout_rate: Dropout 비율
        """
        super(EmbeddingProjectionHead, self).__init__()

        self.projection = torch.nn.Sequential(
            torch.nn.Linear(input_dim, output_dim),
            torch.nn.LayerNorm(output_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout_rate),
            torch.nn.Linear(output_dim, output_dim)
        )

    def forward(self, x):
        """
        Args:
            x: 태스크 임베딩, shape (B, input_dim)

        Returns:
            output: L2 정규화된 검색용 임베딩, shape (B, output_dim)
        """
        projected = self.projection(x)
        # L2 정규화 for cosine similarity
        return F.normalize(projected, p=2, dim=-1)


class MultiTaskRetrievalModel(BaseWhisperModel):
    """
    Multi-Task Retrieval Model (하이브리드: 검색 + 분류)

    아키텍처:
    1. [FREEZE] Whisper Encoder (pretrained)
    2. [TRAINABLE] Task-Specific Post-Processing (x4)
    3. [TRAINABLE] Task-Specific Dual Pooling (x4)
    4. [TRAINABLE] Embedding Projection Heads (x4)
    5. [TRAINABLE] Fusion + Classifier

    Loss = α × OrdinalContrastiveLoss + β × CrossEntropyLoss
    """

    def __init__(self, args=None):
        super().__init__(args)

        # Hyperparameters
        self.contrastive_weight = getattr(args, 'contrastive_weight', 0.5)
        self.classification_weight = getattr(args, 'classification_weight', 0.5)
        self.temperature = getattr(args, 'temperature', 0.07)

        # Task weights for contrastive loss
        self.task_weights = {
            'paragraph': getattr(args, 'paragraph_weight', 0.3),
            'word': getattr(args, 'word_weight', 0.2),
            'ddk': getattr(args, 'ddk_weight', 0.3),
            'mpt': getattr(args, 'mpt_weight', 0.2)
        }

        # Whisper encoder 출력 차원 (small 모델 기준)
        whisper_output_dim = 768  # whisper-small

        # === Task-Specific Post-Processing Layers ===
        self.paragraph_post_processing = TaskSpecificPostProcessing(
            input_dim=whisper_output_dim, hidden_dim=512, output_dim=256
        )
        self.word_post_processing = TaskSpecificPostProcessing(
            input_dim=whisper_output_dim, hidden_dim=512, output_dim=256
        )
        self.ddk_post_processing = TaskSpecificPostProcessing(
            input_dim=whisper_output_dim, hidden_dim=512, output_dim=256
        )
        self.mpt_post_processing = TaskSpecificPostProcessing(
            input_dim=whisper_output_dim, hidden_dim=512, output_dim=256
        )

        # === Task-Specific Dual Pooling ===
        self.paragraph_dual_pooling = DualPooling(
            input_dim=256, hidden_dim=128, output_dim=256
        )
        self.word_dual_pooling = DualPooling(
            input_dim=256, hidden_dim=128, output_dim=256
        )
        self.ddk_dual_pooling = DualPooling(
            input_dim=256, hidden_dim=128, output_dim=256
        )
        self.mpt_dual_pooling = DualPooling(
            input_dim=256, hidden_dim=128, output_dim=256
        )

        # === Embedding Projection Heads ===
        self.paragraph_projection = EmbeddingProjectionHead(
            input_dim=256, output_dim=128
        )
        self.word_projection = EmbeddingProjectionHead(
            input_dim=256, output_dim=128
        )
        self.ddk_projection = EmbeddingProjectionHead(
            input_dim=256, output_dim=128
        )
        self.mpt_projection = EmbeddingProjectionHead(
            input_dim=256, output_dim=128
        )

        # === Fusion Layer ===
        # 4개 태스크 임베딩 결합: [128 * 4 = 512] -> [256]
        self.fusion_layer = torch.nn.Sequential(
            torch.nn.Linear(512, 256),
            torch.nn.LayerNorm(256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )

        # Classifier는 BaseWhisperModel에서 이미 정의됨 (input_dim=256)

        # 테스트용 화자 ID 저장
        self.test_speaker_ids = []

        # Hybrid Loss 초기화 (class weights는 setup에서 설정)
        self.hybrid_loss = None

        # 사전학습된 분류 모델 가중치 로드 (선택적)
        if hasattr(args, 'pretrained_classifier_ckpt') and args.pretrained_classifier_ckpt:
            self.load_pretrained_classifier_weights(args.pretrained_classifier_ckpt)

        # Encoder freeze 설정 (기본값: True)
        freeze_encoder = getattr(args, 'freeze_encoder', True)
        if freeze_encoder:
            self.freeze_whisper_encoder()
            if is_rank_zero():
                print("\n🧊 Whisper Encoder Frozen")
                print("   - Post-Processing, Pooling, Projection만 학습됩니다.")

    def load_pretrained_classifier_weights(self, ckpt_path):
        """
        기존 분류 모델의 가중치 로드

        Stage 1에서 학습된 분류 모델의 가중치를 로드하여
        Stage 2 Metric Learning의 초기화로 사용
        """
        if is_rank_zero():
            print(f"\n📦 Loading pretrained classifier weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = checkpoint['state_dict']

        # 호환되는 키만 로드
        model_state_dict = self.state_dict()
        loaded_keys = []

        for key, value in state_dict.items():
            if key in model_state_dict and model_state_dict[key].shape == value.shape:
                model_state_dict[key].copy_(value)
                loaded_keys.append(key)

        if is_rank_zero():
            print(f"  ✓ Loaded {len(loaded_keys)} parameters")

    def freeze_whisper_encoder(self):
        """Whisper encoder의 파라미터를 freeze"""
        if is_rank_zero():
            print("\n🧊 Freezing Whisper encoder...")

        for param in self.whisper_model.encoder.parameters():
            param.requires_grad = False

        if is_rank_zero():
            trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.parameters())
            print(f"  - 전체 파라미터: {total_params:,}")
            print(f"  - 학습 가능 파라미터: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성
        paragraph_windows_base = os.path.join(AUDIO_DATA_HOME, "split/006_windows")
        word_segments_base = os.path.join(AUDIO_DATA_HOME, "split/009_windows")
        complete_files_base = os.path.join(AUDIO_DATA_HOME, "split/complete_files")
        metadata_path = os.path.join(AUDIO_DATA_HOME, "split/speaker_metadata_v1.9.2.json")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋
            train_paragraph_json = os.path.join(paragraph_windows_base, "train_006_windows_complete.json")
            valid_paragraph_json = os.path.join(paragraph_windows_base, "valid_006_windows_complete.json")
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

            # Hybrid Loss 초기화
            self.hybrid_loss = HybridLoss(
                temperature=self.temperature,
                contrastive_weight=self.contrastive_weight,
                classification_weight=self.classification_weight,
                task_weights=self.task_weights,
                class_weights=self.class_weights
            )

        if stage == "test" or stage is None:
            # 테스트용 데이터셋
            test_paragraph_json = os.path.join(paragraph_windows_base, "test_006_windows_complete.json")
            test_word_json = os.path.join(word_segments_base, "test_009_windows_complete.json")
            test_complete_files_json = os.path.join(complete_files_base, "test_complete_files_v1.9.2.json")

            self.test_dataset = MultiTaskAllTasksDataset(
                test_paragraph_json, test_word_json, test_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_paragraph_segments=self.hparams.max_paragraph_segments,
                max_word_windows=self.hparams.max_word_windows
            )

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

            # Hybrid Loss가 없으면 초기화
            if self.hybrid_loss is None:
                self.hybrid_loss = HybridLoss(
                    temperature=self.temperature,
                    contrastive_weight=self.contrastive_weight,
                    classification_weight=self.classification_weight,
                    task_weights=self.task_weights,
                    class_weights=self.class_weights
                )

    def _process_task_audio(self, audio_batch, post_processing_layer):
        """
        태스크별 오디오 처리 (Whisper Encoder + Post-Processing)

        Args:
            audio_batch: 오디오 배치 (list or tensor)
            post_processing_layer: 해당 태스크의 post-processing layer

        Returns:
            embeddings: 처리된 임베딩, shape (B, N, 256)
        """
        # Feature extraction
        if isinstance(audio_batch, list):
            audio_list = []
            for audio in audio_batch:
                if isinstance(audio, torch.Tensor):
                    audio_list.append(audio.squeeze().cpu().numpy())
                else:
                    audio_list.append(audio)
        else:
            batch_size, num_items = audio_batch.shape[:2]
            audio_batch_flat = audio_batch.reshape(batch_size * num_items, -1)
            audio_list = [audio_batch_flat[i].squeeze().cpu().numpy()
                         for i in range(audio_batch_flat.shape[0])]

        inputs = self.feature_extractor(
            audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        input_features = inputs.input_features.to(self.device)

        # Whisper encoder (frozen)
        with torch.no_grad() if not self.whisper_model.encoder.training else torch.enable_grad():
            whisper_output = self.whisper_model.encoder(input_features).last_hidden_state

        # Task-specific post-processing
        embeddings = post_processing_layer(whisper_output)

        return embeddings

    def forward(self, paragraph_audios_list, paragraph_lengths,
                word_audios_list, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                return_embeddings=False, return_explanations=False):
        """
        Args:
            paragraph_audios_list: 패딩된 Paragraph 세그먼트 리스트 (B, N_para, T)
            paragraph_lengths: 각 화자의 실제 Paragraph 세그먼트 수 (B,)
            word_audios_list: 패딩된 Word Reading 윈도우 리스트 (B, N_word, T)
            word_lengths: 각 화자의 실제 Word Reading 윈도우 수 (B,)
            ddk_audios_batch: DDK 태스크 오디오 배치 (B, 4, T)
            mpt_audios_batch: MPT 태스크 오디오 배치 (B, 3, T)
            return_embeddings: 검색용 임베딩 반환 여부
            return_explanations: XAI를 위한 중간 값들을 반환할지 여부

        Returns:
            logits: 분류 결과 (B, n_classes)
            task_embeddings (optional): 검색용 임베딩 딕셔너리
            explanations (optional): XAI를 위한 중간 값들이 담긴 딕셔너리
        """
        batch_size = len(paragraph_lengths)

        # === 1. Paragraph 처리 ===
        max_paragraph_segments = paragraph_audios_list.size(1)
        paragraph_all_segments = paragraph_audios_list.reshape(
            batch_size * max_paragraph_segments, -1
        )

        # Feature extraction - Paragraph
        paragraph_audio_list = [paragraph_all_segments[i].squeeze().cpu().numpy()
                               for i in range(batch_size * max_paragraph_segments)]

        paragraph_inputs = self.feature_extractor(
            paragraph_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        paragraph_input_features = paragraph_inputs.input_features.to(self.device)

        # Whisper encoder - Paragraph
        paragraph_whisper_output = self.whisper_model.encoder(paragraph_input_features).last_hidden_state

        # Task-specific Post-processing - Paragraph
        paragraph_embeddings = self.paragraph_post_processing(paragraph_whisper_output)
        paragraph_embeddings = paragraph_embeddings.reshape(batch_size, max_paragraph_segments, -1)

        # Dual Pooling - Paragraph
        paragraph_pooled, paragraph_attention_weights = self.paragraph_dual_pooling(
            paragraph_embeddings, paragraph_lengths
        )

        # Embedding Projection - Paragraph
        paragraph_emb = self.paragraph_projection(paragraph_pooled)

        # === 2. Word Reading 처리 ===
        max_word_windows = word_audios_list.size(1)
        word_all_windows = word_audios_list.reshape(
            batch_size * max_word_windows, -1
        )

        # Feature extraction - Word
        word_audio_list = [word_all_windows[i].squeeze().cpu().numpy()
                         for i in range(batch_size * max_word_windows)]

        word_inputs = self.feature_extractor(
            word_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        word_input_features = word_inputs.input_features.to(self.device)

        # Whisper encoder - Word
        word_whisper_output = self.whisper_model.encoder(word_input_features).last_hidden_state

        # Task-specific Post-processing - Word
        word_embeddings = self.word_post_processing(word_whisper_output)
        word_embeddings = word_embeddings.reshape(batch_size, max_word_windows, -1)

        # Dual Pooling - Word
        word_pooled, word_attention_weights = self.word_dual_pooling(
            word_embeddings, word_lengths
        )

        # Embedding Projection - Word
        word_emb = self.word_projection(word_pooled)

        # === 3. DDK 처리 ===
        num_ddk_tasks = 4
        ddk_all_tasks = ddk_audios_batch.reshape(batch_size * num_ddk_tasks, -1)

        # Feature extraction - DDK
        ddk_audio_list = [ddk_all_tasks[i].squeeze().cpu().numpy()
                        for i in range(batch_size * num_ddk_tasks)]

        ddk_inputs = self.feature_extractor(
            ddk_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        ddk_input_features = ddk_inputs.input_features.to(self.device)

        # Whisper encoder - DDK
        ddk_whisper_output = self.whisper_model.encoder(ddk_input_features).last_hidden_state

        # Task-specific Post-processing - DDK
        ddk_embeddings = self.ddk_post_processing(ddk_whisper_output)
        ddk_embeddings = ddk_embeddings.reshape(batch_size, num_ddk_tasks, -1)

        # Dual Pooling - DDK
        ddk_lengths = torch.tensor([4] * batch_size, device=self.device)
        ddk_pooled, ddk_attention_weights = self.ddk_dual_pooling(
            ddk_embeddings, ddk_lengths
        )

        # Embedding Projection - DDK
        ddk_emb = self.ddk_projection(ddk_pooled)

        # === 4. MPT 처리 ===
        num_mpt_tasks = 3
        mpt_all_tasks = mpt_audios_batch.reshape(batch_size * num_mpt_tasks, -1)

        # Feature extraction - MPT
        mpt_audio_list = [mpt_all_tasks[i].squeeze().cpu().numpy()
                        for i in range(batch_size * num_mpt_tasks)]

        mpt_inputs = self.feature_extractor(
            mpt_audio_list,
            return_tensors="pt",
            sampling_rate=16000,
            padding="max_length",
            max_length=30 * 16000,
            truncation=True
        )
        mpt_input_features = mpt_inputs.input_features.to(self.device)

        # Whisper encoder - MPT
        mpt_whisper_output = self.whisper_model.encoder(mpt_input_features).last_hidden_state

        # Task-specific Post-processing - MPT
        mpt_embeddings = self.mpt_post_processing(mpt_whisper_output)
        mpt_embeddings = mpt_embeddings.reshape(batch_size, num_mpt_tasks, -1)

        # Dual Pooling - MPT
        mpt_lengths = torch.tensor([3] * batch_size, device=self.device)
        mpt_pooled, mpt_attention_weights = self.mpt_dual_pooling(
            mpt_embeddings, mpt_lengths
        )

        # Embedding Projection - MPT
        mpt_emb = self.mpt_projection(mpt_pooled)

        # === 5. Task Fusion ===
        # 4개 태스크 임베딩 결합: [B, 128] * 4 -> [B, 512]
        fused_embedding = torch.cat([
            paragraph_emb,
            word_emb,
            ddk_emb,
            mpt_emb
        ], dim=1)

        # Fusion layer: [B, 512] -> [B, 256]
        fused_features = self.fusion_layer(fused_embedding)

        # Classification: [B, 256] -> [B, n_classes]
        logits = self.classifier(fused_features)

        # 검색용 임베딩 딕셔너리
        task_embeddings = {
            'paragraph': paragraph_emb,  # (B, 128)
            'word': word_emb,            # (B, 128)
            'ddk': ddk_emb,              # (B, 128)
            'mpt': mpt_emb               # (B, 128)
        }

        # 반환값 구성
        if return_embeddings and return_explanations:
            explanations = {
                'task_embeddings': task_embeddings,
                'attention_weights': {
                    'paragraph': paragraph_attention_weights,
                    'word': word_attention_weights,
                    'ddk': ddk_attention_weights,
                    'mpt': mpt_attention_weights
                },
                'pooled_embeddings': {
                    'paragraph': paragraph_pooled,  # (B, 256)
                    'word': word_pooled,            # (B, 256)
                    'ddk': ddk_pooled,              # (B, 256)
                    'mpt': mpt_pooled               # (B, 256)
                },
                'fused_embedding': fused_embedding,  # (B, 512)
                'fused_features': fused_features     # (B, 256)
            }
            return logits, task_embeddings, explanations
        elif return_embeddings:
            return logits, task_embeddings
        elif return_explanations:
            explanations = {
                'task_embeddings': task_embeddings,
                'attention_weights': {
                    'paragraph': paragraph_attention_weights,
                    'word': word_attention_weights,
                    'ddk': ddk_attention_weights,
                    'mpt': mpt_attention_weights
                },
                'pooled_embeddings': {
                    'paragraph': paragraph_pooled,
                    'word': word_pooled,
                    'ddk': ddk_pooled,
                    'mpt': mpt_pooled
                },
                'fused_embedding': fused_embedding,
                'fused_features': fused_features
            }
            return logits, explanations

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
            padded_segs_list = []
            for seg in segs:
                if seg.size(0) < max_audio_len_paragraph:
                    pad_len = max_audio_len_paragraph - seg.size(0)
                    seg = torch.cat([seg, torch.zeros(pad_len, device=seg.device)])
                padded_segs_list.append(seg)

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

        max_audio_len_word = max(win.size(0) for wins in word_audios_list for win in wins)

        for wins in word_audios_list:
            padded_wins_list = []
            for win in wins:
                if win.size(0) < max_audio_len_word:
                    pad_len = max_audio_len_word - win.size(0)
                    win = torch.cat([win, torch.zeros(pad_len, device=win.device)])
                padded_wins_list.append(win)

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

        # Forward pass with embeddings
        logits, task_embeddings = self(
            padded_paragraph, paragraph_lengths,
            padded_word, word_lengths,
            ddk_audios_batch, mpt_audios_batch,
            return_embeddings=True
        )

        # Hybrid Loss 계산
        total_loss, loss_dict = self.hybrid_loss(task_embeddings, logits, y)

        preds = torch.argmax(logits, dim=-1)

        return total_loss, loss_dict, y, preds

    def training_step(self, batch, batch_idx):
        total_loss, loss_dict, y, preds = self._shared_step(batch)

        # 로깅
        self.log("train_loss", total_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_contrastive_loss", loss_dict['contrastive_loss'], on_step=False, on_epoch=True)
        self.log("train_classification_loss", loss_dict['classification_loss'], on_step=False, on_epoch=True)

        # 태스크별 contrastive loss 로깅
        for task_name, task_loss in loss_dict['task_losses'].items():
            self.log(f"train_{task_name}_contrastive", task_loss, on_step=False, on_epoch=True)

        self.train_metrics.update(preds, y)
        return total_loss

    def on_train_epoch_end(self):
        self.log_dict(self.train_metrics.compute(), on_step=False, on_epoch=True, sync_dist=True)
        self.train_metrics.reset()

    def validation_step(self, batch, batch_idx):
        total_loss, loss_dict, y, preds = self._shared_step(batch)

        self.log("val_loss", total_loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("val_contrastive_loss", loss_dict['contrastive_loss'], on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_classification_loss", loss_dict['classification_loss'], on_step=False, on_epoch=True, sync_dist=True)

        self.val_metrics.update(preds, y)
        self.validation_step_outputs.append({"y": y, "preds": preds})

        return {"val_loss": total_loss, "y": y, "preds": preds}

    def on_validation_epoch_end(self):
        val_metrics_result = self.val_metrics.compute()
        self.log_dict(val_metrics_result, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.validation_step_outputs.clear()
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        total_loss, loss_dict, y, preds = self._shared_step(batch)
        self.test_metrics.update(preds, y)

        # 화자 ID 저장
        _, _, _, _, _, speaker_ids = batch

        batch_size = y.size(0)
        for i in range(batch_size):
            speaker_id = speaker_ids[i] if i < len(speaker_ids) else "unknown"
            self.test_speaker_ids.append(speaker_id)
            self.test_step_outputs.append({
                "y": y[i:i+1],
                "preds": preds[i:i+1],
                "wav_file": speaker_id
            })

        return {"test_loss": total_loss, "y": y, "preds": preds}

    def extract_embeddings(self, batch):
        """
        검색용 임베딩 추출

        Args:
            batch: 데이터 배치

        Returns:
            task_embeddings: 태스크별 L2 정규화된 임베딩 딕셔너리
            speaker_ids: 화자 ID 리스트
        """
        paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

        # 패딩 처리 (기존 _shared_step과 동일)
        paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=self.device)
        word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=self.device)

        # ... (패딩 처리 코드는 _shared_step과 동일)

        # Forward with embeddings
        with torch.no_grad():
            _, task_embeddings = self(
                # padded inputs...
                return_embeddings=True
            )

        return task_embeddings, speaker_ids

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

    # Loss 가중치
    parser.add_argument("--contrastive_weight", type=float, default=0.5)
    parser.add_argument("--classification_weight", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.07)

    # 태스크별 가중치
    parser.add_argument("--paragraph_weight", type=float, default=0.3)
    parser.add_argument("--word_weight", type=float, default=0.2)
    parser.add_argument("--ddk_weight", type=float, default=0.3)
    parser.add_argument("--mpt_weight", type=float, default=0.2)

    # GPU 설정
    parser.add_argument("--n_gpu", type=int, default=1)

    # 학습 모드
    parser.add_argument("--is_train", action="store_true")
    parser.add_argument("--is_multi_task", type=bool, default=True)

    # Pretrained 모델 경로
    parser.add_argument("--pretrained_classifier_ckpt", type=str, default=None,
                       help="사전학습된 분류 모델 체크포인트 경로 (Stage 1 모델)")

    # Freeze encoder
    parser.add_argument("--freeze_encoder", action="store_true", default=True,
                       help="Whisper encoder freeze 여부 (기본값: True)")
    parser.add_argument("--no_freeze_encoder", action="store_false", dest="freeze_encoder",
                       help="Whisper encoder 학습 허용")

    # 모델 아키텍처
    parser.add_argument("--model_architecture", type=str, default="multitask_retrieval")

    # 테스트 관련
    parser.add_argument("--test_all_checkpoints", action="store_true")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--ckpt_path", type=str, default=None)

    args = parser.parse_args()

    # 모델 생성
    model = MultiTaskRetrievalModel(args)

    # DDP 전략 설정
    ddp_strategy = DDPStrategy(
        find_unused_parameters=True,
    )

    if args.is_train:
        # 체크포인트 디렉토리 생성
        checkpoint_dir, experiment_id = create_checkpoint_directory(
            task_code="multitask_retrieval",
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
                "task_code": "multitask_retrieval",
                "is_multi_task": args.is_multi_task,
                "model_architecture": args.model_architecture,
                "experiment_id": experiment_id,
                "checkpoint_directory": checkpoint_dir
            },
            "model_details": {
                "model_type": "Multi-Task Retrieval Model (하이브리드: 검색 + 분류)",
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": not args.freeze_encoder,
                "decoder_trainable": False,
                "fusion_method": "Task-specific Post-Processing + Dual Pooling + Projection",
                "loss_function": "HybridLoss (Ordinal Contrastive + CrossEntropy)",
                "contrastive_weight": args.contrastive_weight,
                "classification_weight": args.classification_weight,
                "temperature": args.temperature,
                "task_weights": {
                    "paragraph": args.paragraph_weight,
                    "word": args.word_weight,
                    "ddk": args.ddk_weight,
                    "mpt": args.mpt_weight
                }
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
                "task_type": "Multi-Task Retrieval (검색 + 분류 하이브리드)"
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

        # Trainer 생성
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
            enable_progress_bar=True
        )

        if args.test_all_checkpoints and args.checkpoint_dir:
            # 모든 체크포인트 테스트
            checkpoints = find_checkpoints_in_directory(args.checkpoint_dir)
            if checkpoints:
                test_all_checkpoints(trainer, model, checkpoints)
            else:
                print("❌ 테스트할 체크포인트가 없습니다.")
                print(f"디렉토리 확인: {args.checkpoint_dir}")
        elif args.ckpt_path:
            # 단일 체크포인트 테스트
            model = MultiTaskRetrievalModel.load_from_checkpoint(
                args.ckpt_path,
                args=args
            )
            trainer.test(model)
        else:
            print("❌ 테스트 모드에서는 --ckpt_path 또는 --test_all_checkpoints --checkpoint_dir가 필요합니다.")


if __name__ == "__main__":
    main()
