import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
import os
import sys

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from argparse import ArgumentParser
from dataset import MultiTaskFusionDataset
from common import AUDIO_DATA_HOME
from training_utils import (
    is_rank_zero, create_checkpoint_directory, find_checkpoints_in_directory,
    test_all_checkpoints, DetailedModelCheckpoint
)
from model_components import BaseWhisperModel, AttentionPooling


class IntraTaskTemporalModule(torch.nn.Module):
    """
    Intra-Task Temporal Modeling Module

    각 태스크 내의 시간적 패턴을 BiLSTM으로 학습:
    - Paragraph: 문단 읽기의 흐름 (시작→중간→끝)
    - DDK: 반복 운동의 순서와 리듬 (/퍼/→/터/→/커/→/퍼터커/)
    - MPT: 연장 발성의 순서와 안정성 (/아/→/이/→/우/)
    """

    def __init__(self, embed_dim=256, hidden_dim=128, num_layers=2):
        super().__init__()

        self.bilstm = torch.nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0
        )
        # BiLSTM output을 원래 차원으로 projection
        self.projection = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim * 2, embed_dim),
            torch.nn.LayerNorm(embed_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )
        # Temporal position encoding
        self.use_positional_encoding = True

    def add_positional_encoding(self, x):
        """
        Sinusoidal positional encoding 추가
        Args:
            x: [B, seq_len, embed_dim]
        """
        batch_size, seq_len, embed_dim = x.size()

        position = torch.arange(seq_len, dtype=torch.float32, device=x.device).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32, device=x.device) *
                            -(torch.log(torch.tensor(10000.0)) / embed_dim))

        pe = torch.zeros(seq_len, embed_dim, device=x.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # [B, seq_len, embed_dim]
        return x + pe.unsqueeze(0)

    def forward(self, embeddings, lengths):
        """
        Args:
            embeddings: [B, seq_len, embed_dim]
            lengths: [B] - 각 샘플의 실제 시퀀스 길이
        Returns:
            temporal_features: [B, seq_len, embed_dim]
            temporal_summary: [B, embed_dim] - 전체 시퀀스 요약
        """
        # Positional encoding 추가
        if self.use_positional_encoding:
            embeddings = self.add_positional_encoding(embeddings)

        # Pack padded sequence for efficiency
        packed_input = torch.nn.utils.rnn.pack_padded_sequence(
            embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        # BiLSTM
        packed_output, (hidden, cell) = self.bilstm(packed_input)

        # Unpack sequence
        lstm_output, _ = torch.nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True
        )  # [B, seq_len, hidden_dim * 2]

        # Projection to original dimension
        temporal_features = self.projection(lstm_output)  # [B, seq_len, embed_dim]

        # Temporal summary: concatenate forward and backward final hidden states
        # hidden: [num_layers * 2, B, hidden_dim]
        forward_hidden = hidden[-2, :, :]  # [B, hidden_dim]
        backward_hidden = hidden[-1, :, :]  # [B, hidden_dim]
        summary = torch.cat([forward_hidden, backward_hidden], dim=-1)  # [B, hidden_dim * 2]
        temporal_summary = self.projection[0](summary)  # [B, embed_dim] - Linear만 적용

        return temporal_features, temporal_summary


class InterTaskTemporalAlignmentModule(torch.nn.Module):
    """
    Inter-Task Temporal Alignment Module

    서로 다른 태스크 간의 시간적 관계를 Cross-Attention으로 학습:
    - Paragraph의 읽기 속도와 DDK의 반복 속도 상관관계
    - MPT의 안정성과 Paragraph의 흐름 일관성 관계
    """

    def __init__(self, embed_dim=256, num_heads=4):
        super().__init__()

        # Multi-head cross-attention
        self.cross_attention = torch.nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )
        # Feed-forward network
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, embed_dim * 4),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(embed_dim * 4, embed_dim),
            torch.nn.Dropout(0.1)
        )
        # Layer normalization
        self.norm1 = torch.nn.LayerNorm(embed_dim)
        self.norm2 = torch.nn.LayerNorm(embed_dim)

    def forward(self, query_features, key_value_features, key_padding_mask=None):
        """
        Args:
            query_features: [B, query_len, embed_dim]
            key_value_features: [B, kv_len, embed_dim]
            key_padding_mask: [B, kv_len] - True for padding positions
        Returns:
            aligned_features: [B, query_len, embed_dim]
        """
        # Cross-attention with residual
        attn_output, attn_weights = self.cross_attention(
            query=query_features,
            key=key_value_features,
            value=key_value_features,
            key_padding_mask=key_padding_mask,
            need_weights=True
        )
        features = self.norm1(query_features + attn_output)

        # Feed-forward with residual
        ffn_output = self.ffn(features)
        aligned_features = self.norm2(features + ffn_output)

        return aligned_features, attn_weights


class TemporalContextPoolingModule(torch.nn.Module):
    """
    Temporal Context Pooling Module

    시간 구간별 중요도를 학습하여 중요한 구간 강조:
    - Early: 시작 부분 (명확성, 안정성)
    - Mid: 중간 부분 (일관성, 리듬)
    - Late: 마무리 부분 (피로도, 변화)
    """

    def __init__(self, embed_dim=256, hidden_dim=128):
        super().__init__()

        # Temporal attention
        self.attention_query = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, hidden_dim),
            torch.nn.Tanh()
        )
        self.attention_key = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, hidden_dim),
            torch.nn.Tanh()
        )
        self.attention_score = torch.nn.Linear(hidden_dim, 1)

        # Segment-wise pooling (Early/Mid/Late)
        self.segment_pooling = torch.nn.Sequential(
            torch.nn.Linear(embed_dim * 3, embed_dim),
            torch.nn.LayerNorm(embed_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )
    def forward(self, temporal_features, lengths):
        """
        Args:
            temporal_features: [B, seq_len, embed_dim]
            lengths: [B] - 각 샘플의 실제 시퀀스 길이
        Returns:
            pooled_features: [B, embed_dim]
            attention_weights: [B, seq_len]
        """
        batch_size, seq_len, embed_dim = temporal_features.size()

        # 1. Attention-based pooling
        # Global context as query
        mean_features = temporal_features.sum(dim=1) / lengths.unsqueeze(1).float()  # [B, embed_dim]
        query = self.attention_query(mean_features).unsqueeze(1)  # [B, 1, hidden_dim]

        # Keys from each time step
        keys = self.attention_key(temporal_features)  # [B, seq_len, hidden_dim]

        # Attention scores
        scores = self.attention_score(query * keys).squeeze(-1)  # [B, seq_len]

        # Mask padding positions
        mask = torch.arange(seq_len, device=temporal_features.device).unsqueeze(0) >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, float('-inf'))

        attention_weights = torch.softmax(scores, dim=-1)  # [B, seq_len]

        # Weighted sum
        attended_features = (temporal_features * attention_weights.unsqueeze(-1)).sum(dim=1)  # [B, embed_dim]

        # 2. Segment-wise pooling (Early/Mid/Late)
        segment_features = []
        for i in range(batch_size):
            length = lengths[i].item()
            features = temporal_features[i, :length, :]  # [length, embed_dim]

            # Divide into 3 segments
            segment_size = max(1, length // 3)
            early = features[:segment_size].mean(dim=0)
            mid = features[segment_size:segment_size*2].mean(dim=0) if length > segment_size else early
            late = features[segment_size*2:].mean(dim=0) if length > segment_size*2 else mid

            segment_features.append(torch.cat([early, mid, late]))

        segment_features = torch.stack(segment_features, dim=0)  # [B, embed_dim * 3]
        segment_pooled = self.segment_pooling(segment_features)  # [B, embed_dim]

        # Combine attention-based and segment-based pooling
        pooled_features = attended_features + segment_pooled  # [B, embed_dim]

        return pooled_features, attention_weights


class TemporalContextAwareFusionModule(torch.nn.Module):
    """
    Temporal Context-Aware Fusion Module

    시간 정보가 풍부한 태스크 representation들을 융합
    """

    def __init__(self, embed_dim=256, num_tasks=3):
        super().__init__()

        self.num_tasks = num_tasks

        # Task fusion network
        self.fusion_net = torch.nn.Sequential(
            torch.nn.Linear(embed_dim * num_tasks, embed_dim * 2),
            torch.nn.LayerNorm(embed_dim * 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(embed_dim * 2, embed_dim),
            torch.nn.LayerNorm(embed_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1)
        )
        # Task importance weights
        self.task_importance_net = torch.nn.Sequential(
            torch.nn.Linear(embed_dim * num_tasks, num_tasks),
            torch.nn.Softmax(dim=-1)
        )
    def forward(self, task_features_list):
        """
        Args:
            task_features_list: List of [B, embed_dim] (length = num_tasks)
        Returns:
            fused_features: [B, embed_dim]
            task_weights: [B, num_tasks]
        """
        # Concatenate all task features
        all_tasks = torch.cat(task_features_list, dim=-1)  # [B, embed_dim * num_tasks]

        # Compute task importance
        task_weights = self.task_importance_net(all_tasks)  # [B, num_tasks]

        # Weighted fusion
        weighted_tasks = []
        for i, task_feat in enumerate(task_features_list):
            weighted_tasks.append(task_weights[:, i:i+1] * task_feat)
        weighted_sum = sum(weighted_tasks)  # [B, embed_dim]

        # Non-linear fusion
        fused_features = self.fusion_net(all_tasks) + weighted_sum  # [B, embed_dim]

        return fused_features, task_weights


class MultiTaskSpeakerFusionTCAFModel(BaseWhisperModel):
    """
    Multi-Task Speaker Fusion 모델 with Temporal Context-Aware Fusion (TCAF)
    (Paragraph + DDK + MPT)

    아키텍처:
    1. Feature Extraction (기존 유지)
       - Paragraph segments -> Whisper Encoder -> [B, N_para, 256]
       - DDK tasks -> Whisper Encoder -> [B, 4, 256]
       - MPT tasks -> Whisper Encoder -> [B, 3, 256]

    2. Intra-Task Temporal Modeling
       - BiLSTM으로 각 태스크 내 시간적 패턴 학습
       - Paragraph: 문단 읽기 흐름 (시작→중간→끝)
       - DDK: 반복 운동 리듬 (/퍼/→/터/→/커/→/퍼터커/)
       - MPT: 연장 발성 안정성 (/아/→/이/→/우/)

    3. Inter-Task Temporal Alignment
       - Cross-attention으로 태스크 간 시간적 관계 학습
       - 서로 다른 시간 스케일 정렬

    4. Temporal Context Pooling
       - Attention-based pooling: 중요한 시간 구간 강조
       - Segment-based pooling: Early/Mid/Late 구간별 처리

    5. Context-Aware Fusion
       - 시간 정보가 풍부한 representation 융합
       - Task importance가 temporal context에 따라 동적 변화

    6. Classification
       - Fused Embedding [256] -> Classifier -> Logits [n_classes]

    개선 사항:
    - 음성의 시간적 흐름과 순서 정보 활용
    - 태스크 내/태스크 간 시간 패턴 모델링
    - 구간별 차별적 가중치 (Early/Mid/Late)
    - 음성 데이터 특성에 특화된 융합
    """

    def __init__(self, args=None):
        super().__init__(args)

        # Paragraph용 Attention Pooling (segment-level)
        self.paragraph_attention_pooling = AttentionPooling(
            input_dim=256,
            hidden_dim=128
        )
        # DDK/MPT는 간단한 mean pooling 사용 (파일 수가 적어서)
        # 대신 Temporal modeling으로 순서 학습

        # Intra-Task Temporal Modules
        self.paragraph_temporal = IntraTaskTemporalModule(
            embed_dim=256, hidden_dim=128, num_layers=2
        )
        self.ddk_temporal = IntraTaskTemporalModule(
            embed_dim=256, hidden_dim=128, num_layers=1
        )
        self.mpt_temporal = IntraTaskTemporalModule(
            embed_dim=256, hidden_dim=128, num_layers=1
        )
        # Inter-Task Temporal Alignment Modules
        self.para_to_ddk_alignment = InterTaskTemporalAlignmentModule(
            embed_dim=256, num_heads=4
        )
        self.para_to_mpt_alignment = InterTaskTemporalAlignmentModule(
            embed_dim=256, num_heads=4
        )
        # Temporal Context Pooling Modules
        self.paragraph_context_pooling = TemporalContextPoolingModule(
            embed_dim=256, hidden_dim=128
        )
        self.ddk_context_pooling = TemporalContextPoolingModule(
            embed_dim=256, hidden_dim=128
        )
        self.mpt_context_pooling = TemporalContextPoolingModule(
            embed_dim=256, hidden_dim=128
        )
        # Temporal Context-Aware Fusion Module
        self.tcaf_module = TemporalContextAwareFusionModule(
            embed_dim=256, num_tasks=3
        )
        # Classifier는 BaseWhisperModel에서 이미 정의됨 (input_dim=256)

        # 테스트용 화자 ID 저장
        self.test_speaker_ids = []

        # 사전학습된 모델 가중치 로드
        if hasattr(args, 'pretrained_paragraph_ckpt') and args.pretrained_paragraph_ckpt:
            self.load_pretrained_paragraph_weights(args.pretrained_paragraph_ckpt)

        if hasattr(args, 'pretrained_ddk_ckpt') and args.pretrained_ddk_ckpt:
            self.load_pretrained_ddk_weights(args.pretrained_ddk_ckpt)

        if hasattr(args, 'pretrained_mpt_ckpt') and args.pretrained_mpt_ckpt:
            self.load_pretrained_mpt_weights(args.pretrained_mpt_ckpt)

        # Encoder freeze 설정
        if hasattr(args, 'freeze_encoder') and args.freeze_encoder:
            self.freeze_whisper_encoder()

    def load_pretrained_paragraph_weights(self, ckpt_path):
        """Paragraph Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained Paragraph weights from: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location='cpu')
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

        # DDK는 attention pooling이 없으므로 로딩할 가중치 없음
        print("  ℹ️  DDK temporal module will be trained from scratch")

    def load_pretrained_mpt_weights(self, ckpt_path):
        """MPT Speaker Fusion 모델의 가중치 로드"""
        if is_rank_zero():
            print(f"\n📦 Loading pretrained MPT weights from: {ckpt_path}")

        # MPT는 attention pooling이 없으므로 로딩할 가중치 없음
        print("  ℹ️  MPT temporal module will be trained from scratch")

    def freeze_whisper_encoder(self):
        """Whisper Encoder와 post-processing layer 동결"""
        if is_rank_zero():
            print("\n❄️  Freezing Whisper Encoder and post-processing layer")

        for param in self.whisper_model.encoder.parameters():
            param.requires_grad = False

        for param in self.post_whisper_layer.parameters():
            param.requires_grad = False

    def setup(self, stage: str):
        # AUDIO_DATA_HOME 기준으로 경로 구성
        split_base = os.path.join(AUDIO_DATA_HOME, "split")
        metadata_path = os.path.join(split_base, "speaker_metadata_v1.9.2.json")

        # Paragraph segments 경로
        paragraph_segments_base = os.path.join(split_base, "006_segments")

        # DDK complete_files 경로
        complete_files_dir = os.path.join(split_base, "complete_files")

        # stage에 따라 필요한 데이터셋만 로드
        if stage == "fit" or stage is None:
            # 훈련 및 검증용 데이터셋
            train_paragraph_json = os.path.join(paragraph_segments_base, "train_006_segments_complete.json")
            train_complete_files_json = os.path.join(complete_files_dir, "train_complete_files_v1.9.2.json")

            valid_paragraph_json = os.path.join(paragraph_segments_base, "valid_006_segments_complete.json")
            valid_complete_files_json = os.path.join(complete_files_dir, "valid_complete_files_v1.9.2.json")

            self.train_dataset = MultiTaskFusionDataset(
                train_paragraph_json, train_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_segments=self.hparams.max_segments
            )
            self.valid_dataset = MultiTaskFusionDataset(
                valid_paragraph_json, valid_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_segments=self.hparams.max_segments
            )
            # Class weight 계산 (훈련시에만 필요)
            train_labels = [sample['severity'] for sample in self.train_dataset.samples]
            self.setup_class_weights(train_labels)

        if stage == "test" or stage is None:
            # 테스트용 데이터셋
            test_paragraph_json = os.path.join(paragraph_segments_base, "test_006_segments_complete.json")
            test_complete_files_json = os.path.join(complete_files_dir, "test_complete_files_v1.9.2.json")

            self.test_dataset = MultiTaskFusionDataset(
                test_paragraph_json, test_complete_files_json, metadata_path, AUDIO_DATA_HOME,
                max_segments=self.hparams.max_segments
            )
            # 테스트 데이터셋 통계 출력
            print(f"[Test Dataset] 로딩된 총 화자 수: {len(self.test_dataset.samples)}")

            # 테스트 전용 실행에서도 class_weights 초기화 (체크포인트 로딩을 위해)
            if not hasattr(self, 'class_weights'):
                # 더미 클래스 가중치 (체크포인트에서 실제 값이 로딩됨)
                self.register_buffer('class_weights', torch.ones(self.n_classes, dtype=torch.float32))
                self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights, reduction='mean')

    def forward(self, paragraph_audios_list, paragraph_lengths, ddk_audios_batch, mpt_audios_batch):
        """
        Args:
            paragraph_audios_list: 패딩된 Paragraph 세그먼트 리스트 (B, N_para, T)
            paragraph_lengths: 각 화자의 실제 Paragraph 세그먼트 수 (B,)
            ddk_audios_batch: DDK 태스크 오디오 배치 (B, 4, T)
            mpt_audios_batch: MPT 태스크 오디오 배치 (B, 3, T)
        Returns:
            logits: 분류 결과 (B, n_classes)
        """
        batch_size = len(paragraph_lengths)

        # === 1. Feature Extraction ===

        # 1-1. Paragraph 처리
        max_paragraph_segments = paragraph_audios_list.size(1)
        paragraph_all_segments = paragraph_audios_list.reshape(
            batch_size * max_paragraph_segments, -1
        )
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

        paragraph_whisper_output = self.whisper_model.encoder(paragraph_input_features).last_hidden_state
        paragraph_embeddings = self.post_whisper_layer(paragraph_whisper_output)
        paragraph_embeddings = paragraph_embeddings.reshape(batch_size, max_paragraph_segments, -1)

        # 1-2. DDK 처리
        num_ddk_tasks = 4
        ddk_all_tasks = ddk_audios_batch.reshape(batch_size * num_ddk_tasks, -1)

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

        ddk_whisper_output = self.whisper_model.encoder(ddk_input_features).last_hidden_state
        ddk_embeddings = self.post_whisper_layer(ddk_whisper_output)
        ddk_embeddings = ddk_embeddings.reshape(batch_size, num_ddk_tasks, -1)

        # 1-3. MPT 처리
        num_mpt_tasks = 3
        mpt_all_tasks = mpt_audios_batch.reshape(batch_size * num_mpt_tasks, -1)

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

        mpt_whisper_output = self.whisper_model.encoder(mpt_input_features).last_hidden_state
        mpt_embeddings = self.post_whisper_layer(mpt_whisper_output)
        mpt_embeddings = mpt_embeddings.reshape(batch_size, num_mpt_tasks, -1)

        # === 2. Intra-Task Temporal Modeling ===

        # Paragraph temporal modeling
        paragraph_temporal_features, _ = self.paragraph_temporal(
            paragraph_embeddings, paragraph_lengths
        )
        # DDK temporal modeling (모든 샘플이 4개씩 가짐)
        ddk_lengths = torch.tensor([4] * batch_size, device=self.device)
        ddk_temporal_features, _ = self.ddk_temporal(
            ddk_embeddings, ddk_lengths
        )
        # MPT temporal modeling (모든 샘플이 3개씩 가짐)
        mpt_lengths = torch.tensor([3] * batch_size, device=self.device)
        mpt_temporal_features, _ = self.mpt_temporal(
            mpt_embeddings, mpt_lengths
        )
        # === 3. Inter-Task Temporal Alignment ===

        # Paragraph와 DDK 정렬
        ddk_aligned, _ = self.para_to_ddk_alignment(
            ddk_temporal_features, paragraph_temporal_features
        )
        # Paragraph와 MPT 정렬
        mpt_aligned, _ = self.para_to_mpt_alignment(
            mpt_temporal_features, paragraph_temporal_features
        )
        # === 4. Temporal Context Pooling ===

        paragraph_pooled, _ = self.paragraph_context_pooling(
            paragraph_temporal_features, paragraph_lengths
        )
        ddk_pooled, _ = self.ddk_context_pooling(
            ddk_aligned, ddk_lengths
        )
        mpt_pooled, _ = self.mpt_context_pooling(
            mpt_aligned, mpt_lengths
        )
        # === 5. Temporal Context-Aware Fusion ===

        task_features = [paragraph_pooled, ddk_pooled, mpt_pooled]
        fused_embedding, task_weights = self.tcaf_module(task_features)

        # Task weights 출력 (디버깅용)
        if self.training and is_rank_zero():
            if not hasattr(self, '_step_counter'):
                self._step_counter = 0
            self._step_counter += 1
            if self._step_counter % 100 == 0:
                print(f"\n📊 Temporal Context-Aware Task Weights:")
                print(f"   Paragraph: {task_weights[0, 0].item():.4f}")
                print(f"   DDK: {task_weights[0, 1].item():.4f}")
                print(f"   MPT: {task_weights[0, 2].item():.4f}")

        # === 6. Classification ===
        logits = self.classifier(fused_embedding)

        return logits

    def _shared_step(self, batch):
        paragraph_audios_list, ddk_audios_batch, mpt_audios_batch, y, speaker_ids = batch

        # 각 화자의 실제 Paragraph 세그먼트 수 계산
        paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=self.device)

        # 패딩 처리: 배치 내 최대 세그먼트 수에 맞춰 패딩
        max_segments = max(paragraph_lengths)
        padded_segments = []

        for segs in paragraph_audios_list:
            if len(segs) < max_segments:
                padding_count = max_segments - len(segs)
                zero_seg = torch.zeros_like(segs[0])
                segs = segs + [zero_seg] * padding_count

            stacked = torch.stack(segs, dim=0)
            padded_segments.append(stacked)

        # 배치 스택: (B, N_para, T)
        paragraph_audios_tensor = torch.stack(padded_segments, dim=0).to(self.device)

        # DDK와 MPT는 이미 텐서 형태
        ddk_audios_batch = ddk_audios_batch.to(self.device)
        mpt_audios_batch = mpt_audios_batch.to(self.device)

        logits = self(paragraph_audios_tensor, paragraph_lengths, ddk_audios_batch, mpt_audios_batch)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=-1)

        return loss, y, preds

    def get_wav_file_from_batch(self, batch_idx):
        """배치 인덱스에서 화자 ID를 가져오는 메서드"""
        sample = self.test_dataset.samples[batch_idx]
        return sample['speaker_id']

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=4,
            shuffle=True,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    def val_dataloader(self):
        return DataLoader(
            self.valid_dataset,
            batch_size=self.batch_size,
            num_workers=4,
            shuffle=False,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=1,
            num_workers=4,
            shuffle=False,
            pin_memory=True,
            collate_fn=self._collate_fn
        )
    def _collate_fn(self, batch):
        """
        배치 내 화자들의 Paragraph 세그먼트, DDK 태스크, MPT 태스크를 처리하는 collate 함수
        """
        paragraph_audios_list = []
        ddk_audios_list = []
        mpt_audios_list = []
        labels = []
        speaker_ids = []

        for paragraph_audios, ddk_audios, mpt_audios, label, speaker_id in batch:
            paragraph_audios_list.append(paragraph_audios)
            ddk_audios_list.append(ddk_audios)
            mpt_audios_list.append(mpt_audios)
            labels.append(label)
            speaker_ids.append(speaker_id)

        # DDK와 MPT는 배치로 스택
        ddk_audios_batch = torch.stack(ddk_audios_list, dim=0)
        mpt_audios_batch = torch.stack(mpt_audios_list, dim=0)
        labels = torch.stack(labels)

        return paragraph_audios_list, ddk_audios_batch, mpt_audios_batch, labels, speaker_ids


if __name__ == "__main__":

    """
    사용 예시:

    # 1. 사전학습 모델 없이 처음부터 학습 (비추천)
    python training/speaker_fusion/whisper_multitask_speaker_fusion_tcaf.py --is_train --model_architecture multitask_tcaf --max_segments 10

    # 2. 사전학습된 Paragraph, DDK, MPT 모델에서 가중치 로딩 + Encoder 동결 (권장)
    CUDA_VISIBLE_DEVICES=3 python training/speaker_fusion/whisper_multitask_speaker_fusion_tcaf.py \
        --is_train \
        --model_architecture multitask_tcaf_freeze \
        --max_segments 10 \
        --pretrained_paragraph_ckpt checkpoints/speaker_fusion/paragraph/speaker_fusion_freeze/exp_20251001_011100/speaker_fusion_freeze-epoch=04-val_macro_acc=0.8064.ckpt \
        --pretrained_ddk_ckpt checkpoints/speaker_fusion/task_ddk/ddk_speaker_fusion_freeze/exp_20251001_012605/ddk_speaker_fusion_freeze-epoch=04-val_macro_acc=0.7830.ckpt \
        --pretrained_mpt_ckpt checkpoints/speaker_fusion/task_mpt/mpt_speaker_fusion_freeze/exp_20251001_022838/mpt_speaker_fusion_freeze-epoch=02-val_macro_acc=0.7688.ckpt \
        --freeze_encoder \
        --lr 1e-4 \
        --batch_size 8 \
        --max_epochs 10 \
        --n_gpu 1

    # 3. 사전학습된 모델 로딩 + Encoder도 함께 Fine-tuning
    python training/speaker_fusion/whisper_multitask_speaker_fusion_tcaf.py \
        --is_train \
        --model_architecture multitask_tcaf_finetune \
        --max_segments 10 \
        --pretrained_paragraph_ckpt checkpoints/speaker_fusion/paragraph/speaker_fusion/exp_xxx/model.ckpt \
        --pretrained_ddk_ckpt checkpoints/speaker_fusion/ddk/ddk_speaker_fusion/exp_xxx/model.ckpt \
        --pretrained_mpt_ckpt checkpoints/speaker_fusion/mpt/mpt_speaker_fusion/exp_xxx/model.ckpt

    # 4. 특정 체크포인트로 테스트
    python training/speaker_fusion/whisper_multitask_speaker_fusion_tcaf.py --ckpt_path checkpoints/speaker_fusion/multitask/multitask_tcaf/exp_xxx/model.ckpt --max_segments 10

    # 5. 모든 체크포인트 성능 비교 테스트
    python training/speaker_fusion/whisper_multitask_speaker_fusion_tcaf.py --test_all_checkpoints --checkpoint_dir checkpoints/speaker_fusion/multitask/multitask_tcaf/exp_xxx/ --max_segments 10

    결과 저장 구조:
    checkpoints/
    └── speaker_fusion/
        └── multitask/
            ├── multitask_fusion/          # 기존 모델
            ├── multitask_adaptive/        # Task-Adaptive Weights 모델
            ├── multitask_residual/        # Residual Fusion 모델
            ├── multitask_hierarchical/    # Hierarchical Fusion 모델
            ├── multitask_dtsa/            # Dynamic Task-Specific Attention 모델
            └── multitask_tcaf/            # Temporal Context-Aware Fusion 모델 (NEW)
                ├── exp_20251001_120000/
                └── exp_20251001_130000/

    test_results/
    └── speaker_fusion/
        └── multitask/
            ├── multitask_fusion/          # 기존 모델 결과
            ├── multitask_adaptive/        # Task-Adaptive Weights 모델 결과
            ├── multitask_residual/        # Residual Fusion 모델 결과
            ├── multitask_hierarchical/    # Hierarchical Fusion 모델 결과
            ├── multitask_dtsa/            # Dynamic Task-Specific Attention 모델 결과
            └── multitask_tcaf/            # Temporal Context-Aware Fusion 모델 결과 (NEW)
                ├── exp_20251001_120000/
                └── exp_20251001_130000/
    """
    parser = ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--n_gpu', type=int, default=1)
    parser.add_argument('--n_classes', type=int, default=3)

    # Multi-Task Fusion 파라미터
    parser.add_argument('--max_segments', type=int, default=None, help='Maximum number of paragraph segments per speaker (None = use all)')
    parser.add_argument('--is_train', action='store_true', default=False)
    parser.add_argument('--ckpt_path', type=str, default=None, help='Path to checkpoint file for testing')

    # 사전학습 모델 로딩 파라미터
    parser.add_argument('--pretrained_paragraph_ckpt', type=str, default=None, help='Path to pretrained paragraph speaker fusion model checkpoint')
    parser.add_argument('--pretrained_ddk_ckpt', type=str, default=None, help='Path to pretrained DDK speaker fusion model checkpoint')
    parser.add_argument('--pretrained_mpt_ckpt', type=str, default=None, help='Path to pretrained MPT speaker fusion model checkpoint')
    parser.add_argument('--freeze_encoder', action='store_true', help='Freeze Whisper Encoder and post-processing layer (only train fusion layers)')

    # 실험 조직화를 위한 파라미터들
    parser.add_argument('--is_multi_task', action='store_true', default=True, help='Whether this is a multi-task experiment')
    parser.add_argument('--model_architecture', type=str, default='multitask_tcaf', help='Model architecture name for folder organization')
    parser.add_argument('--experiment_id', type=str, default=None, help='Unique experiment ID. If not provided, timestamp-based ID will be generated')
    parser.add_argument('--test_all_checkpoints', action='store_true', default=False, help='Test all checkpoints in the checkpoint directory for performance comparison')
    parser.add_argument('--checkpoint_dir', type=str, default=None, help='Directory containing checkpoints to test (required when using --test_all_checkpoints)')

    args = parser.parse_args()

    model = MultiTaskSpeakerFusionTCAFModel(args=args)

    # PyTorch 성능 최적화 설정
    torch.set_float32_matmul_precision('medium')

    # DDP 전략 설정
    if args.n_gpu > 1:
        ddp_strategy = DDPStrategy(
            find_unused_parameters=False,
            static_graph=True
        )
        sync_batchnorm = True
    else:
        ddp_strategy = "auto"
        sync_batchnorm = False

    # 학습 모드일 때만 체크포인트 디렉토리 생성


    if args.is_train:
        # 계층적 체크포인트 디렉토리 생성
        checkpoint_dir, experiment_id = create_checkpoint_directory(
            task_code="multitask",
            is_multi_task=args.is_multi_task,
            model_architecture=args.model_architecture,
            experiment_id=args.experiment_id,
            script_path=__file__
        )
        # 추가 메타데이터 정보
        training_metadata = {
            "script_name": __file__,
            "command_line_args": vars(args),
            "experiment_organization": {
                "task_code": "multitask",
                "is_multi_task": args.is_multi_task,
                "model_architecture": args.model_architecture,
                "experiment_id": experiment_id,
                "checkpoint_directory": checkpoint_dir
            },
            "model_details": {
                "model_type": "Multi-Task Speaker Fusion with Temporal Context-Aware Fusion (TCAF) (Paragraph + DDK + MPT)",
                "pretrained_model": "openai/whisper-small",
                "encoder_trainable": not args.freeze_encoder,
                "decoder_trainable": False,
                "fusion_method": "Temporal Context-Aware Fusion (TCAF)",
                "max_paragraph_segments": args.max_segments,
                "num_ddk_tasks": 4,
                "num_mpt_tasks": 3,
                "improvement": "시간적 흐름과 순서 정보 활용, Intra/Inter-task temporal modeling, 구간별 차별적 가중치 (Early/Mid/Late), 음성 데이터 특성 특화"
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
                "ddk_tasks": ['002', '003', '004', '005'],
                "mpt_tasks": ['001', '007', '008'],
                "task_type": "Multi-Task (Paragraph + DDK + MPT)"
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
        # 실제 trainer 생성
        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            accelerator="gpu",
            devices=args.n_gpu,
            callbacks=[checkpoint_callback],
            precision="16-mixed",
            enable_progress_bar=True,
            enable_model_summary=True,
            strategy=ddp_strategy,
            sync_batchnorm=sync_batchnorm,
            gradient_clip_val=1.0,
            accumulate_grad_batches=1,
            log_every_n_steps=10,
            enable_checkpointing=True
        )

    else:
        # 테스트 모드: checkpoint 저장 비활성화


        trainer = pl.Trainer(
            max_epochs=args.max_epochs,
            accelerator="gpu",
            devices=args.n_gpu,
            callbacks=[],
            precision="16-mixed",
            enable_progress_bar=True,
            enable_model_summary=True,
            strategy=ddp_strategy,
            sync_batchnorm=sync_batchnorm,
            gradient_clip_val=1.0,
            accumulate_grad_batches=1,
            log_every_n_steps=10,
            enable_checkpointing=False
        )
    try:
        if args.is_train:
            # 학습 실행
            trainer.fit(model)
        else:
            # 테스트 모드
            if args.test_all_checkpoints:
                # 모든 체크포인트 성능 비교 테스트
                if is_rank_zero():
                    print("🔍 모든 체크포인트 성능 비교 테스트 모드")

                # 체크포인트 디렉토리 결정 (테스트 모드에서는 반드시 지정 필요)
                if args.checkpoint_dir:
                    test_checkpoint_dir = args.checkpoint_dir
                    if is_rank_zero():
                        print(f"사용자 지정 체크포인트 디렉토리: {test_checkpoint_dir}")
                else:
                    if is_rank_zero():
                        print("❌ 테스트 모드에서는 --checkpoint_dir 옵션이 필수입니다.")
                        exit(1)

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
    finally:
        pass
