"""
Attention-based XAI

모델 내부의 Attention Weights를 활용한 설명 가능성 분석
각 태스크 내 세그먼트/윈도우의 중요도를 파악
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


class AttentionBasedXAI:
    """
    Attention weights를 활용한 XAI 분석 클래스
    """

    def __init__(self, model):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
        """
        self.model = model
        self.model.eval()

    @torch.no_grad()
    def analyze_single_sample(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor
    ) -> Dict:
        """
        단일 샘플에 대한 Attention 기반 분석

        Args:
            paragraph_audios: Paragraph 세그먼트 (N_para, T)
            paragraph_length: 실제 Paragraph 세그먼트 수
            word_audios: Word 윈도우 (N_word, T)
            word_length: 실제 Word 윈도우 수
            ddk_audios: DDK 태스크 오디오 (4, T)
            mpt_audios: MPT 태스크 오디오 (3, T)

        Returns:
            분석 결과 딕셔너리
        """
        # 배치 차원 추가 (모델은 배치 입력을 기대)
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(self.model.device)  # (1, N_para, T)
        word_audios_batch = word_audios.unsqueeze(0).to(self.model.device)  # (1, N_word, T)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(self.model.device)  # (1, 4, T)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(self.model.device)  # (1, 3, T)
        paragraph_lengths = torch.tensor([paragraph_length], device=self.model.device)
        word_lengths = torch.tensor([word_length], device=self.model.device)

        # Forward pass with explanations
        logits, explanations = self.model(
            paragraph_audios_batch, paragraph_lengths,
            word_audios_batch, word_lengths,
            ddk_audios_batch, mpt_audios_batch,
            return_explanations=True
        )

        # 예측 결과
        probs = torch.softmax(logits, dim=-1).squeeze(0)  # (n_classes,)
        pred_class = torch.argmax(probs).item()

        # Attention weights 추출 (배치 차원 제거)
        attention_weights = {
            task: weights.squeeze(0).cpu().numpy()
            for task, weights in explanations['attention_weights'].items()
        }

        # 결과 정리
        result = {
            'prediction': {
                'class': pred_class,
                'probabilities': probs.cpu().numpy(),
                'confidence': probs[pred_class].item()
            },
            'attention_weights': attention_weights,
            'attention_analysis': self._analyze_attention_weights(
                attention_weights,
                paragraph_length,
                word_length
            )
        }

        return result

    def _analyze_attention_weights(
        self,
        attention_weights: Dict[str, np.ndarray],
        paragraph_length: int,
        word_length: int
    ) -> Dict:
        """
        Attention weights 통계 분석

        Args:
            attention_weights: 태스크별 attention weights
            paragraph_length: 실제 paragraph 세그먼트 수
            word_length: 실제 word 윈도우 수

        Returns:
            분석 결과
        """
        analysis = {}

        # Paragraph 분석
        para_weights = attention_weights['paragraph'][:paragraph_length]
        analysis['paragraph'] = {
            'mean': float(np.mean(para_weights)),
            'std': float(np.std(para_weights)),
            'max': float(np.max(para_weights)),
            'min': float(np.min(para_weights)),
            'top3_indices': np.argsort(para_weights)[-3:][::-1].tolist(),
            'top3_weights': np.sort(para_weights)[-3:][::-1].tolist()
        }

        # Word 분석
        word_weights = attention_weights['word'][:word_length]
        analysis['word'] = {
            'mean': float(np.mean(word_weights)),
            'std': float(np.std(word_weights)),
            'max': float(np.max(word_weights)),
            'min': float(np.min(word_weights)),
            'top3_indices': np.argsort(word_weights)[-3:][::-1].tolist(),
            'top3_weights': np.sort(word_weights)[-3:][::-1].tolist()
        }

        # DDK 분석 (4개 태스크)
        ddk_weights = attention_weights['ddk']
        ddk_task_names = ['퍼', '터', '커', '퍼터커']
        analysis['ddk'] = {
            'mean': float(np.mean(ddk_weights)),
            'std': float(np.std(ddk_weights)),
            'task_weights': {
                name: float(weight)
                for name, weight in zip(ddk_task_names, ddk_weights)
            },
            'most_important_task': ddk_task_names[np.argmax(ddk_weights)]
        }

        # MPT 분석 (3개 태스크)
        mpt_weights = attention_weights['mpt']
        mpt_task_names = ['아', '이', '우']
        analysis['mpt'] = {
            'mean': float(np.mean(mpt_weights)),
            'std': float(np.std(mpt_weights)),
            'task_weights': {
                name: float(weight)
                for name, weight in zip(mpt_task_names, mpt_weights)
            },
            'most_important_task': mpt_task_names[np.argmax(mpt_weights)]
        }

        return analysis

    @torch.no_grad()
    def analyze_batch(
        self,
        dataloader,
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        """
        배치 데이터에 대한 Attention 분석

        Args:
            dataloader: 데이터로더
            max_samples: 분석할 최대 샘플 수 (None이면 전체)

        Returns:
            샘플별 분석 결과 리스트
        """
        results = []
        sample_count = 0

        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch
            batch_size = len(y)

            for i in range(batch_size):
                if max_samples is not None and sample_count >= max_samples:
                    return results

                # 개별 샘플 추출
                paragraph_audio = paragraph_audios_list[i]
                word_audio = word_audios_list[i]
                paragraph_length = len(paragraph_audio)
                word_length = len(word_audio)

                # 리스트를 텐서로 변환 (패딩 적용)
                if isinstance(paragraph_audio, list):
                    # 각 세그먼트의 최대 길이 찾기
                    max_len = max(seg.size(0) for seg in paragraph_audio)
                    # 패딩 적용
                    padded_segs = []
                    for seg in paragraph_audio:
                        if seg.size(0) < max_len:
                            pad_len = max_len - seg.size(0)
                            seg = torch.cat([seg, torch.zeros(pad_len, device=seg.device)])
                        padded_segs.append(seg)
                    paragraph_audio = torch.stack(padded_segs)

                if isinstance(word_audio, list):
                    # 각 윈도우의 최대 길이 찾기
                    max_len = max(win.size(0) for win in word_audio)
                    # 패딩 적용
                    padded_wins = []
                    for win in word_audio:
                        if win.size(0) < max_len:
                            pad_len = max_len - win.size(0)
                            win = torch.cat([win, torch.zeros(pad_len, device=win.device)])
                        padded_wins.append(win)
                    word_audio = torch.stack(padded_wins)

                # DDK, MPT 오디오 처리
                ddk_audio = ddk_audios[i]
                mpt_audio = mpt_audios[i]

                # DDK 텐서 변환 (리스트인 경우)
                if isinstance(ddk_audio, list):
                    max_len = max(audio.size(0) for audio in ddk_audio)
                    padded_ddk = []
                    for audio in ddk_audio:
                        if audio.size(0) < max_len:
                            pad_len = max_len - audio.size(0)
                            audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                        padded_ddk.append(audio)
                    ddk_audio = torch.stack(padded_ddk)

                # MPT 텐서 변환 (리스트인 경우)
                if isinstance(mpt_audio, list):
                    max_len = max(audio.size(0) for audio in mpt_audio)
                    padded_mpt = []
                    for audio in mpt_audio:
                        if audio.size(0) < max_len:
                            pad_len = max_len - audio.size(0)
                            audio = torch.cat([audio, torch.zeros(pad_len, device=audio.device)])
                        padded_mpt.append(audio)
                    mpt_audio = torch.stack(padded_mpt)

                # 분석 수행
                result = self.analyze_single_sample(
                    paragraph_audio,
                    paragraph_length,
                    word_audio,
                    word_length,
                    ddk_audio,
                    mpt_audio
                )

                # 메타 정보 추가
                result['speaker_id'] = speaker_ids[i]
                result['true_label'] = y[i].item()

                results.append(result)
                sample_count += 1

        return results

    def compute_global_statistics(self, analysis_results: List[Dict]) -> Dict:
        """
        전체 샘플에 대한 글로벌 통계 계산

        Args:
            analysis_results: analyze_batch()의 결과

        Returns:
            글로벌 통계
        """
        # 클래스별로 그룹화
        class_results = {0: [], 1: [], 2: []}
        for result in analysis_results:
            class_label = result['true_label']
            class_results[class_label].append(result)

        # 클래스별 통계
        global_stats = {}
        severity_names = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

        for class_id, class_name in severity_names.items():
            samples = class_results[class_id]
            if len(samples) == 0:
                continue

            # 각 태스크별 평균 attention weight
            para_means = [s['attention_analysis']['paragraph']['mean'] for s in samples]
            word_means = [s['attention_analysis']['word']['mean'] for s in samples]
            ddk_means = [s['attention_analysis']['ddk']['mean'] for s in samples]
            mpt_means = [s['attention_analysis']['mpt']['mean'] for s in samples]

            global_stats[class_name] = {
                'num_samples': len(samples),
                'task_attention_means': {
                    'paragraph': float(np.mean(para_means)),
                    'word': float(np.mean(word_means)),
                    'ddk': float(np.mean(ddk_means)),
                    'mpt': float(np.mean(mpt_means))
                },
                'task_attention_stds': {
                    'paragraph': float(np.std(para_means)),
                    'word': float(np.std(word_means)),
                    'ddk': float(np.std(ddk_means)),
                    'mpt': float(np.std(mpt_means))
                }
            }

        return global_stats
