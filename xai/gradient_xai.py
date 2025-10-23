"""
Gradient-based XAI

Integrated Gradients를 활용하여 태스크별 기여도를 gradient 기반으로 측정
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


class GradientBasedXAI:
    """
    Gradient 기반 XAI 분석 클래스
    Integrated Gradients를 사용하여 태스크 임베딩의 중요도 측정
    """

    def __init__(self, model):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
        """
        self.model = model
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']

    def integrated_gradients(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        target_class: Optional[int] = None,
        n_steps: int = 50,
        device: str = 'cuda'
    ) -> Dict:
        """
        Integrated Gradients를 사용한 태스크 임베딩 중요도 계산

        Args:
            샘플 데이터
            target_class: 목표 클래스 (None이면 예측된 클래스 사용)
            n_steps: Integrated Gradients 스텝 수
            device: 디바이스

        Returns:
            태스크별 attribution
        """
        self.model.to(device)
        self.model.eval()

        # 배치 차원 추가
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        # Forward pass로 태스크 임베딩 추출
        with torch.no_grad():
            _, explanations = self.model(
                paragraph_audios_batch, paragraph_lengths,
                word_audios_batch, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                return_explanations=True
            )

        # 태스크 임베딩들
        task_embeddings = explanations['task_embeddings']

        # 예측 클래스 결정
        if target_class is None:
            with torch.no_grad():
                logits = self.model(
                    paragraph_audios_batch, paragraph_lengths,
                    word_audios_batch, word_lengths,
                    ddk_audios_batch, mpt_audios_batch
                )
                target_class = torch.argmax(logits, dim=-1).item()

        # 각 태스크 임베딩에 대한 Integrated Gradients 계산
        attributions = {}

        for task_name in self.task_names:
            task_embedding = task_embeddings[task_name]  # (1, 256)

            # Baseline: 0 벡터
            baseline = torch.zeros_like(task_embedding)

            # Integrated Gradients 계산
            attribution = self._compute_integrated_gradients(
                task_embedding,
                baseline,
                paragraph_audios_batch,
                paragraph_lengths,
                word_audios_batch,
                word_lengths,
                ddk_audios_batch,
                mpt_audios_batch,
                task_name,
                target_class,
                n_steps
            )

            attributions[task_name] = {
                'attribution_vector': attribution.cpu().numpy(),  # (256,)
                'attribution_magnitude': float(torch.norm(attribution).item()),
                'attribution_mean': float(torch.mean(torch.abs(attribution)).item())
            }

        # 태스크별 상대적 중요도 계산
        total_magnitude = sum(attr['attribution_magnitude'] for attr in attributions.values())
        for task_name in self.task_names:
            attributions[task_name]['relative_importance'] = (
                attributions[task_name]['attribution_magnitude'] / total_magnitude
                if total_magnitude > 0 else 0.0
            )

        result = {
            'target_class': target_class,
            'task_attributions': attributions,
            'importance_ranking': self._rank_by_importance(attributions)
        }

        return result

    def _compute_integrated_gradients(
        self,
        embedding: torch.Tensor,
        baseline: torch.Tensor,
        paragraph_audios_batch: torch.Tensor,
        paragraph_lengths: torch.Tensor,
        word_audios_batch: torch.Tensor,
        word_lengths: torch.Tensor,
        ddk_audios_batch: torch.Tensor,
        mpt_audios_batch: torch.Tensor,
        task_name: str,
        target_class: int,
        n_steps: int
    ) -> torch.Tensor:
        """
        단일 태스크 임베딩에 대한 Integrated Gradients 계산

        Args:
            embedding: 태스크 임베딩 (1, 256)
            baseline: baseline 임베딩 (1, 256)
            기타: 모델 입력
            task_name: 태스크 이름
            target_class: 목표 클래스
            n_steps: 스텝 수

        Returns:
            attribution: (256,)
        """
        # Path from baseline to embedding
        alphas = torch.linspace(0, 1, n_steps + 1, device=embedding.device)

        # Gradient 누적
        gradients = []

        for alpha in alphas:
            # Interpolated embedding
            interpolated_embedding = baseline + alpha * (embedding - baseline)
            interpolated_embedding.requires_grad_(True)

            # Modified forward pass: 특정 태스크의 임베딩을 interpolated로 교체
            logits = self._forward_with_modified_embedding(
                paragraph_audios_batch,
                paragraph_lengths,
                word_audios_batch,
                word_lengths,
                ddk_audios_batch,
                mpt_audios_batch,
                task_name,
                interpolated_embedding
            )

            # Target class에 대한 gradient
            target_output = logits[0, target_class]
            target_output.backward()

            # Gradient 저장
            gradients.append(interpolated_embedding.grad.clone())

            # Gradient 초기화
            interpolated_embedding.grad.zero_()

        # Average gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)  # (1, 256)

        # Integrated Gradients: (embedding - baseline) * avg_gradients
        attribution = (embedding - baseline) * avg_gradients  # (1, 256)

        return attribution.squeeze(0)  # (256,)

    def _forward_with_modified_embedding(
        self,
        paragraph_audios_batch: torch.Tensor,
        paragraph_lengths: torch.Tensor,
        word_audios_batch: torch.Tensor,
        word_lengths: torch.Tensor,
        ddk_audios_batch: torch.Tensor,
        mpt_audios_batch: torch.Tensor,
        task_name: str,
        modified_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        특정 태스크의 임베딩을 수정한 상태로 forward pass

        Args:
            모델 입력
            task_name: 수정할 태스크 이름
            modified_embedding: 수정된 임베딩 (1, 256)

        Returns:
            logits: (1, n_classes)
        """
        # 전체 forward로 모든 태스크 임베딩 추출
        _, explanations = self.model(
            paragraph_audios_batch,
            paragraph_lengths,
            word_audios_batch,
            word_lengths,
            ddk_audios_batch,
            mpt_audios_batch,
            return_explanations=True
        )

        # 태스크 임베딩들
        task_embeddings = explanations['task_embeddings']

        # 특정 태스크의 임베딩을 수정된 값으로 교체
        task_embeddings[task_name] = modified_embedding

        # Fusion layer로 전달
        fused_embedding = torch.cat([
            task_embeddings['paragraph'],
            task_embeddings['word'],
            task_embeddings['ddk'],
            task_embeddings['mpt']
        ], dim=1)

        fused_features = self.model.fusion_layer(fused_embedding)
        logits = self.model.classifier(fused_features)

        return logits

    def _rank_by_importance(self, attributions: Dict) -> List[Tuple[str, float]]:
        """
        태스크를 중요도 순으로 정렬

        Args:
            attributions: 태스크별 attribution

        Returns:
            (task_name, relative_importance) 리스트 (중요도 내림차순)
        """
        ranking = [
            (task_name, attr['relative_importance'])
            for task_name, attr in attributions.items()
        ]
        ranking.sort(key=lambda x: x[1], reverse=True)

        return ranking

    def analyze_batch(
        self,
        dataloader,
        max_samples: Optional[int] = None,
        device: str = 'cuda'
    ) -> List[Dict]:
        """
        배치 데이터에 대한 Integrated Gradients 분석

        Args:
            dataloader: 데이터로더
            max_samples: 분석할 최대 샘플 수
            device: 디바이스

        Returns:
            샘플별 분석 결과
        """
        results = []
        sample_count = 0

        import time
        start_time = time.time()

        # 예상 시간 출력
        if max_samples:
            estimated_time = max_samples * 2.5  # 샘플당 약 2.5초
            print(f"\n📊 Integrated Gradients 분석 시작")
            print(f"   - 분석 샘플 수: {max_samples}개")
            print(f"   - ⏱️  예상 시간: ~{estimated_time / 60:.1f}분 (샘플당 ~2.5초)")
            print(f"   - 진행 상황은 아래에서 확인하세요...\n")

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

                # Integrated Gradients 계산
                result = self.integrated_gradients(
                    paragraph_audio,
                    paragraph_length,
                    word_audio,
                    word_length,
                    ddk_audio,
                    mpt_audio,
                    target_class=None,  # 예측 클래스 사용
                    device=device
                )

                # 메타 정보 추가
                result['speaker_id'] = speaker_ids[i]
                result['true_label'] = y[i].item()

                results.append(result)
                sample_count += 1

                # 1개마다 진행 상황 출력
                if max_samples:
                    elapsed_time = time.time() - start_time
                    avg_time_per_sample = elapsed_time / sample_count
                    remaining_samples = max_samples - sample_count
                    remaining_time = remaining_samples * avg_time_per_sample

                    print(f"   [{sample_count}/{max_samples}] "
                          f"{sample_count/max_samples*100:>5.1f}% | "
                          f"평균 {avg_time_per_sample:>4.1f}초/샘플 | "
                          f"남은 시간 ~{remaining_time / 60:>4.1f}분 | "
                          f"Speaker: {speaker_ids[i]}")

        # 최종 시간 출력
        total_time = time.time() - start_time
        print(f"\n✅ Integrated Gradients 분석 완료")
        print(f"   - 총 샘플: {sample_count}개")
        print(f"   - 총 소요 시간: {total_time / 60:.1f}분")
        if sample_count > 0:
            print(f"   - 평균 속도: {total_time / sample_count:.1f}초/샘플\n")

        return results

    def compute_global_importance(self, analysis_results: List[Dict]) -> Dict:
        """
        전체 샘플에 대한 태스크별 평균 중요도 계산

        Args:
            analysis_results: analyze_batch()의 결과

        Returns:
            글로벌 태스크 중요도
        """
        # 클래스별로 그룹화
        class_results = {0: [], 1: [], 2: []}
        for result in analysis_results:
            class_label = result['true_label']
            class_results[class_label].append(result)

        # 클래스별 평균 중요도
        global_importance = {}
        severity_names = {0: 'NORMAL', 1: 'MILD-MODERATE', 2: 'SEVERE'}

        for class_id, class_name in severity_names.items():
            samples = class_results[class_id]
            if len(samples) == 0:
                continue

            # 각 태스크별 평균 relative importance
            task_importances = {task: [] for task in self.task_names}

            for sample in samples:
                for task in self.task_names:
                    importance = sample['task_attributions'][task]['relative_importance']
                    task_importances[task].append(importance)

            # 평균 및 표준편차 계산
            global_importance[class_name] = {
                task: {
                    'mean': float(np.mean(task_importances[task])),
                    'std': float(np.std(task_importances[task]))
                }
                for task in self.task_names
            }

        return global_importance
