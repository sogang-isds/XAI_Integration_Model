"""
SHAP-based XAI

SHapley Additive exPlanations (SHAP)를 활용하여 태스크별 기여도를
게임 이론 기반으로 측정
"""

import torch
import numpy as np
import shap
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm


class SHAPBasedXAI:
    """
    SHAP 기반 XAI 분석 클래스
    Shapley values를 사용하여 태스크 임베딩의 공정한 중요도 측정

    지원하는 SHAP 방법:
    - KernelSHAP: 모델 독립적, 느리지만 정확
    - DeepSHAP: 신경망 특화, 10~100배 빠름
    """

    def __init__(self, model, method='kernel', random_seed=42):
        """
        Args:
            model: MultiTaskAllTasksSpeakerFusionModel 인스턴스
            method: SHAP 방법 선택 ('kernel' 또는 'deep')
                   - 'kernel': KernelSHAP (모델 독립적, 안정적, 기본값)
                   - 'deep': DeepSHAP (딥러닝 특화, 실험적)
            random_seed: 재현성을 위한 random seed (None이면 random)
        """
        self.model = model
        self.task_names = ['paragraph', 'word', 'ddk', 'mpt']
        self.explainer = None
        self.background_data = None
        self.method = method
        self.random_seed = random_seed

        # Random seed 설정 (재현성)
        if random_seed is not None:
            np.random.seed(random_seed)
            torch.manual_seed(random_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(random_seed)
                torch.cuda.manual_seed_all(random_seed)
            print(f"🎲 Random Seed 고정: {random_seed} (재현 가능)")

        print(f"🎯 SHAP 방법: {method.upper()}")
        if method == 'deep':
            print(f"   ⚠️  DeepSHAP는 실험적 기능입니다. 문제 발생 시 --shap_method kernel 사용")
        else:
            print(f"   ✅ KernelSHAP (안정적, 검증됨)")

    def _prepare_background_data(
        self,
        dataloader,
        n_background: int = 50,
        device: str = 'cuda'
    ):
        """
        SHAP Explainer를 위한 배경 데이터 준비

        Args:
            dataloader: 데이터로더
            n_background: 배경 샘플 수
            device: 디바이스
        """
        self.model.to(device)
        self.model.eval()

        background_embeddings = []

        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= n_background:
                    break

                paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

                # 길이 계산
                paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=device)
                word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=device)

                # 패딩 처리
                padded_paragraph, padded_word, ddk_batch, mpt_batch = self._prepare_batch(
                    paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, device
                )

                # Forward pass로 태스크 임베딩 추출
                _, explanations = self.model(
                    padded_paragraph, paragraph_lengths,
                    padded_word, word_lengths,
                    ddk_batch, mpt_batch,
                    return_explanations=True
                )

                # 태스크 임베딩을 concatenate하여 하나의 벡터로 만듦
                task_embeddings = explanations['task_embeddings']
                combined_embedding = torch.cat([
                    task_embeddings['paragraph'],
                    task_embeddings['word'],
                    task_embeddings['ddk'],
                    task_embeddings['mpt']
                ], dim=1)  # (batch_size, 1024)

                background_embeddings.append(combined_embedding.cpu().numpy())

        # 모든 배경 샘플을 하나의 배열로 결합
        self.background_data = np.vstack(background_embeddings)
        print(f"✅ 배경 데이터 준비 완료: {self.background_data.shape}")
        print(f"   - 배경 데이터 통계: mean={np.mean(self.background_data):.4f}, std={np.std(self.background_data):.4f}")
        print(f"   - 배경 데이터 범위: min={np.min(self.background_data):.4f}, max={np.max(self.background_data):.4f}")

    def _prepare_batch(self, paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, device):
        """
        배치 데이터를 패딩 처리
        (perturbation_xai.py의 _prepare_batch 로직 참고)
        """
        # Paragraph 패딩
        paragraph_lengths = [len(segs) for segs in paragraph_audios_list]
        max_paragraph_segments = max(paragraph_lengths)
        padded_paragraph = []

        # 모든 세그먼트 중 최대 길이 찾기
        max_audio_len_paragraph = max(seg.size(0) for segs in paragraph_audios_list for seg in segs if len(segs) > 0)

        for segs in paragraph_audios_list:
            padded_segs_list = []
            for seg in segs:
                # 세그먼트가 1차원 텐서 (seq_len,)
                if seg.size(0) < max_audio_len_paragraph:
                    pad_len = max_audio_len_paragraph - seg.size(0)
                    seg = torch.cat([seg, torch.zeros(pad_len, device=seg.device)])
                padded_segs_list.append(seg)

            # 세그먼트 개수가 부족하면 zero 패딩 추가
            if len(segs) < max_paragraph_segments:
                padding_count = max_paragraph_segments - len(segs)
                device_seg = segs[0].device if len(segs) > 0 else 'cpu'
                zero_seg = torch.zeros(max_audio_len_paragraph, device=device_seg)
                padded_segs_list.extend([zero_seg] * padding_count)

            padded_paragraph.append(torch.stack(padded_segs_list))

        padded_paragraph = torch.stack(padded_paragraph).to(device)

        # Word 패딩
        word_lengths = [len(wins) for wins in word_audios_list]
        max_word_windows = max(word_lengths)
        padded_word = []

        max_audio_len_word = max(win.size(0) for wins in word_audios_list for win in wins if len(wins) > 0)

        for wins in word_audios_list:
            padded_wins_list = []
            for win in wins:
                if win.size(0) < max_audio_len_word:
                    pad_len = max_audio_len_word - win.size(0)
                    win = torch.cat([win, torch.zeros(pad_len, device=win.device)])
                padded_wins_list.append(win)

            if len(wins) < max_word_windows:
                padding_count = max_word_windows - len(wins)
                device_win = wins[0].device if len(wins) > 0 else 'cpu'
                zero_win = torch.zeros(max_audio_len_word, device=device_win)
                padded_wins_list.extend([zero_win] * padding_count)

            padded_word.append(torch.stack(padded_wins_list))

        padded_word = torch.stack(padded_word).to(device)

        # DDK 패딩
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

        ddk_audios_batch = torch.stack(ddk_audios_batch).to(device)

        # MPT 패딩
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

        mpt_audios_batch = torch.stack(mpt_audios_batch).to(device)

        return padded_paragraph, padded_word, ddk_audios_batch, mpt_audios_batch

    def _create_pytorch_model_wrapper(self, device: str = 'cuda'):
        """
        DeepSHAP을 위한 PyTorch 모델 래퍼 생성

        Args:
            device: 디바이스

        Returns:
            PyTorch nn.Module
        """
        class TaskEmbeddingClassifier(torch.nn.Module):
            """
            태스크 임베딩을 입력으로 받아 예측하는 래퍼 모델
            """
            def __init__(self, fusion_layer, classifier):
                super().__init__()
                self.fusion_layer = fusion_layer
                self.classifier = classifier

            def forward(self, task_embeddings_concat):
                """
                Args:
                    task_embeddings_concat: (batch_size, 1024)

                Returns:
                    probs: (batch_size, n_classes)
                """
                # Fusion layer 통과
                fused = self.fusion_layer(task_embeddings_concat)
                # Classifier 통과
                logits = self.classifier(fused)
                # Softmax
                probs = torch.softmax(logits, dim=-1)
                return probs

        wrapper = TaskEmbeddingClassifier(
            self.model.fusion_layer,
            self.model.classifier
        ).to(device)

        wrapper.eval()
        return wrapper

    def _create_model_wrapper(self, device: str = 'cuda'):
        """
        SHAP용 모델 래퍼 함수 생성

        태스크 임베딩을 입력으로 받아 예측 수행

        Args:
            device: 디바이스

        Returns:
            예측 함수
        """
        def predict_fn(task_embeddings_concat):
            """
            Args:
                task_embeddings_concat: (batch_size, 1024)
                    [paragraph(256), word(256), ddk(256), mpt(256)]

            Returns:
                probs: (batch_size, n_classes)
            """
            # Concatenated embedding을 각 태스크로 분리
            task_embeddings_concat = torch.tensor(
                task_embeddings_concat, dtype=torch.float32, device=device
            )

            # 각 태스크 임베딩 추출
            paragraph_emb = task_embeddings_concat[:, :256]
            word_emb = task_embeddings_concat[:, 256:512]
            ddk_emb = task_embeddings_concat[:, 512:768]
            mpt_emb = task_embeddings_concat[:, 768:]

            # Fusion layer 통과
            fused = torch.cat([paragraph_emb, word_emb, ddk_emb, mpt_emb], dim=1)

            # 모델을 eval 모드로 명시적 설정
            self.model.eval()
            with torch.no_grad():
                fused = self.model.fusion_layer(fused)
                # Classifier 통과
                logits = self.model.classifier(fused)

            # Softmax 확률로 변환 (SHAP은 확률값을 선호)
            probs = torch.softmax(logits, dim=-1)

            return probs.detach().cpu().numpy()

        return predict_fn

    def explain_single_sample(
        self,
        paragraph_audios: torch.Tensor,
        paragraph_length: int,
        word_audios: torch.Tensor,
        word_length: int,
        ddk_audios: torch.Tensor,
        mpt_audios: torch.Tensor,
        target_class: Optional[int] = None,
        device: str = 'cuda'
    ) -> Dict:
        """
        단일 샘플의 SHAP values 계산

        Args:
            샘플 데이터
            target_class: 목표 클래스 (None이면 예측된 클래스 사용)
            device: 디바이스

        Returns:
            SHAP 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        # 배경 데이터가 없으면 에러
        if self.background_data is None:
            raise ValueError("배경 데이터가 준비되지 않았습니다. prepare_background_data()를 먼저 호출하세요.")

        # 배치 차원 추가
        paragraph_audios_batch = paragraph_audios.unsqueeze(0).to(device)
        word_audios_batch = word_audios.unsqueeze(0).to(device)
        ddk_audios_batch = ddk_audios.unsqueeze(0).to(device)
        mpt_audios_batch = mpt_audios.unsqueeze(0).to(device)
        paragraph_lengths = torch.tensor([paragraph_length], device=device)
        word_lengths = torch.tensor([word_length], device=device)

        # Forward pass로 태스크 임베딩 추출
        with torch.no_grad():
            logits, explanations = self.model(
                paragraph_audios_batch, paragraph_lengths,
                word_audios_batch, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                return_explanations=True
            )

        # 태스크 임베딩 concatenate
        task_embeddings = explanations['task_embeddings']
        combined_embedding = torch.cat([
            task_embeddings['paragraph'],
            task_embeddings['word'],
            task_embeddings['ddk'],
            task_embeddings['mpt']
        ], dim=1).cpu().numpy()  # (1, 1024)

        # 예측 클래스 결정
        if target_class is None:
            target_class = torch.argmax(logits, dim=-1).item()

        # SHAP Explainer 생성
        if self.method == 'deep':
            # DeepSHAP: PyTorch 모델 직접 사용
            pytorch_model = self._create_pytorch_model_wrapper(device)
            background_tensor = torch.tensor(
                self.background_data, dtype=torch.float32, device=device, requires_grad=True
            )
            explainer = shap.DeepExplainer(pytorch_model, background_tensor)

            # SHAP values 계산 (Tensor 입력)
            combined_embedding_tensor = torch.tensor(
                combined_embedding, dtype=torch.float32, device=device, requires_grad=True
            )
            shap_values = explainer.shap_values(combined_embedding_tensor)

        else:  # method == 'kernel'
            # KernelSHAP: 함수 기반
            predict_fn = self._create_model_wrapper(device)
            explainer = shap.KernelExplainer(predict_fn, self.background_data)
            shap_values = explainer.shap_values(combined_embedding)

        # shap_values는 (1, 1024, n_classes) 형태
        # 각 클래스별 SHAP values를 태스크별로 분리
        task_shap_values = {}

        for class_idx in range(len(shap_values)):
            class_shap = shap_values[class_idx][0]  # (1024,)

            task_shap_values[class_idx] = {
                'paragraph': class_shap[:256],
                'word': class_shap[256:512],
                'ddk': class_shap[512:768],
                'mpt': class_shap[768:]
            }

        # 각 태스크의 SHAP importance (절대값 평균)
        task_importance = {}
        for task_name in self.task_names:
            task_shap = task_shap_values[target_class][task_name]
            task_importance[task_name] = {
                'shap_value': float(np.mean(task_shap)),
                'shap_abs': float(np.mean(np.abs(task_shap))),
                'shap_sum': float(np.sum(task_shap))
            }

        result = {
            'predicted_class': target_class,
            'task_shap_values': task_shap_values,
            'task_importance': task_importance,
            'base_value': float(explainer.expected_value[target_class])
        }

        return result

    def analyze_batch(
        self,
        dataloader,
        max_samples: int = 100,
        device: str = 'cuda'
    ) -> Dict:
        """
        배치 데이터의 SHAP 분석

        Args:
            dataloader: 데이터로더
            max_samples: 최대 분석 샘플 수
            device: 디바이스

        Returns:
            배치 SHAP 분석 결과
        """
        self.model.to(device)
        self.model.eval()

        # 배경 데이터 준비 (아직 안 했으면)
        if self.background_data is None:
            print("배경 데이터 준비 중...")
            self._prepare_background_data(dataloader, n_background=50, device=device)

        # SHAP Explainer 생성
        if self.method == 'deep':
            # DeepSHAP
            print(f"⚡ DeepSHAP Explainer 생성 중...")
            pytorch_model = self._create_pytorch_model_wrapper(device)
            background_tensor = torch.tensor(
                self.background_data, dtype=torch.float32, device=device, requires_grad=True
            )
            explainer = shap.DeepExplainer(pytorch_model, background_tensor)

            # 배경 데이터로 모델 테스트
            print("\n🔍 PyTorch 모델 검증 중...")
            with torch.no_grad():
                test_pred = pytorch_model(background_tensor[:2])
            print(f"   - 테스트 예측 shape: {test_pred.shape}")
            print(f"   - 테스트 예측 값 범위: min={test_pred.min():.4f}, max={test_pred.max():.4f}")
            print(f"   - 테스트 예측 합계: {test_pred.sum(dim=1).cpu().numpy()}")

        else:  # method == 'kernel'
            # KernelSHAP
            print(f"🐢 KernelSHAP Explainer 생성 중...")
            predict_fn = self._create_model_wrapper(device)
            explainer = shap.KernelExplainer(predict_fn, self.background_data)

            # 배경 데이터로 predict_fn 테스트
            print("\n🔍 predict_fn 검증 중...")
            test_pred = predict_fn(self.background_data[:2])
            print(f"   - 테스트 예측 shape: {test_pred.shape}")
            print(f"   - 테스트 예측 값 범위: min={np.min(test_pred):.4f}, max={np.max(test_pred):.4f}")
            print(f"   - 테스트 예측 합계: {np.sum(test_pred, axis=1)}")

        all_shap_values = {task: [] for task in self.task_names}
        all_labels = []
        all_predictions = []

        sample_count = 0
        nan_count = 0
        error_count = 0

        print(f"\nSHAP 분석 시작 (최대 {max_samples}개 샘플)...")

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="SHAP 분석"):
                if sample_count >= max_samples:
                    break

                paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

                # 길이 계산
                paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=device)
                word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=device)

                # 패딩 처리
                padded_paragraph, padded_word, ddk_batch, mpt_batch = self._prepare_batch(
                    paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, device
                )

                # Forward pass
                logits, explanations = self.model(
                    padded_paragraph, paragraph_lengths,
                    padded_word, word_lengths,
                    ddk_batch, mpt_batch,
                    return_explanations=True
                )

                # 예측
                predictions = torch.argmax(logits, dim=-1)

                # 태스크 임베딩 concatenate
                task_embeddings = explanations['task_embeddings']
                combined_embedding = torch.cat([
                    task_embeddings['paragraph'],
                    task_embeddings['word'],
                    task_embeddings['ddk'],
                    task_embeddings['mpt']
                ], dim=1).cpu().numpy()  # (batch_size, 1024)

                # SHAP values 계산 (배치 단위)
                try:
                    if self.method == 'deep':
                        # DeepSHAP: Tensor 입력
                        combined_embedding_tensor = torch.tensor(
                            combined_embedding, dtype=torch.float32, device=device, requires_grad=True
                        )
                        shap_values = explainer.shap_values(combined_embedding_tensor)

                        # DeepSHAP는 Tensor를 반환할 수 있으므로 numpy로 변환
                        if isinstance(shap_values, list):
                            shap_values = [sv.cpu().numpy() if isinstance(sv, torch.Tensor) else sv
                                         for sv in shap_values]
                        elif isinstance(shap_values, torch.Tensor):
                            shap_values = shap_values.cpu().numpy()

                    else:  # method == 'kernel'
                        # KernelSHAP: numpy 입력
                        shap_values = explainer.shap_values(combined_embedding)

                    # 🔍 디버깅: SHAP values 형태 확인 (첫 배치만)
                    if sample_count == 0:
                        print(f"\n🔍 SHAP values 구조 분석 ({self.method.upper()}):")
                        print(f"   - Type: {type(shap_values)}")
                        if isinstance(shap_values, list):
                            print(f"   - 리스트 길이 (클래스 수): {len(shap_values)}")
                            print(f"   - 각 원소 shape: {[sv.shape for sv in shap_values]}")
                            if len(shap_values) > 0:
                                sv_array = shap_values[0] if isinstance(shap_values[0], np.ndarray) else shap_values[0].cpu().numpy()
                                print(f"   - shap_values[0] 통계: mean={np.mean(sv_array):.4f}, std={np.std(sv_array):.4f}")
                        else:
                            sv_array = shap_values if isinstance(shap_values, np.ndarray) else shap_values.cpu().numpy()
                            print(f"   - Shape: {sv_array.shape}")
                            print(f"   - 통계: mean={np.mean(sv_array):.4f}, std={np.std(sv_array):.4f}")

                except Exception as e:
                    print(f"⚠️  SHAP 계산 실패 (배치 스킵): {str(e)}")
                    import traceback
                    traceback.print_exc()
                    error_count += 1
                    continue

                # 각 샘플에 대해 처리
                batch_size = combined_embedding.shape[0]
                for i in range(batch_size):
                    if sample_count >= max_samples:
                        break

                    pred_class = predictions[i].item()
                    true_class = y[i].item()

                    # 예측된 클래스의 SHAP values
                    # SHAP 반환 형태에 따라 인덱싱 방식 결정
                    try:
                        if isinstance(shap_values, list):
                            # shap_values = List[Array], shap_values[class_idx].shape = (n_samples, 1024)
                            sample_shap = shap_values[pred_class][i]  # (1024,)
                        else:
                            # shap_values.shape = (n_samples, 1024, n_classes)
                            sample_shap = shap_values[i, :, pred_class]  # (1024,)
                    except Exception as e:
                        print(f"⚠️  샘플 {sample_count} 인덱싱 실패: {str(e)}")
                        error_count += 1
                        continue

                    # NaN 체크 및 필터링
                    if np.any(np.isnan(sample_shap)):
                        if nan_count < 3:  # 처음 3개만 출력
                            print(f"⚠️  샘플 {sample_count}에서 NaN 발견, 스킵")
                        nan_count += 1
                        continue

                    # 🔍 디버깅: 첫 번째 유효 샘플 출력
                    if sample_count == 0:
                        print(f"\n🔍 첫 번째 유효 샘플 SHAP values:")
                        print(f"   - sample_shap shape: {sample_shap.shape}")
                        print(f"   - sample_shap 통계: mean={np.mean(sample_shap):.4f}, std={np.std(sample_shap):.4f}")
                        print(f"   - Paragraph SHAP: mean={np.mean(sample_shap[:256]):.4f}")
                        print(f"   - Word SHAP: mean={np.mean(sample_shap[256:512]):.4f}")
                        print(f"   - DDK SHAP: mean={np.mean(sample_shap[512:768]):.4f}")
                        print(f"   - MPT SHAP: mean={np.mean(sample_shap[768:]):.4f}\n")

                    # 태스크별로 분리하여 저장
                    all_shap_values['paragraph'].append(sample_shap[:256])
                    all_shap_values['word'].append(sample_shap[256:512])
                    all_shap_values['ddk'].append(sample_shap[512:768])
                    all_shap_values['mpt'].append(sample_shap[768:])

                    all_labels.append(true_class)
                    all_predictions.append(pred_class)

                    sample_count += 1

        print(f"\n✅ SHAP 분석 완료:")
        print(f"   - 유효 샘플: {sample_count}개")
        print(f"   - NaN 샘플: {nan_count}개")
        print(f"   - 에러 샘플: {error_count}개")

        # 전체 통계 계산
        print(f"\n📊 통계 계산 중...")
        task_statistics = {}
        for task_name in self.task_names:
            print(f"   - {task_name}: {len(all_shap_values[task_name])}개 샘플")

            if len(all_shap_values[task_name]) == 0:
                # 데이터가 없으면 0으로 초기화
                print(f"     ⚠️  {task_name}: 데이터 없음, 0으로 초기화")
                task_statistics[task_name] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'abs_mean': 0.0,
                    'abs_std': 0.0,
                    'min': 0.0,
                    'max': 0.0
                }
                continue

            task_shap_array = np.array(all_shap_values[task_name])  # (n_samples, 256)

            # 각 샘플의 태스크별 평균 SHAP value
            sample_means = np.mean(task_shap_array, axis=1)  # (n_samples,)
            sample_abs_means = np.mean(np.abs(task_shap_array), axis=1)  # (n_samples,)

            # NaN 필터링
            valid_means_before = len(sample_means)
            sample_means = sample_means[~np.isnan(sample_means)]
            sample_abs_means = sample_abs_means[~np.isnan(sample_abs_means)]
            valid_means_after = len(sample_means)

            if valid_means_before != valid_means_after:
                print(f"     ⚠️  {task_name}: NaN 필터링 {valid_means_before} -> {valid_means_after}")

            # 유효한 데이터가 없으면 0으로 처리
            if len(sample_means) == 0:
                print(f"     ⚠️  {task_name}: 유효 데이터 없음, 0으로 초기화")
                task_statistics[task_name] = {
                    'mean': 0.0,
                    'std': 0.0,
                    'abs_mean': 0.0,
                    'abs_std': 0.0,
                    'min': 0.0,
                    'max': 0.0
                }
            else:
                task_statistics[task_name] = {
                    'mean': float(np.mean(sample_means)),
                    'std': float(np.std(sample_means)),
                    'abs_mean': float(np.mean(sample_abs_means)),
                    'abs_std': float(np.std(sample_abs_means)),
                    'min': float(np.min(sample_means)),
                    'max': float(np.max(sample_means))
                }
                print(f"     ✅ {task_name}: mean={task_statistics[task_name]['mean']:.4f}, abs_mean={task_statistics[task_name]['abs_mean']:.4f}")

        result = {
            'task_statistics': task_statistics,
            'n_samples': sample_count,
            'n_nan_samples': nan_count,
            'n_error_samples': error_count,
            'all_shap_values': all_shap_values,
            'labels': all_labels,
            'predictions': all_predictions
        }

        return result

    def compute_global_importance(
        self,
        batch_results: Dict,
        class_names: Optional[List[str]] = None
    ) -> Dict:
        """
        클래스별 전역 SHAP 중요도 계산

        Args:
            batch_results: analyze_batch()의 결과
            class_names: 클래스 이름 리스트

        Returns:
            클래스별 태스크 중요도
        """
        all_shap_values = batch_results['all_shap_values']
        labels = batch_results['labels']
        predictions = batch_results['predictions']

        # 클래스 수 추정
        n_classes = max(max(labels), max(predictions)) + 1

        if class_names is None:
            class_names = [f"Class_{i}" for i in range(n_classes)]

        # 클래스별 SHAP 중요도
        class_specific_importance = {}

        for class_idx in range(n_classes):
            # 해당 클래스로 예측된 샘플들의 인덱스
            class_indices = [i for i, pred in enumerate(predictions) if pred == class_idx]

            if len(class_indices) == 0:
                continue

            class_importance = {}
            for task_name in self.task_names:
                if len(all_shap_values[task_name]) == 0:
                    class_importance[task_name] = {
                        'mean': 0.0,
                        'std': 0.0,
                        'abs_mean': 0.0,
                        'abs_std': 0.0
                    }
                    continue

                task_shap_array = np.array(all_shap_values[task_name])  # (n_samples, 256)
                class_task_shap = task_shap_array[class_indices]  # (n_class_samples, 256)

                # 평균 SHAP value
                sample_means = np.mean(class_task_shap, axis=1)  # (n_class_samples,)
                sample_abs_means = np.mean(np.abs(class_task_shap), axis=1)  # (n_class_samples,)

                # NaN 필터링
                sample_means = sample_means[~np.isnan(sample_means)]
                sample_abs_means = sample_abs_means[~np.isnan(sample_abs_means)]

                if len(sample_means) == 0:
                    class_importance[task_name] = {
                        'mean': 0.0,
                        'std': 0.0,
                        'abs_mean': 0.0,
                        'abs_std': 0.0
                    }
                else:
                    class_importance[task_name] = {
                        'mean': float(np.mean(sample_means)),
                        'std': float(np.std(sample_means)),
                        'abs_mean': float(np.mean(sample_abs_means)),
                        'abs_std': float(np.std(sample_abs_means))
                    }

            class_specific_importance[class_names[class_idx]] = class_importance

        # 태스크 중요도 랭킹 (전체 평균 기준)
        task_avg_importance = {}
        for task_name in self.task_names:
            if len(all_shap_values[task_name]) == 0:
                task_avg_importance[task_name] = 0.0
                continue

            task_shap_array = np.array(all_shap_values[task_name])
            sample_abs_means = np.mean(np.abs(task_shap_array), axis=1)

            # NaN 필터링
            sample_abs_means = sample_abs_means[~np.isnan(sample_abs_means)]

            if len(sample_abs_means) == 0:
                task_avg_importance[task_name] = 0.0
            else:
                task_avg_importance[task_name] = float(np.mean(sample_abs_means))

        # 내림차순 정렬
        task_ranking = sorted(task_avg_importance.items(), key=lambda x: x[1], reverse=True)

        result = {
            'class_specific_importance': class_specific_importance,
            'task_ranking': task_ranking,
            'task_avg_importance': task_avg_importance
        }

        return result
