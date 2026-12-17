# 멀티태스크 융합 아키텍처 변형

화자 레벨 심각도 분류를 위해 실험한 태스크 융합 구조들이다. 각 파일은 독립 실행 가능한
PyTorch Lightning 모듈로, 9개 음성 태스크의 Whisper 인코더 표현을 서로 다른 방식으로
결합한다.

> ⚠️ **참고 구현이다.** 현재 유지보수 대상은
> [`training/multi_task_fusion/`](../multi_task_fusion/)의 모델들이며, 이 디렉토리의
> 코드는 실험 기록 보존을 위해 복원한 것이다. 최신 `dataset.py` / `model_components.py`
> API와 어긋날 수 있으므로 그대로 실행되지 않을 수 있다.

## 변형 목록

| 파일 | 융합 방식 | 핵심 모듈 | 줄 수 |
|---|---|---|---|
| [multitask_adaptive.py](multitask_adaptive.py) | 태스크별 가중치를 학습해 적응적으로 융합 | `MultiTaskSpeakerFusionAdaptiveModel` | 653 |
| [multitask_gated.py](multitask_gated.py) | 게이팅으로 태스크 기여도를 조절 | `GatedFusionModule` | 681 |
| [multitask_residual.py](multitask_residual.py) | 잔차 연결 기반 융합 | `MultiTaskSpeakerFusionResidualModel` | 670 |
| [multitask_cross_attention.py](multitask_cross_attention.py) | 태스크 간 교차 어텐션 | `CrossTaskAttention` | 685 |
| [multitask_dtsa.py](multitask_dtsa.py) | 동적 태스크 어텐션 (DTSA) | `DynamicTaskAttentionModule` | 786 |
| [multitask_tcaf.py](multitask_tcaf.py) | 시간 맥락 인지 융합 (TCAF) — 태스크 내/간 시간 정렬 | `IntraTaskTemporalModule`, `InterTaskTemporalAlignmentModule`, `TemporalContextPoolingModule` | 966 |
| [multitask_independent_encoders.py](multitask_independent_encoders.py) | 태스크마다 별도 인코더 사용 | `MultiTaskSpeakerFusionIndependentEncodersModel` | 764 |
| [multitask_all_tasks.py](multitask_all_tasks.py) | 9개 태스크 전체를 한 번에 입력 | `MultiTaskAllTasksSpeakerFusionModel` | 963 |

## 현재 유지되는 모델과의 관계

세 가지 학습 전략을 비교했다.

- `training/single_file/` — 태스크별 단일 파일 모델 (baseline)
- `training/speaker_fusion/` — 태스크 내 화자 레벨 융합
- `training/multi_task_fusion/` — 태스크 간 융합 (현재 주력)

이 디렉토리의 변형들은 세 번째 전략을 탐색하는 과정에서 나왔고, 최종적으로
`whisper_multitask_shared_encoder.py`(공유 인코더)가 채택됐다.

아키텍처별 설계 의도는 [`docs/`](../../docs/)의 다음 문서들을 참조한다.

- [docs/SHARED_ENCODER_ARCHITECTURE.md](../../docs/SHARED_ENCODER_ARCHITECTURE.md)
- [docs/model_architecture_multitask_fusion.md](../../docs/model_architecture_multitask_fusion.md)
- [docs/model_architecture_multitask_independent_encoders.md](../../docs/model_architecture_multitask_independent_encoders.md)
- [docs/METHODOLOGY.md](../../docs/METHODOLOGY.md)
