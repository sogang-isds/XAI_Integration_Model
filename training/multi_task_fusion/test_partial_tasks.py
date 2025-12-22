"""
Multi-Task Shared Encoder 모델의 부분 태스크 조합 성능 테스트

목적: 멀티태스크로 학습된 모델이 단일 태스크나 일부 태스크 조합으로
      입력을 받았을 때의 성능을 평가

임상 태스크 4개:
- P (Paragraph): 문단 읽기 (Task 006)
- W (Word): 단어 읽기 (Task 009)
- D (DDK): 길항반복운동 (Tasks 002-005)
- M (MPT): 연장발성 (Tasks 001, 007, 008)

테스트 조합: 15가지
- 단일 (4개): {P}, {W}, {D}, {M}
- 2개 (6개): {P,W}, {P,D}, {P,M}, {W,D}, {W,M}, {D,M}
- 3개 (4개): {P,W,D}, {P,W,M}, {P,D,M}, {W,D,M}
- 전체 (1개): {P,W,D,M}
"""

import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
import os
import sys
import warnings
from itertools import combinations
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 프로젝트 루트를 Python 경로에 추가
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

warnings.filterwarnings('ignore', message='.*StreamingMediaDecoder.*', category=UserWarning)
warnings.filterwarnings('ignore', message='.*torchcodec.*', category=UserWarning)

from argparse import ArgumentParser
from whisper_multitask_shared_encoder import MultiTaskAllTasksSpeakerFusionModel
from common import AUDIO_DATA_HOME


def generate_all_task_combinations():
    """
    4개 태스크의 모든 조합 생성 (2^4 - 1 = 15가지)

    Returns:
        list: 태스크 조합 리스트, 각 항목은 (조합_이름, 사용할_태스크_리스트, 마스킹할_태스크_리스트)
    """
    tasks = ['paragraph', 'word', 'ddk', 'mpt']
    task_abbr = {'paragraph': 'P', 'word': 'W', 'ddk': 'D', 'mpt': 'M'}

    combinations_list = []

    # 1개부터 4개까지의 모든 조합
    for r in range(1, 5):
        for combo in combinations(tasks, r):
            combo_list = list(combo)
            # 마스킹할 태스크는 전체에서 선택된 것을 제외
            mask_tasks = [t for t in tasks if t not in combo_list]

            # 조합 이름 생성 (예: "P+W", "P+W+D")
            combo_name = '+'.join([task_abbr[t] for t in combo_list])

            combinations_list.append({
                'name': combo_name,
                'tasks': combo_list,
                'mask_tasks': mask_tasks,
                'num_tasks': len(combo_list)
            })

    # num_tasks로 정렬 (단일 → 2개 → 3개 → 전체)
    combinations_list.sort(key=lambda x: x['num_tasks'])

    return combinations_list


def test_model_with_task_combination(model, dataloader, combination, device):
    """
    특정 태스크 조합으로 모델 테스트

    Args:
        model: 학습된 MultiTaskAllTasksSpeakerFusionModel
        dataloader: 테스트 데이터로더
        combination: 테스크 조합 정보 딕셔너리
        device: 실행 디바이스

    Returns:
        dict: 성능 메트릭 (macro_acc, micro_acc, per_class_acc, predictions, labels)
    """
    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            paragraph_audios_list, word_audios_list, ddk_audios, mpt_audios, y, speaker_ids = batch

            # 각 화자의 실제 세그먼트/윈도우 수 계산
            paragraph_lengths = torch.tensor([len(segs) for segs in paragraph_audios_list], device=device)
            word_lengths = torch.tensor([len(wins) for wins in word_audios_list], device=device)

            # 패딩 처리 - Paragraph
            max_paragraph_segments = max(paragraph_lengths)
            padded_paragraph = []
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
                    device_seg = segs[0].device if len(segs) > 0 else 'cpu'
                    zero_seg = torch.zeros(max_audio_len_paragraph, device=device_seg)
                    padded_segs_list.extend([zero_seg] * padding_count)

                padded_paragraph.append(torch.stack(padded_segs_list))

            padded_paragraph = torch.stack(padded_paragraph).to(device)

            # 패딩 처리 - Word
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
                    device_win = wins[0].device if len(wins) > 0 else 'cpu'
                    zero_win = torch.zeros(max_audio_len_word, device=device_win)
                    padded_wins_list.extend([zero_win] * padding_count)

                padded_word.append(torch.stack(padded_wins_list))

            padded_word = torch.stack(padded_word).to(device)

            # 패딩 처리 - DDK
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

            # 패딩 처리 - MPT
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

            # 태스크 마스킹을 사용하여 추론
            logits = model.forward_with_task_mask(
                padded_paragraph, paragraph_lengths,
                padded_word, word_lengths,
                ddk_audios_batch, mpt_audios_batch,
                mask_tasks=combination['mask_tasks']
            )

            preds = torch.argmax(logits, dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    # 성능 메트릭 계산
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Micro Accuracy (전체 정확도)
    micro_acc = accuracy_score(all_labels, all_preds)

    # Macro Accuracy (클래스별 정확도의 평균)
    per_class_acc = []
    unique_classes = np.unique(all_labels)
    for cls in unique_classes:
        cls_mask = all_labels == cls
        cls_acc = accuracy_score(all_labels[cls_mask], all_preds[cls_mask])
        per_class_acc.append(cls_acc)
    macro_acc = np.mean(per_class_acc)

    return {
        'macro_acc': macro_acc,
        'micro_acc': micro_acc,
        'per_class_acc': per_class_acc,
        'predictions': all_preds,
        'labels': all_labels,
        'unique_classes': unique_classes
    }


def main():
    parser = ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="학습된 모델 체크포인트 경로")
    parser.add_argument("--output_dir", type=str, default="evaluation_results/partial_tasks",
                       help="결과 저장 디렉토리")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="배치 크기")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                       help="실행 디바이스")

    args = parser.parse_args()

    # 출력 디렉토리 생성
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Multi-Task Shared Encoder 부분 태스크 성능 테스트")
    print("=" * 80)
    print(f"\n✓ 체크포인트: {args.checkpoint}")
    print(f"✓ 출력 디렉토리: {args.output_dir}")
    print(f"✓ 배치 크기: {args.batch_size}")
    print(f"✓ 디바이스: {args.device}\n")

    # 모델 로드
    print("📦 모델 로딩 중...")
    model = MultiTaskAllTasksSpeakerFusionModel.load_from_checkpoint(
        args.checkpoint,
        map_location=args.device,
        strict=False
    )
    model.eval()
    print("✓ 모델 로딩 완료\n")

    # 테스트 데이터셋 설정
    print("📁 테스트 데이터셋 로딩 중...")
    model.setup("test")

    # 배치 크기를 지정하여 새로운 DataLoader 생성
    test_dataloader = DataLoader(
        model.test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=lambda x: model._collate_fn(x),
        persistent_workers=True,
        pin_memory=True
    )
    print(f"✓ 테스트 샘플 수: {len(model.test_dataset)}\n")

    # 모든 태스크 조합 생성
    combinations_list = generate_all_task_combinations()
    print(f"📊 테스트할 조합 수: {len(combinations_list)}")
    print("   - 단일 태스크: 4개")
    print("   - 2개 조합: 6개")
    print("   - 3개 조합: 4개")
    print("   - 전체 태스크: 1개\n")

    # 각 조합에 대해 테스트 수행
    results = []

    print("🔬 태스크 조합별 성능 테스트 시작...\n")
    print("-" * 80)

    for i, combo in enumerate(combinations_list, 1):
        print(f"[{i:2d}/{len(combinations_list)}] {combo['name']:15s} ", end='')
        print(f"(사용: {', '.join(combo['tasks'])})", end='')

        # 테스트 수행
        metrics = test_model_with_task_combination(
            model, test_dataloader, combo, args.device
        )

        # 결과 저장
        result = {
            'combination': combo['name'],
            'num_tasks': combo['num_tasks'],
            'tasks_used': ', '.join(combo['tasks']),
            'macro_accuracy': metrics['macro_acc'],
            'micro_accuracy': metrics['micro_acc']
        }

        # 클래스별 정확도 추가
        for cls_idx, cls_acc in zip(metrics['unique_classes'], metrics['per_class_acc']):
            result[f'class_{cls_idx}_accuracy'] = cls_acc

        results.append(result)

        print(f" → Macro: {metrics['macro_acc']:.4f}, Micro: {metrics['micro_acc']:.4f}")

    print("-" * 80)
    print("\n✓ 모든 조합 테스트 완료\n")

    # 결과를 DataFrame으로 변환
    df_results = pd.DataFrame(results)

    # CSV 저장
    csv_path = output_dir / "partial_tasks_results.csv"
    df_results.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"💾 결과 저장: {csv_path}\n")

    # 결과 요약 출력
    print("=" * 80)
    print("결과 요약")
    print("=" * 80)
    print("\n[단일 태스크 성능]")
    single_task = df_results[df_results['num_tasks'] == 1].sort_values('macro_accuracy', ascending=False)
    for _, row in single_task.iterrows():
        print(f"  {row['combination']:5s}: Macro {row['macro_accuracy']:.4f}, Micro {row['micro_accuracy']:.4f}")

    print("\n[2개 조합 성능 (상위 3개)]")
    two_tasks = df_results[df_results['num_tasks'] == 2].sort_values('macro_accuracy', ascending=False).head(3)
    for _, row in two_tasks.iterrows():
        print(f"  {row['combination']:10s}: Macro {row['macro_accuracy']:.4f}, Micro {row['micro_accuracy']:.4f}")

    print("\n[3개 조합 성능]")
    three_tasks = df_results[df_results['num_tasks'] == 3].sort_values('macro_accuracy', ascending=False)
    for _, row in three_tasks.iterrows():
        print(f"  {row['combination']:15s}: Macro {row['macro_accuracy']:.4f}, Micro {row['micro_accuracy']:.4f}")

    print("\n[전체 태스크 성능 (Baseline)]")
    all_tasks = df_results[df_results['num_tasks'] == 4]
    for _, row in all_tasks.iterrows():
        print(f"  {row['combination']:20s}: Macro {row['macro_accuracy']:.4f}, Micro {row['micro_accuracy']:.4f}")

    # 시각화
    print("\n📊 결과 시각화 생성 중...")

    # 1. Macro Accuracy 비교 바 차트
    plt.figure(figsize=(14, 6))
    colors = ['#ff6b6b' if n == 1 else '#4ecdc4' if n == 2 else '#45b7d1' if n == 3 else '#96ceb4'
              for n in df_results['num_tasks']]
    bars = plt.bar(range(len(df_results)), df_results['macro_accuracy'], color=colors)
    plt.xticks(range(len(df_results)), df_results['combination'], rotation=45, ha='right')
    plt.ylabel('Macro Accuracy', fontsize=12)
    plt.title('Multi-Task Shared Encoder: Macro Accuracy by Task Combination', fontsize=14, fontweight='bold')
    plt.axhline(y=df_results[df_results['num_tasks'] == 4]['macro_accuracy'].values[0],
                color='red', linestyle='--', linewidth=2, label='All Tasks (Baseline)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'macro_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Micro Accuracy 비교 바 차트
    plt.figure(figsize=(14, 6))
    bars = plt.bar(range(len(df_results)), df_results['micro_accuracy'], color=colors)
    plt.xticks(range(len(df_results)), df_results['combination'], rotation=45, ha='right')
    plt.ylabel('Micro Accuracy', fontsize=12)
    plt.title('Multi-Task Shared Encoder: Micro Accuracy by Task Combination', fontsize=14, fontweight='bold')
    plt.axhline(y=df_results[df_results['num_tasks'] == 4]['micro_accuracy'].values[0],
                color='red', linestyle='--', linewidth=2, label='All Tasks (Baseline)')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'micro_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. 태스크 수별 평균 성능
    plt.figure(figsize=(10, 6))
    avg_by_num = df_results.groupby('num_tasks')[['macro_accuracy', 'micro_accuracy']].mean()
    x = avg_by_num.index
    width = 0.35
    plt.bar(x - width/2, avg_by_num['macro_accuracy'], width, label='Macro Accuracy', color='#4ecdc4')
    plt.bar(x + width/2, avg_by_num['micro_accuracy'], width, label='Micro Accuracy', color='#ff6b6b')
    plt.xlabel('Number of Tasks', fontsize=12)
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Average Performance by Number of Tasks', fontsize=14, fontweight='bold')
    plt.xticks(x)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'average_by_num_tasks.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Heatmap (조합 x 메트릭)
    plt.figure(figsize=(10, 12))
    heatmap_data = df_results[['combination', 'macro_accuracy', 'micro_accuracy']].set_index('combination')
    sns.heatmap(heatmap_data.T, annot=True, fmt='.4f', cmap='YlOrRd', cbar_kws={'label': 'Accuracy'})
    plt.title('Performance Heatmap by Task Combination', fontsize=14, fontweight='bold')
    plt.xlabel('Task Combination', fontsize=12)
    plt.ylabel('Metric', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ 시각화 저장 완료: {output_dir}\n")

    print("=" * 80)
    print("테스트 완료!")
    print("=" * 80)


if __name__ == "__main__":
    main()
