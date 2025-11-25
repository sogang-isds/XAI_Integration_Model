#!/bin/bash
# 테스트 세트 전체 성능 평가 실행 스크립트

python examples/evaluate_test_set.py \
  --ckpt_path checkpoints/multi_task_fusion/multitask_shared/exp_20251024_100738/multitask_shared-epoch=08-val_macro_acc=0.8333.ckpt \
  --save_results \
  --output_path evaluation_results/test_set_results.json
