#!/bin/bash
# 단일 화자 추론 실행 스크립트

python examples/03_file_inference.py \
  --config examples/config_single.json \
  --ckpt_path checkpoints/multi_task_fusion/multitask_shared/exp_20251024_100738/multitask_shared-epoch=08-val_macro_acc=0.8333.ckpt
