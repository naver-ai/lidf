#!/bin/bash
# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
# LLaMA-3-8B KD recipe (paper §4.1).
#   usage: bash scripts/llama3_8b.sh <pca|uniform|inverted>
# Peak LR 1e-4, warmup 500, cosine decay to 1e-6 (default min_lr_ratio 0.01) over an 8K-step schedule
# (--scheduler_steps 8000), trained for MAX_STEPS = 3000 steps.
# micro-batch 4 x grad_accum 8 x 8 GPUs = 256 sequences.
TEACHER="meta-llama/Meta-Llama-3-8B"
CONFIG_MODULE="configs.llama3_8b"
ALLOC="${1:?allocation}"
RUN_DIR="${OUTPUT_ROOT:-<OUTPUT_ROOT>}/llama3_8b"
MAX_STEPS="${MAX_STEPS:-3000}"
TRAIN_ARGS=(--lr 1e-4 --min_lr_ratio 0.01 --warmup 500 --batch_size 4 --grad_accum 8
            --max_steps "${MAX_STEPS}" --scheduler_steps 8000)
source "$(dirname "$0")/_common.sh"
run_init
run_train
run_eval init step1000 step2000 step3000
