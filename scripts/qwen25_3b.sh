#!/bin/bash
# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
# Qwen2.5-3B KD recipe (paper §4.1 / §4.3).
#   usage: bash scripts/qwen25_3b.sh <pca|uniform|inverted>
# Peak LR 1e-4, warmup 300, cosine decay to 1e-5 (min_lr_ratio 0.1) over an 8K-step schedule
# (--scheduler_steps 8000), trained for MAX_STEPS = 3000 steps.
# micro-batch 16 x grad_accum 2 x 8 GPUs = 256 sequences of 2,048 tokens.
TEACHER="Qwen/Qwen2.5-3B"
CONFIG_MODULE="configs.qwen25_3b_3way"
ALLOC="${1:?allocation}"
RUN_DIR="${OUTPUT_ROOT:-<OUTPUT_ROOT>}/qwen25_3b"
MAX_STEPS="${MAX_STEPS:-3000}"
TRAIN_ARGS=(--lr 1e-4 --scheduler cosine --min_lr_ratio 0.1 --warmup 300 --batch_size 16 --grad_accum 2
            --max_steps "${MAX_STEPS}" --scheduler_steps 8000)
source "$(dirname "$0")/_common.sh"
run_init
run_train
run_eval init step1000 step2000 step3000
