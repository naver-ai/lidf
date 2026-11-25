#!/bin/bash
# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
# Qwen3-8B-Base KD recipe (paper §4.1).
#   usage: bash scripts/qwen3_8b_base.sh <pca|uniform|inverted>
# Peak LR 1e-4, warmup 300, constant LR after warmup (cosine with min_lr_ratio 1.0),
# 3K steps, micro-batch 8 x grad_accum 4 x 8 GPUs = 256 sequences.
TEACHER="Qwen/Qwen3-8B-Base"
CONFIG_MODULE="configs.qwen3_8b_base"
ALLOC="${1:?allocation}"
RUN_DIR="${OUTPUT_ROOT:-<OUTPUT_ROOT>}/qwen3_8b_base"
TRAIN_ARGS=(--lr 1e-4 --scheduler cosine --min_lr_ratio 1.0 --warmup 300 --batch_size 8 --grad_accum 4
            --max_steps 3000 --scheduler_steps 3000)
source "$(dirname "$0")/_common.sh"
run_init
run_train
run_eval init step1000 step2000 step3000
