#!/bin/bash
# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
# Gemma-3-4B KD recipe (paper §4.1).
#   usage: bash scripts/gemma3_4b.sh <pca|uniform|inverted>
# Teacher = text tower of google/gemma-3-4b-pt; create it once with
#   python scripts/extract_gemma3_text.py ${OUTPUT_ROOT}/gemma3_4b_pt_text
# Peak LR 1e-4, warmup 300, cosine decay to 1e-5 (min_lr_ratio 0.1) over an 8K-step schedule
# (--scheduler_steps 8000), trained for MAX_STEPS = 3000 steps.
# micro-batch 8 x grad_accum 4 x 8 GPUs = 256 sequences.
OUTPUT_ROOT="${OUTPUT_ROOT:-<OUTPUT_ROOT>}"
TEACHER="${OUTPUT_ROOT}/gemma3_4b_pt_text"
CONFIG_MODULE="configs.gemma3_4b"
ALLOC="${1:?allocation}"
RUN_DIR="${OUTPUT_ROOT}/gemma3_4b"
MAX_STEPS="${MAX_STEPS:-3000}"
TRAIN_ARGS=(--lr 1e-4 --scheduler cosine --min_lr_ratio 0.1 --warmup 300 --batch_size 8 --grad_accum 4
            --max_steps "${MAX_STEPS}" --scheduler_steps 8000)
source "$(dirname "$0")/_common.sh"
[ -f "${TEACHER}/config.json" ] || { echo "run scripts/extract_gemma3_text.py ${TEACHER} first"; exit 1; }
run_init
run_train
run_eval init step1000 step2000 step3000
