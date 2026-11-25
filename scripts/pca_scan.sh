#!/bin/bash
# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
# Step 1: per-layer PCA scan of a teacher (100K SlimPajama tokens, ranks at 10%..90% of D),
# then d_theta widths at theta = 0.99 and the per-model summary (sigma_99, ...).
#   usage: bash scripts/pca_scan.sh <hf model name> <scan name> <ffn intermediate size> [extra lidf.pca flags]
#   e.g.   bash scripts/pca_scan.sh Qwen/Qwen2.5-3B pca_qwen25_3b 11008
#          bash scripts/pca_scan.sh google/gemma-3-4b-pt pca_gemma3_4b 10240 --dtype bfloat16
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"  # lidf package
DATA_ROOT="${DATA_ROOT:-<DATA_ROOT>}"; PCA_OUTPUT_ROOT="${PCA_OUTPUT_ROOT:-<PCA_OUTPUT_ROOT>}"
MODEL="${1:?model}"; NAME="${2:?scan name}"; INTER="${3:?intermediate size}"
OUT="${PCA_OUTPUT_ROOT}/${NAME}"
python3 -m lidf.pca --model_name "${MODEL}" --data_dir "${DATA_ROOT}/SlimPajama" \
    --output_dir "${OUT}" --num_tokens 100000 --d_ratios 0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9 \
    "${@:4}"
python3 -m lidf.dtheta_widths --pca_results "${OUT}/pca_results_100000.json" \
    --intermediate "${INTER}" --theta 0.99
