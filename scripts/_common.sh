# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
# Shared steps for scripts/<teacher>.sh (sourced, not executed).
# Required from the caller: TEACHER CONFIG_MODULE ALLOC RUN_DIR and the TRAIN_ARGS array.
# Paths: export DATA_ROOT / OUTPUT_ROOT (default: the README placeholders).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"  # lidf and configs packages
DATA_ROOT="${DATA_ROOT:-<DATA_ROOT>}"
OUTPUT_ROOT="${OUTPUT_ROOT:-<OUTPUT_ROOT>}"
DATA_DIR="${DATA_ROOT}/SlimPajama"
NPROC="${NPROC:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-offline}"  # lidf.train logs to W&B unless --no_wandb
EVAL_TASKS="mmlu,arc_challenge,hellaswag,winogrande,piqa"

dims_of() {  # dims_of <config module> <allocation> -> comma-separated widths
    python3 -c "import importlib; print(','.join(map(str, importlib.import_module('$1').CONFIGS['$2'])))"
}

TRAIN_DIR="${RUN_DIR}/${ALLOC}"
INIT_DIR="${TRAIN_DIR}/init"

run_init() {
    [ -f "${INIT_DIR}/model.safetensors" ] && { echo "[init] exists: ${INIT_DIR}"; return 0; }
    python3 -m lidf.minitron_init \
        --teacher_name "${TEACHER}" --layer_dims "$(dims_of "${CONFIG_MODULE}" "${ALLOC}")" \
        --output_dir "${INIT_DIR}" --data_dir "${DATA_DIR}" \
        --num_batches 32 --batch_size 4 --device cuda:0
}

run_train() {
    torchrun --standalone --nproc_per_node="${NPROC}" -m lidf.train \
        --teacher_name "${TEACHER}" --student_dir "${INIT_DIR}" \
        --output_dir "${TRAIN_DIR}/train" --data_dir "${DATA_DIR}" \
        "${TRAIN_ARGS[@]}" --data_seed 42 \
        --epochs 1 --save_every 1000 --keep_ckpts 999 --log_every 10 \
        --run_name "$(basename "${RUN_DIR}")_${ALLOC}" --resume_from auto
}

run_eval() {  # run_eval <step dir name>...
    for STEP in "$@"; do
        local CKPT="${TRAIN_DIR}/train/${STEP}"
        [ "${STEP}" = "init" ] && CKPT="${INIT_DIR}"
        [ -f "${CKPT}/model.safetensors" ] || { echo "[eval] missing ${CKPT}"; continue; }
        accelerate launch --num_processes="${NPROC}" -m lidf.eval \
            --model_path "${CKPT}" --tokenizer "${TEACHER}" --tasks "${EVAL_TASKS}" \
            --output_path "${TRAIN_DIR}/eval/${STEP}" --batch_size auto --seed 0
    done
}
