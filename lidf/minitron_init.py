# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Minitron-style importance-based FFN pruning for LiDF student initialization.

Model-agnostic: works with any supported teacher (Qwen2.5, Qwen3, LLaMA, Gemma-3) with a gated MLP.

1. Run teacher on calibration data
2. Measure per-neuron activation magnitude (intermediate dim)
3. Select top-N neurons per layer (N = target width)
4. Copy selected rows/columns from gate/up/down_proj
5. Copy attention + embedding + layernorm from teacher as-is

Usage:
    python -m lidf.minitron_init \
        --teacher_name Qwen/Qwen3-8B \
        --layer_dims 6144,3072,3072,3072,6144,6144,9216,... \
        --output_dir /path/to/student_init \
        --data_dir <DATA_ROOT>/SlimPajama
"""

import argparse
import os
from pathlib import Path

import torch

from lidf.models import get_model_classes


def build_student(teacher, teacher_name, layer_dims, top_indices, device):
    """Build the adaptive-width student and copy every parameter from the teacher (Minitron rule).

    Args:
        teacher: Loaded teacher CausalLM (bf16, on ``device``).
        teacher_name: HF name or path; its config picks the LiDF class and base config.
        layer_dims: Per-layer FFN widths.
        top_indices: {layer: sorted LongTensor of kept FFN neuron ids}.
        device: Device the student is built on.

    Returns:
        Student model (bf16, on ``device``, eval mode).
    """
    print("Creating student model...")
    classes = get_model_classes(teacher_name)
    config_class = classes["config_class"]
    model_class = classes["model_class"]

    student_config = config_class.from_pretrained(teacher_name)
    student_config.layer_intermediate_sizes = list(layer_dims)  # tie_word_embeddings etc. follow the teacher
    print(f"  class: {model_class.__name__}, tie_word_embeddings: {student_config.tie_word_embeddings}")

    # Build in bf16 directly on the device; every parameter is overwritten from the teacher below.
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device):
            student = model_class(student_config)
    finally:
        torch.set_default_dtype(prev_dtype)

    print("Copying weights...")
    student_params = dict(student.named_parameters())
    covered = set()

    # 1. Non-FFN: direct copy (incl. q/k/v biases). A teacher tensor with no match means a wrong class.
    skipped = []
    for name, param in teacher.named_parameters():
        if "mlp" in name:
            continue
        sp = student_params.get(name)
        if sp is not None and sp.shape == param.shape:
            sp.data.copy_(param.data)
            covered.add(name)
        else:
            skipped.append(name)
    print(f"  Non-FFN copied: {len(covered)}, skipped: {len(skipped)}")
    assert not skipped, f"teacher params not copied: {len(skipped)} e.g. {skipped[:6]}"

    # 2. FFN: importance-based pruning
    for i in range(len(layer_dims)):
        idx = top_indices[i].to(device)
        t_mlp = teacher.model.layers[i].mlp
        s_mlp = student.model.layers[i].mlp
        s_mlp.gate_proj.weight.data.copy_(t_mlp.gate_proj.weight.data[idx, :])
        s_mlp.up_proj.weight.data.copy_(t_mlp.up_proj.weight.data[idx, :])
        s_mlp.down_proj.weight.data.copy_(t_mlp.down_proj.weight.data[:, idx])
        covered.update(f"model.layers.{i}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj"))
    print(f"  FFN pruned: {len(layer_dims)} layers")

    uncovered = sorted(set(student_params) - covered)
    assert not uncovered, f"student params left at random init: {uncovered[:6]}"
    return student.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_name", type=str, required=True,
                        help="HF model name (e.g. Qwen/Qwen3-8B, meta-llama/Meta-Llama-3-8B)")
    parser.add_argument("--layer_dims", type=str, required=True,
                        help="Comma-separated per-layer FFN intermediate sizes")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="<DATA_ROOT>/SlimPajama")
    parser.add_argument("--num_batches", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    layer_dims = [int(x) for x in args.layer_dims.split(",")]
    device = torch.device(args.device)

    # --- Load teacher ---
    print(f"Loading teacher: {args.teacher_name}")
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_name, dtype=torch.bfloat16, device_map=device
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.teacher_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    teacher_config = AutoConfig.from_pretrained(args.teacher_name)
    num_layers = teacher_config.num_hidden_layers
    intermediate_size = teacher_config.intermediate_size

    assert len(layer_dims) == num_layers, \
        f"layer_dims has {len(layer_dims)} values but model has {num_layers} layers"

    # --- Register hooks to capture FFN activations ---
    activation_sum = {i: torch.zeros(intermediate_size, dtype=torch.float32) for i in range(num_layers)}
    activation_count = {i: 0 for i in range(num_layers)}
    hooks = []

    def make_hook(layer_idx):
        def hook_fn(module, args_tuple, output):
            act = args_tuple[0].detach().float().cpu()  # [B, T, D]
            activation_sum[layer_idx] += act.abs().sum(dim=(0, 1))
            activation_count[layer_idx] += act.shape[0] * act.shape[1]
        return hook_fn

    for i in range(num_layers):
        h = teacher.model.layers[i].mlp.down_proj.register_forward_hook(make_hook(i))
        hooks.append(h)

    # --- Calibration pass ---
    print(f"Calibration ({args.num_batches} batches, bs={args.batch_size})...")
    import datasets
    import glob as glob_module

    data_path = str(Path(args.data_dir) / "data")
    all_files = sorted(glob_module.glob(os.path.join(data_path, "*.parquet")))[:3]
    ds = datasets.load_dataset("parquet", data_files=all_files, split="train", streaming=True)

    batch_texts = []
    batches_done = 0

    with torch.no_grad():
        for example in ds:
            text = example.get("text", "")
            if not text or len(text) < 100:
                continue
            batch_texts.append(text)

            if len(batch_texts) >= args.batch_size:
                tokens = tokenizer(
                    batch_texts, truncation=True, max_length=args.max_seq_len,
                    padding=True, return_tensors="pt",
                ).to(device)
                teacher(**tokens)
                batch_texts = []
                batches_done += 1
                if batches_done % 8 == 0:
                    print(f"  Batch {batches_done}/{args.num_batches}")
                if batches_done >= args.num_batches:
                    break

    for h in hooks:
        h.remove()

    # --- Compute importance scores ---
    print("Computing neuron importance (mean |activation|)...")
    importance = {}
    for i in range(num_layers):
        importance[i] = activation_sum[i] / max(activation_count[i], 1)

    # --- Select top-N neurons per layer ---
    print("Selecting top neurons per layer...")
    top_indices = {}
    for i in range(num_layers):
        target_width = layer_dims[i]
        _, indices = torch.topk(importance[i], target_width)
        top_indices[i] = indices.sort().values
        print(f"  Layer {i}: {intermediate_size} -> {target_width} "
              f"({target_width / intermediate_size * 100:.1f}%)")

    # --- Create student model + copy weights ---
    student = build_student(teacher, args.teacher_name, layer_dims, top_indices, device)

    # --- Save ---
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(str(output_dir))

    # Copy model files for self-contained checkpoint
    import shutil
    models_dir = Path(__file__).resolve().parent / "models"
    dst_models = output_dir / "models"
    if models_dir.exists():
        shutil.copytree(str(models_dir), str(dst_models), dirs_exist_ok=True)

    torch.save({
        "importance": {i: importance[i].cpu() for i in range(num_layers)},
        "top_indices": {i: top_indices[i].cpu() for i in range(num_layers)},
    }, str(output_dir / "pruning_info.pt"))

    total_params = sum(p.numel() for p in student.parameters())
    print(f"\nDone! Saved to {output_dir}")
    print(f"Total params: {total_params / 1e9:.2f}B")
    print(f"Teacher intermediate: {intermediate_size}")
    print(f"Student intermediate range: {min(layer_dims)} ~ {max(layer_dims)}")


if __name__ == "__main__":
    main()
