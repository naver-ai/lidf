# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""LiDF Training: KD and from-scratch pretraining for adaptive-width student models.

Model-agnostic: works with Qwen2.5, Qwen3, LLaMA, and Gemma-3 students.
Supports KD mode (distillation from teacher) and pretrain mode (from-scratch LM loss).
Uses FSDP SHARD_GRAD_OP (ZeRO-2).

Usage (KD):
    torchrun --nproc_per_node=8 -m lidf.train \
        --teacher_name Qwen/Qwen3-8B \
        --student_dir /path/to/student_init \
        --output_dir /path/to/output \
        --data_dir <DATA_ROOT>/SlimPajama

Usage (pretrain, from scratch):
    torchrun --nproc_per_node=8 -m lidf.train \
        --mode pretrain \
        --model_config Qwen/Qwen3-4B \
        --layer_dims "2688,1664,..." \
        --output_dir /path/to/output \
        --data_dir <DATA_ROOT>/SlimPajama
"""

import argparse
import itertools
import math
import os
import time
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader

from lidf.models import detect_model_family, get_model_classes, retie_word_embeddings


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _data_seed(v: str):
    """Parse --data_seed: an integer, or 'none' to keep the sorted file order (no shuffling)."""
    return None if str(v).lower() == "none" else int(v)


def build_dataset(data_dir, tokenizer, max_seq_len=2048, rank=0, world_size=1, data_seed=None):
    import datasets
    import glob as glob_module

    data_path = str(Path(data_dir) / "data")
    all_files = sorted(glob_module.glob(os.path.join(data_path, "*.parquet")))
    if data_seed is not None:
        import random as _random
        _random.Random(data_seed).shuffle(all_files)
    rank_files = all_files[rank::world_size]

    ds = datasets.load_dataset("parquet", data_files=rank_files, split="train", streaming=True)
    if data_seed is not None:
        ds = ds.shuffle(seed=data_seed, buffer_size=1000)

    def tokenize_and_chunk(examples):
        tokens = tokenizer(
            examples["text"], truncation=False, add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]
        all_ids = []
        for ids in tokens:
            all_ids.extend(ids)
        chunks = []
        for i in range(0, len(all_ids) - max_seq_len + 1, max_seq_len):
            chunks.append(all_ids[i : i + max_seq_len])
        return {"input_ids": chunks}

    ds = ds.map(tokenize_and_chunk, batched=True, batch_size=256, remove_columns=ds.column_names)
    return ds


def estimate_tokens(data_dir: str, tokenizer) -> int:
    """Estimate the token count of <data_dir>/data/*.parquet.

    Text bytes come from the parquet metadata (exact); tokens per byte is averaged per file over the
    first 100 documents of 6 evenly spaced files. A pooled ratio, or tokens per document, would be
    dominated by the few files of very long documents.

    Args:
        data_dir: Directory with data/*.parquet (column "text").
        tokenizer: Tokenizer used for training.

    Returns:
        Estimated number of tokens.
    """
    import glob as glob_module
    import pyarrow.parquet as pq

    files = sorted(glob_module.glob(os.path.join(data_dir, "data", "*.parquet")))
    metas = [pq.ParquetFile(f).metadata for f in files]
    col = metas[0].schema.names.index("text")
    text_bytes = sum(m.row_group(g).column(col).total_uncompressed_size for m in metas for g in range(m.num_row_groups))
    ratios = []
    for i in sorted({int(len(files) * j / 6) for j in range(6)}):
        texts = next(pq.ParquetFile(files[i]).iter_batches(batch_size=100, columns=["text"]))["text"].to_pylist()
        n_tokens = sum(len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"])
        ratios.append(n_tokens / max(sum(len(t.encode()) for t in texts), 1))
    return int(text_bytes * sum(ratios) / len(ratios))


def collate_fn(batch):
    input_ids = torch.tensor([item["input_ids"] for item in batch], dtype=torch.long)
    return {"input_ids": input_ids}


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return current_step / max(1, warmup_steps)
        progress = (current_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
def _copy_models_dir(save_dir):
    import shutil
    script_dir = Path(__file__).resolve().parent
    models_dir = script_dir / "models"
    if models_dir.exists():
        shutil.copytree(str(models_dir), str(save_dir / "models"), dirs_exist_ok=True)


# Full (unsharded) state on CPU; only rank 0 receives it, the other ranks get {}.
FULL_STATE = StateDictOptions(full_state_dict=True, cpu_offload=True)


def save_fsdp_model(student_fsdp, student_config, save_dir, rank,
                    optimizer=None, scheduler=None, global_step=None, epoch=None):
    state_dict = get_model_state_dict(student_fsdp, options=FULL_STATE)
    if optimizer is not None:
        optim_state = get_optimizer_state_dict(student_fsdp, optimizer, options=FULL_STATE)
    else:
        optim_state = None

    if rank == 0:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        student_config.save_pretrained(save_dir)
        from safetensors.torch import save_file
        save_file(state_dict, str(save_dir / "model.safetensors"))
        if optim_state is not None:
            train_state = {
                "optimizer": optim_state,
                "scheduler": scheduler.state_dict() if scheduler else None,
                "global_step": global_step,
                "epoch": epoch,
            }
            torch.save(train_state, str(save_dir / "train_state.pt"))
        _copy_models_dir(save_dir)
        print(f"Checkpoint saved: {save_dir}")

    dist.barrier()


def save_ddp_model(student_ddp, student_config, save_dir, rank,
                   optimizer=None, scheduler=None, global_step=None, epoch=None):
    if rank == 0:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        student_config.save_pretrained(save_dir)
        from safetensors.torch import save_model
        save_model(student_ddp.module, str(save_dir / "model.safetensors"))
        if optimizer is not None:
            train_state = {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler else None,
                "global_step": global_step,
                "epoch": epoch,
            }
            torch.save(train_state, str(save_dir / "train_state.pt"))
        _copy_models_dir(save_dir)
        print(f"Checkpoint saved: {save_dir}")

    dist.barrier()


def _save_model(strategy, student_wrapped, student_config, save_dir, rank, **kwargs):
    if strategy == "fsdp":
        save_fsdp_model(student_wrapped, student_config, save_dir, rank, **kwargs)
    else:
        save_ddp_model(student_wrapped, student_config, save_dir, rank, **kwargs)


def find_latest_checkpoint(output_dir):
    """Find the latest stepN directory with train_state.pt in output_dir."""
    import re
    output_path = Path(output_dir)
    if not output_path.exists():
        return None
    step_dirs = []
    for d in output_path.iterdir():
        if d.is_dir():
            m = re.match(r"step(\d+)", d.name)
            if m and (d / "train_state.pt").exists():
                step_dirs.append((int(m.group(1)), d))
    if not step_dirs:
        return None
    step_dirs.sort(key=lambda x: x[0])
    return str(step_dirs[-1][1])


def cleanup_old_checkpoints(output_dir, keep=2):
    import re
    import shutil
    output_path = Path(output_dir)
    step_dirs = []
    for d in output_path.iterdir():
        if d.is_dir():
            m = re.match(r"step(\d+)", d.name)
            if m:
                step_dirs.append((int(m.group(1)), d))
    step_dirs.sort(key=lambda x: x[0])
    if len(step_dirs) > keep:
        for _, d in step_dirs[:-keep]:
            shutil.rmtree(d)
            print(f"Removed old checkpoint: {d}")


# ---------------------------------------------------------------------------
# Create student from scratch (pretrain mode)
# ---------------------------------------------------------------------------
def create_student_from_scratch(model_config_name, layer_dims, is_main=False):
    """Create a randomly initialized LiDF student model with the base model's full config."""
    classes = get_model_classes(model_config_name)
    config_class = classes["config_class"]
    model_class = classes["model_class"]

    # Take every field (RoPE parameters / scaling, model-specific fields, tie) from the base config,
    # as lidf.minitron_init does; only the per-layer FFN widths differ.
    lidf_config = config_class.from_pretrained(model_config_name)
    dims_list = [int(x) for x in layer_dims.split(",")]
    if len(dims_list) != lidf_config.num_hidden_layers:
        raise ValueError(f"layer_dims has {len(dims_list)} values but the model has "
                         f"{lidf_config.num_hidden_layers} layers")
    lidf_config.layer_intermediate_sizes = dims_list
    lidf_config.architectures = [model_class.__name__]

    if is_main:
        print(f"Creating student from scratch: {len(dims_list)} layers, dims sum={sum(dims_list)}")

    model = model_class(lidf_config)
    return model, lidf_config


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def train(args):
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    is_main = rank == 0
    if getattr(args, "data_seed", None) is not None:
        torch.manual_seed(args.data_seed * 1000 + rank)

    # Wandb
    if is_main and not args.no_wandb:
        import wandb
        from datetime import datetime
        wandb_dir = Path(args.output_dir) / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)
        os.environ["WANDB_DIR"] = str(wandb_dir)
        eff_batch = args.batch_size * args.grad_accum * world_size
        date_str = datetime.now().strftime("%m%d")
        run_name = args.run_name or f"b{eff_batch}_lr{args.lr:.0e}_{date_str}"
        wandb.init(project="lidf", name=run_name, config=vars(args))
        # Save run_id for eval to resume the same run
        run_id_file = Path(args.output_dir) / "wandb_run_id.txt"
        run_id_file.parent.mkdir(parents=True, exist_ok=True)
        run_id_file.write_text(wandb.run.id)

    is_pretrain = hasattr(args, 'mode') and args.mode == "pretrain"
    model_ref_name = args.model_config if is_pretrain else args.teacher_name

    if is_main:
        mode_str = "Pretrain (from scratch)" if is_pretrain else "KD (distillation)"
        print(f"{mode_str} | world_size={world_size} | strategy={args.strategy}")

    # Liger Kernel
    family = detect_model_family(model_ref_name)
    if family == "qwen3":
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3(rope=True, rms_norm=True, swiglu=True, cross_entropy=False)
    elif family == "llama":
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        apply_liger_kernel_to_llama(rope=True, rms_norm=True, swiglu=True, cross_entropy=False)
    elif family == "gemma3":
        from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_gemma3_text
        apply_liger_kernel_to_gemma3_text(rope=True, rms_norm=True, geglu=False,
                                          cross_entropy=False, fused_linear_cross_entropy=False)
    # qwen2: no global patch (it would also patch the native HF Qwen2 teacher); the student
    # instance is patched after loading (apply_liger_to_qwen2 below).
    if is_main and family != "qwen2":
        print(f"Liger Kernel applied for {family}")

    fused_kl_loss = None
    fused_ce_loss = None
    teacher = None
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if is_pretrain or args.kd_alpha < 1.0:
        from liger_kernel.transformers.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyLoss
        fused_ce_loss = LigerFusedLinearCrossEntropyLoss()

    if not is_pretrain:
        from liger_kernel.transformers import LigerFusedLinearJSD
        fused_kl_loss = LigerFusedLinearJSD(jsd_beta=0.0, temperature=args.temperature)

        # Load teacher
        if is_main:
            print(f"Loading teacher: {args.teacher_name}")
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_name, dtype=torch.bfloat16, device_map=device
        ).eval()
        for p in teacher.parameters():
            p.requires_grad = False

    # Auto-resume: find latest checkpoint
    resume_path = args.resume_from
    if resume_path == "auto":
        resume_path = find_latest_checkpoint(args.output_dir)
        if resume_path and is_main:
            print(f"Auto-resume: found {resume_path}")
        elif is_main:
            print("Auto-resume: no checkpoint found, starting from scratch")

    # Load student
    classes = get_model_classes(model_ref_name)
    model_class = classes["model_class"]
    layer_class = classes["layer_class"]

    if resume_path:
        student_dir = resume_path
        if is_main:
            print(f"Loading student from checkpoint: {student_dir}")
        student = model_class.from_pretrained(student_dir, dtype=torch.bfloat16)
        student_config = student.config
    elif is_pretrain and args.student_dir:
        # pretrain mode with pre-initialized weights (e.g. a lidf.minitron_init student)
        if is_main:
            print(f"Loading pretrain student from: {args.student_dir}")
        student = model_class.from_pretrained(args.student_dir, dtype=torch.bfloat16)
        student_config = student.config
    elif is_pretrain:
        if is_main:
            print(f"Creating student from scratch (config: {args.model_config})")
        student, student_config = create_student_from_scratch(
            args.model_config, args.layer_dims, is_main=is_main
        )
        student = student.to(torch.bfloat16)
    else:
        student_dir = args.student_dir
        if is_main:
            print(f"Loading student: {student_dir}")
        student = model_class.from_pretrained(student_dir, dtype=torch.bfloat16)
        student_config = student.config
    retie_word_embeddings(student)  # any branch may load a training checkpoint (embed_tokens + lm_head)

    if family == "qwen2":
        from lidf.models.lidf_qwen2 import apply_liger_to_qwen2
        apply_liger_to_qwen2(student)
        if is_main:
            print("Liger Kernel applied for qwen2 (student only, teacher unpatched)")

    student.train()
    student._return_hidden_states = True  # always: avoids materializing full logits tensor

    for p in student.parameters():
        p.requires_grad = True

    student.gradient_checkpointing_enable()
    if is_main:
        print("Gradient checkpointing ON")

    trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    total = sum(p.numel() for p in student.parameters())
    if is_main:
        print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    # Wrap model (DDP or FSDP)
    if args.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP
        student.to(device)
        student_wrapped = DDP(student, device_ids=[rank])
        if is_main:
            print("DDP: each rank holds full model")
    else:
        auto_wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_class})
        mp_policy = MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16,
        )
        student_wrapped = FSDP(
            student, sharding_strategy=ShardingStrategy.SHARD_GRAD_OP,
            auto_wrap_policy=auto_wrap, mixed_precision=mp_policy,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            device_id=rank, use_orig_params=True,
        )
        if is_main:
            print("FSDP: SHARD_GRAD_OP (ZeRO-2)")

    # Optimizer
    optimizer = torch.optim.AdamW(
        [p for p in student_wrapped.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95),
    )

    # Data
    tokenizer = AutoTokenizer.from_pretrained(model_ref_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if is_main:
        print("Loading data...")
    ds = build_dataset(args.data_dir, tokenizer, args.max_seq_len, rank=rank, world_size=world_size, data_seed=args.data_seed)

    # Total steps: --max_steps, else epochs x an estimate of the data size
    if args.max_steps > 0:
        total_steps = args.max_steps
    else:
        est_tokens = estimate_tokens(args.data_dir, tokenizer)
        steps_per_epoch = (est_tokens // args.max_seq_len // world_size) // (args.batch_size * args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        if is_main:
            print(f"Data: ~{est_tokens / 1e9:.1f}B tokens (estimate), steps/epoch: {steps_per_epoch}")
    scheduler_total = args.scheduler_steps if args.scheduler_steps > 0 else total_steps
    if is_main:
        print(f"Total steps: {total_steps}")

    scheduler = get_cosine_schedule_with_warmup(optimizer, args.warmup, scheduler_total,
                                                min_lr_ratio=args.min_lr_ratio)
    if is_main:
        print(f"Cosine scheduler: warmup={args.warmup}, total={scheduler_total}, "
              f"min_lr_ratio={args.min_lr_ratio}")

    # Resume optimizer/scheduler state
    global_step = 0
    start_epoch = 0
    skip_batches = 0
    if resume_path:
        train_state_path = Path(resume_path) / "train_state.pt"
        if train_state_path.exists():
            train_state = torch.load(str(train_state_path), map_location="cpu", weights_only=False)
            global_step = train_state["global_step"]
            start_epoch = train_state["epoch"]
            if not args.reset_optim:
                try:
                    if args.strategy == "fsdp":
                        set_optimizer_state_dict(student_wrapped, optimizer, optim_state_dict=train_state["optimizer"],
                                                 options=FULL_STATE)
                    else:
                        optimizer.load_state_dict(train_state["optimizer"])
                    if train_state["scheduler"]:
                        scheduler.load_state_dict(train_state["scheduler"])
                    # Override weight_decay from CLI (param_groups get clobbered by load_state_dict)
                    for pg in optimizer.param_groups:
                        if pg.get("weight_decay") != args.weight_decay:
                            if is_main:
                                print(f"Weight decay override: {pg['weight_decay']} -> {args.weight_decay}")
                            pg["weight_decay"] = args.weight_decay
                    if is_main:
                        print(f"Resumed optimizer/scheduler state from step {global_step}")
                except Exception as e:
                    if is_main:
                        print(f"[WARN] Failed to load optimizer state ({e}), resetting optimizer. Model weights preserved.")
            else:
                if is_main:
                    print(f"--reset_optim: skipping optimizer/scheduler state load")
            if is_main:
                print(f"Resumed from step {global_step}, epoch {start_epoch}")
            # Continue the uninterrupted stream: drop the micro-batches already consumed
            # (global_step x grad_accum) from the DataLoader. Valid only inside the first (only) epoch.
            if args.epochs != 1 and global_step > 0:
                raise ValueError("resume restores the data position only for --epochs 1 "
                                 f"(got --epochs {args.epochs})")
            skip_batches = global_step * args.grad_accum
            if is_main and skip_batches:
                print(f"Dataset: skipping {skip_batches:,} micro-batches "
                      f"(step {global_step} × grad_accum {args.grad_accum}, batch {args.batch_size})")

    if is_main:
        print(f"Starting training: {args.epochs} epochs, LR={args.lr}")

    train_t0 = time.time()
    resumed_step = global_step  # for correct ETA on resume
    for epoch in range(start_epoch, args.epochs):
        dl = DataLoader(ds, batch_size=args.batch_size, collate_fn=collate_fn,
                        num_workers=8, prefetch_factor=4)
        optimizer.zero_grad()

        skip = skip_batches if epoch == start_epoch else 0
        for batch_idx, batch in enumerate(itertools.islice(dl, skip, None), start=skip):
            input_ids = batch["input_ids"].to(device)

            if is_pretrain:
                # --- Pretrain mode: Liger fused linear cross-entropy (no logit materialization) ---
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    outputs = student_wrapped(input_ids=input_ids)
                    hidden = outputs.logits  # hidden states (B, S, H) via _return_hidden_states
                B, S, H = hidden.shape
                shift_hidden = hidden[:, :-1, :].contiguous()   # (B, S-1, H)
                shift_labels = input_ids[:, 1:].contiguous()     # (B, S-1)
                loss = fused_ce_loss(
                    student_wrapped.module.lm_head.weight,
                    shift_hidden.view(-1, H),
                    shift_labels.view(-1),
                )
                del hidden, shift_hidden
            else:
                # --- KD mode: forward KL divergence ---
                with torch.no_grad():
                    t_hidden = teacher.model(input_ids=input_ids).last_hidden_state.detach()

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_out = student_wrapped(input_ids=input_ids)
                    s_hidden = s_out.logits
                    del s_out

                B, S, H = s_hidden.shape
                loss_kl = fused_kl_loss(
                    s_hidden.reshape(B * S, H),
                    student_wrapped.module.lm_head.weight,
                    t_hidden.reshape(B * S, t_hidden.shape[-1]),
                    teacher.lm_head.weight,
                    None,
                )
                del t_hidden

                if args.kd_alpha < 1.0:
                    shift_hidden = s_hidden[:, :-1, :].contiguous()
                    shift_labels = input_ids[:, 1:].contiguous()
                    loss_ce = fused_ce_loss(
                        student_wrapped.module.lm_head.weight,
                        shift_hidden.view(-1, H),
                        shift_labels.view(-1),
                    )
                    loss = args.kd_alpha * loss_kl + (1.0 - args.kd_alpha) * loss_ce
                    del shift_hidden
                else:
                    loss = loss_kl

            loss = loss / args.grad_accum
            loss.backward()

            if (batch_idx + 1) % args.grad_accum == 0:
                if args.strategy == "fsdp":
                    student_wrapped.clip_grad_norm_(args.grad_clip)
                else:
                    torch.nn.utils.clip_grad_norm_(student_wrapped.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if is_main and global_step % args.log_every == 0:
                    lr_now = optimizer.param_groups[0]["lr"]
                    elapsed = time.time() - train_t0
                    steps_since_resume = global_step - resumed_step
                    sps = steps_since_resume / elapsed if elapsed > 0 else 0
                    eta_h = (total_steps - global_step) / sps / 3600 if sps > 0 else 0
                    print(f"[Step {global_step}/{total_steps}] "
                          f"loss={loss.item() * args.grad_accum:.4f} "
                          f"lr={lr_now:.2e} | {sps:.2f} it/s ETA {eta_h:.1f}h")
                    if not args.no_wandb:
                        import wandb
                        wandb.log({"loss": loss.item() * args.grad_accum, "lr": lr_now,
                                   "step": global_step}, step=global_step)

                if global_step % args.save_every == 0:
                    ckpt_dir = Path(args.output_dir) / f"step{global_step}"
                    _save_model(args.strategy, student_wrapped, student_config, ckpt_dir, rank,
                                optimizer=optimizer, scheduler=scheduler,
                                global_step=global_step, epoch=epoch)
                    if is_main:
                        cleanup_old_checkpoints(args.output_dir, keep=args.keep_ckpts)

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        # End of epoch
        epoch_dir = Path(args.output_dir) / f"epoch{epoch}"
        _save_model(args.strategy, student_wrapped, student_config, epoch_dir, rank,
                    optimizer=optimizer, scheduler=scheduler,
                    global_step=global_step, epoch=epoch + 1)

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    # Final
    final_dir = Path(args.output_dir) / "final"
    _save_model(args.strategy, student_wrapped, student_config, final_dir, rank)
    if is_main:
        print(f"\nTraining complete. Final model: {final_dir}")
        if not args.no_wandb:
            import wandb
            wandb.finish()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="kd", choices=["pretrain", "kd"],
                        help="Training mode: 'pretrain' for from-scratch LM, 'kd' for distillation")
    parser.add_argument("--teacher_name", type=str, default=None)
    parser.add_argument("--student_dir", type=str, default=None)
    parser.add_argument("--model_config", type=str, default=None,
                        help="Base model name for config (pretrain mode)")
    parser.add_argument("--layer_dims", type=str, default=None,
                        help="Comma-separated per-layer FFN widths (pretrain mode)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="<DATA_ROOT>/SlimPajama")
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--keep_ckpts", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many steps (0=run full epochs)")
    parser.add_argument("--scheduler_steps", type=int, default=0, help="Total steps for cosine scheduler (0=use max_steps or epoch-based)")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--min_lr_ratio", type=float, default=0.01, help="Min LR as ratio of peak LR (default: 0.01)")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine"],
                        help="LR scheduler: linear warmup + cosine decay to min_lr_ratio "
                             "(min_lr_ratio 1.0 = constant after warmup)")
    parser.add_argument("--data_seed", type=_data_seed, default=42,
                        help="Shuffle training data order with this seed (default 42); "
                             "'none' keeps the sorted file order")
    parser.add_argument("--resume_from", type=str, default=None)
    parser.add_argument("--reset_optim", action="store_true", help="Resume model weights only, reset optimizer/scheduler state")
    parser.add_argument("--strategy", type=str, default="fsdp", choices=["fsdp", "ddp"],
                        help="Distributed training strategy: fsdp (ZeRO-2, default) or ddp")
    parser.add_argument("--kd_alpha", type=float, default=1.0,
                        help="KD loss weight (1.0=pure KD, 0.5=half KD+half LM, 0.0=LM only). KD mode only.")
    args = parser.parse_args()

    # Validate args
    if args.mode == "kd":
        if not args.teacher_name:
            parser.error("--teacher_name required for KD mode")
        if not args.student_dir and not args.resume_from:
            parser.error("--student_dir required for KD mode (or --resume_from)")
    elif args.mode == "pretrain":
        if not args.model_config:
            parser.error("--model_config required for pretrain mode")
        if not args.layer_dims and not args.resume_from and not args.student_dir:
            parser.error("--layer_dims required for pretrain mode (or --resume_from / --student_dir)")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
