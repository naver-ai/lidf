# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""PCA Analysis on FFN Activations.

Model-agnostic: auto-detects architecture from model name.
Measures per-layer intrinsic dimensionality via PCA cosine similarity.

Usage:
    # Single GPU, all layers
    python -m lidf.pca --model_name Qwen/Qwen3-8B --output_dir /path/to/output

    # Multi-GPU parallel (split layers)
    CUDA_VISIBLE_DEVICES=0 python -m lidf.pca --model_name Qwen/Qwen3-8B \
        --output_dir /path/to/output --gpu 0 --start_layer 0 --end_layer 9 &
    CUDA_VISIBLE_DEVICES=1 python -m lidf.pca --model_name Qwen/Qwen3-8B \
        --output_dir /path/to/output --gpu 0 --start_layer 9 --end_layer 18 &
"""

import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path

import torch
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


def load_slimpajama_tokens(data_dir, tokenizer, max_seq_len, num_tokens):
    input_ids_list = []
    total_tokens = 0
    data_path = Path(data_dir) / "data"
    parquet_files = sorted(data_path.glob("*.parquet"))

    for pf in parquet_files:
        if total_tokens >= num_tokens:
            break
        table = pq.read_table(str(pf), columns=["text"])
        for i in range(table.num_rows):
            if total_tokens >= num_tokens:
                break
            text = table.column("text")[i].as_py()
            tokens = tokenizer(text, truncation=True, max_length=max_seq_len, return_tensors="pt")["input_ids"].squeeze(0)
            if tokens.numel() < 4:
                continue
            input_ids_list.append(tokens)
            total_tokens += tokens.numel()

    print(f"  Loaded {len(input_ids_list)} sequences, {total_tokens:,} tokens", flush=True)
    return input_ids_list


def _get_layers(model):
    """Find the transformer layer list, handling nested multimodal configs."""
    for path in ["model.layers", "model.model.layers",
                 "model.language_model.layers", "language_model.model.layers",
                 "model.model.language_model.layers",
                 "gpt_neox.layers",
                 "transformer.h"]:  # BLOOM (BloomModel.transformer.h), GPT-2 style
        try:
            obj = model
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("Could not locate transformer layers in model")


def _get_down_proj(layer):
    """Find the down-projection module (FFN intermediate → hidden), architecture-agnostic."""
    for name in ["down_proj", "dense_4h_to_h", "fc_out", "c_proj"]:
        if hasattr(layer.mlp, name):
            return getattr(layer.mlp, name)
    raise AttributeError(f"Could not locate down_proj in {layer.mlp.__class__.__name__}")


def _get_gated_mlp_proj(layer: torch.nn.Module, name: str) -> torch.nn.Module:
    """Return a projection from a gated MLP.

    Args:
        layer: Transformer layer containing an ``mlp`` module.
        name: Projection name, either ``gate_proj`` or ``up_proj``.

    Returns:
        The requested projection module.

    Raises:
        AttributeError: If the layer does not expose the requested projection.
    """
    if not hasattr(layer.mlp, name):
        raise AttributeError(
            f"Activation site requires {name}, but {layer.mlp.__class__.__name__} does not expose it"
        )
    return getattr(layer.mlp, name)


def collect_single_layer_activations(
    model: torch.nn.Module,
    input_ids_list: list[torch.Tensor],
    layer_idx: int,
    device: torch.device,
    batch_size: int = 4,
    activation_site: str = "down_in",
) -> torch.Tensor:
    activations = []
    current_mask = None
    layer = _get_layers(model)[layer_idx]

    def capture_input(
        module: torch.nn.Module,
        args_tuple: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        return args_tuple[0]

    def capture_output(
        module: torch.nn.Module,
        args_tuple: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        return output

    def capture_down_output(
        module: torch.nn.Module,
        args_tuple: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        if module.bias is not None:
            return output - module.bias
        return output

    def capture_gate_output(
        module: torch.nn.Module,
        args_tuple: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        return layer.mlp.act_fn(output)

    if activation_site == "down_in":
        hook_module = _get_down_proj(layer)
        capture_fn = capture_input
    elif activation_site == "down_out":
        hook_module = _get_down_proj(layer)
        capture_fn = capture_down_output
    elif activation_site == "gate_pre":
        hook_module = _get_gated_mlp_proj(layer, "gate_proj")
        capture_fn = capture_output
    elif activation_site == "gate_post":
        hook_module = _get_gated_mlp_proj(layer, "gate_proj")
        capture_fn = capture_gate_output
    elif activation_site == "up_out":
        hook_module = _get_gated_mlp_proj(layer, "up_proj")
        capture_fn = capture_output
    else:
        raise ValueError(f"Unsupported activation site: {activation_site}")

    def hook_fn(
        module: torch.nn.Module,
        args_tuple: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        captured = capture_fn(module, args_tuple, output)
        act = captured.detach().float()
        flat_act = act.reshape(-1, act.shape[-1])
        flat_mask = current_mask.reshape(-1).to(act.device)
        activations.append(flat_act[flat_mask == 1].cpu())

    handle = hook_module.register_forward_hook(hook_fn)

    for i in range(0, len(input_ids_list), batch_size):
        batch = input_ids_list[i:i+batch_size]
        max_len = max(x.size(0) for x in batch)
        padded = torch.zeros(len(batch), max_len, dtype=torch.long)
        attn_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
        for j, x in enumerate(batch):
            padded[j, :x.size(0)] = x
            attn_mask[j, :x.size(0)] = 1
        padded = padded.to(device)
        attn_mask = attn_mask.to(device)
        current_mask = attn_mask.cpu()
        with torch.no_grad():
            model(input_ids=padded, attention_mask=attn_mask)

    handle.remove()
    return torch.cat(activations, dim=0)


def run_pca(activations, d_small_list, device=None):
    if device is not None:
        activations = activations.to(device)

    # Filter NaN/Inf rows (can appear in fp16 forward at large models)
    finite_mask = torch.isfinite(activations).all(dim=-1)
    n_bad = (~finite_mask).sum().item()
    if n_bad > 0:
        print(f"      [warn] dropping {n_bad}/{activations.shape[0]} non-finite rows", flush=True)
        activations = activations[finite_mask]

    N, D = activations.shape
    mean = activations.mean(dim=0)
    X = activations - mean

    # Use eigendecomposition of covariance (D×D) instead of SVD on X (N×D).
    # eigh on symmetric PSD matrix is more stable than SVD, handles numerical edge cases
    # better, and is faster when D << N.
    t0 = time.time()
    C = (X.T @ X) / max(N - 1, 1)  # D×D covariance
    try:
        eigvals, eigvecs = torch.linalg.eigh(C)
    except (torch._C._LinAlgError, RuntimeError) as e:
        print(f"      [warn] GPU eigh failed ({str(e)[:80]}), falling back to CPU eigh", flush=True)
        C_cpu = C.cpu().double()  # double for stability
        eigvals_cpu, eigvecs_cpu = torch.linalg.eigh(C_cpu)
        eigvals = eigvals_cpu.to(X.device).float()
        eigvecs = eigvecs_cpu.to(X.device).float()
    # eigh returns ascending; flip for descending (largest variance first)
    eigvals = eigvals.flip(0).clamp_min(0)
    eigvecs = eigvecs.flip(1)
    print(f"      eigh [{D},{D}] on {X.device} in {time.time()-t0:.1f}s", flush=True)
    del C

    total_var = eigvals.sum().item()
    # Scalar summaries of the spectrum
    ev_sum = max(total_var, 1e-12)
    ev_sq_sum = (eigvals ** 2).sum().item()
    participation_ratio = (ev_sum ** 2) / max(ev_sq_sum, 1e-24)
    stable_rank = ev_sum / max(eigvals.max().item(), 1e-24)
    probs = eigvals / ev_sum
    log_probs = torch.log(probs.clamp_min(1e-24))
    entropy = -(probs * log_probs).sum().item()
    import math
    entropy_rank = math.exp(entropy)
    # Chunked reconstruction to keep peak memory low (important for large D models).
    # Peak per-chunk memory ~= 2 * chunk * D * 4 bytes (X_chunk + recon_chunk).
    chunk_rows = max(1024, min(N, 16384))
    results = {}
    for d in d_small_list:
        V_d = eigvecs[:, :d]  # D×d
        VdT = V_d.T.contiguous()
        cs_parts = []
        for i in range(0, N, chunk_rows):
            X_i = X[i:i+chunk_rows]
            act_i = activations[i:i+chunk_rows]
            recon_i = (X_i @ V_d) @ VdT + mean
            cs_i = torch.nn.functional.cosine_similarity(act_i, recon_i, dim=-1)
            cs_parts.append(cs_i)
            del X_i, act_i, recon_i
        cos_sim = torch.cat(cs_parts)
        del cs_parts
        explained_var = eigvals[:d].sum().item() / max(total_var, 1e-12)
        results[d] = {
            "cos_sim": cos_sim.mean().item(),
            "cos_sim_std": cos_sim.std().item(),
            "cos_sim_median": cos_sim.median().item(),
            "cos_sim_p5": cos_sim.quantile(0.05).item(),
            "cos_sim_p95": cos_sim.quantile(0.95).item(),
            "explained_var": explained_var,
        }
        print(f"      d={d}: CosSim={results[d]['cos_sim']:.4f}, ExpVar={explained_var:.4f}", flush=True)
        del V_d, VdT, cos_sim
        torch.cuda.empty_cache()

    meta = {
        "participation_ratio": participation_ratio,
        "stable_rank": stable_rank,
        "entropy_rank": entropy_rank,
        "total_var": total_var,
        "D": D,
        "N": N,
    }
    print(f"      scalars: PR={participation_ratio:.1f}, SR={stable_rank:.1f}, ER={entropy_rank:.1f}", flush=True)

    del X, activations, eigvals, eigvecs
    torch.cuda.empty_cache()
    return results, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="<DATA_ROOT>/SlimPajama")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_tokens", type=str, default="100000")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--revision", type=str, default=None,
                        help="HF model revision/branch/tag (e.g. stage1-step100000-tokens420B). Default: main.")
    parser.add_argument("--subfolder", type=str, default="",
                        help="HF subfolder within repo (e.g. hf_ckpt/100.66B for MAP-Neo decay/scalinglaw). Default: '' (root).")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Allow custom model/tokenizer code from HF hub (e.g. MAP-Neo's tokenization_neo.py).")
    parser.add_argument("--tokenizer_name", type=str, default=None,
                        help="Override repo for tokenizer (intermediate ckpt repos often lack tokenizer files; fall back to canonical main repo).")
    parser.add_argument("--d_small", type=str, default=None,
                        help="Comma-separated d values. Default: the paper grid, 10%%, 20%%, ..., 90%% "
                             "of the activation dimension.")
    parser.add_argument("--d_ratios", type=str, default=None,
                        help="Fractions of the measured activation dimension. Mutually exclusive with --d_small.")
    parser.add_argument(
        "--activation_site",
        type=str,
        default="down_in",
        choices=["down_in", "gate_pre", "gate_post", "up_out", "down_out"],
        help="MLP activation to measure. down_out is W_d h_l with any projection bias removed.",
    )
    parser.add_argument("--start_layer", type=int, default=0)
    parser.add_argument("--end_layer", type=int, default=-1)
    parser.add_argument("--device_map", type=str, default=None,
                        help="HF device_map (e.g. 'auto' for model parallel). Overrides --gpu for model placement.")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"],
                        help="Model dtype. Use bfloat16 for Gemma and other models that overflow in fp16.")
    args = parser.parse_args()
    model_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    token_counts = sorted([int(x) for x in args.num_tokens.split(",")])
    max_tokens = max(token_counts)

    config = AutoConfig.from_pretrained(
        args.model_name, cache_dir=args.cache_dir, revision=args.revision,
        subfolder=args.subfolder, trust_remote_code=args.trust_remote_code,
    )
    # Multimodal models (e.g. Gemma-3-4B+) nest text params under text_config.
    text_cfg = config.text_config if hasattr(config, "text_config") else config
    num_layers = text_cfg.num_hidden_layers
    # BLOOM/GPT-NeoX-style configs may not expose `intermediate_size` directly.
    # Fall back to ffn_hidden_size or the standard 4*hidden_size convention.
    intermediate_size = getattr(text_cfg, "intermediate_size", None)
    if intermediate_size is None:
        intermediate_size = (getattr(text_cfg, "ffn_hidden_size", None)
                             or 4 * getattr(text_cfg, "hidden_size",
                                            getattr(text_cfg, "n_embed", 0)))
    hidden_size = getattr(text_cfg, "hidden_size", getattr(text_cfg, "n_embed", 0))
    activation_dim = hidden_size if args.activation_site == "down_out" else intermediate_size

    if args.d_small and args.d_ratios:
        parser.error("--d_small and --d_ratios are mutually exclusive")
    if args.d_small:
        d_small_list = sorted([int(x) for x in args.d_small.split(",")])
    elif args.d_ratios:
        ratios = [float(x) for x in args.d_ratios.split(",")]
        if any(r <= 0 or r >= 1 for r in ratios):
            parser.error("--d_ratios values must be between 0 and 1")
        d_small_list = sorted(set(round(r * activation_dim / 128) * 128 for r in ratios))
    else:
        ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # paper grid (= pca_scan.sh --d_ratios)
        d_small_list = sorted(set(round(r * activation_dim / 128) * 128 for r in ratios))

    print(f"Model: {args.model_name}", flush=True)
    print(f"  layers={num_layers}, intermediate={intermediate_size}", flush=True)
    print(f"  activation_site={args.activation_site}, activation_dim={activation_dim}", flush=True)
    print(f"  d_small_list={d_small_list}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(f"cuda:{args.gpu}")
    start = args.start_layer
    end = args.end_layer if args.end_layer > 0 else num_layers
    suffix = f"_L{start}-{end}" if (start > 0 or end < num_layers) else ""

    all_results = {}
    all_meta = {}
    for nt in token_counts:
        result_file = out_dir / f"pca_results_{nt}{suffix}.json"
        meta_file = out_dir / f"pca_meta_{nt}{suffix}.json"
        if result_file.exists():
            all_results[nt] = json.load(open(result_file))
        else:
            all_results[nt] = {}
        if meta_file.exists():
            all_meta[nt] = json.load(open(meta_file))
        else:
            all_meta[nt] = {}

    print("Loading tokenizer...", flush=True)
    # Some intermediate-checkpoint repos (BLOOM-*-intermediate, MAP-Neo decay subfolders)
    # ship weights without tokenizer files. Use --tokenizer_name to point to the
    # canonical main repo, or auto-fallback by stripping known suffixes.
    def _autofallback(name):
        for suffix in ["-intermediate", "_decay", "_intermediate"]:
            if name.endswith(suffix):
                return name[:-len(suffix)]
        # MAP-Neo scalinglaw — tokenizer is in subfolder per ckpt; main repo not available.
        # Try shared "neo_7b" tokenizer for those.
        if "neo_scalinglaw" in name:
            return "m-a-p/neo_7b"
        return name

    tok_repo = args.tokenizer_name or args.model_name
    # Only forward revision/subfolder when tokenizer comes from same repo as model.
    if args.tokenizer_name is None:
        tok_revision = args.revision
        tok_subfolder = args.subfolder
    else:
        tok_revision = None
        tok_subfolder = ""
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tok_repo, cache_dir=args.cache_dir, revision=tok_revision,
            subfolder=tok_subfolder, trust_remote_code=args.trust_remote_code,
        )
    except (OSError, ValueError, EnvironmentError) as e:
        fb = _autofallback(args.model_name)
        if fb == tok_repo:
            raise
        print(f"  tokenizer load failed at {tok_repo} ({str(e)[:80]}), falling back to {fb}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(
            fb, cache_dir=args.cache_dir,
            trust_remote_code=args.trust_remote_code,
        )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading SlimPajama ({max_tokens:,} tokens)...", flush=True)
    input_ids_list = load_slimpajama_tokens(args.data_dir, tokenizer, args.max_seq_len, max_tokens)

    if args.device_map:
        print(f"Loading model with device_map={args.device_map}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=model_dtype, device_map=args.device_map,
            cache_dir=args.cache_dir, revision=args.revision,
            subfolder=args.subfolder, trust_remote_code=args.trust_remote_code,
        )
    else:
        print(f"Loading model on GPU {args.gpu}...", flush=True)
        direct_device_map = {"": device} if importlib.util.find_spec("accelerate") else None
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=model_dtype, device_map=direct_device_map,
            cache_dir=args.cache_dir, revision=args.revision,
            subfolder=args.subfolder, trust_remote_code=args.trust_remote_code,
        )
        if direct_device_map is None:
            model.to(device)
    model.eval()

    print(f"Processing layers [{start}, {end})", flush=True)
    for layer_idx in range(start, end):
        all_done = all(str(layer_idx) in all_results[nt] for nt in token_counts)
        if all_done:
            print(f"\n[SKIP] Layer {layer_idx}: all done", flush=True)
            continue

        print(f"\n{'='*50}\nLayer {layer_idx}/{num_layers-1}\n{'='*50}", flush=True)
        t0 = time.time()
        act = collect_single_layer_activations(
            model,
            input_ids_list,
            layer_idx,
            device,
            args.batch_size,
            args.activation_site,
        )
        print(f"  Collected {act.shape[0]:,} x {act.shape[1]} in {time.time()-t0:.1f}s", flush=True)

        for nt in token_counts:
            if str(layer_idx) in all_results[nt]:
                continue
            act_sub = act[:nt] if act.shape[0] > nt else act
            print(f"  [{nt:,} tokens] PCA:", flush=True)
            layer_results, layer_meta = run_pca(act_sub, d_small_list, device=device)
            layer_meta["activation_site"] = args.activation_site
            all_results[nt][str(layer_idx)] = {str(d): v for d, v in layer_results.items()}
            all_meta[nt][str(layer_idx)] = layer_meta

        del act
        gc.collect()

        for nt in token_counts:
            result_file = out_dir / f"pca_results_{nt}{suffix}.json"
            meta_file = out_dir / f"pca_meta_{nt}{suffix}.json"
            with open(result_file, "w") as f:
                json.dump(all_results[nt], f, indent=2)
            with open(meta_file, "w") as f:
                json.dump(all_meta[nt], f, indent=2)

    print("\n\nAll done!", flush=True)


if __name__ == "__main__":
    main()
