# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""LiDF Eval: Benchmark evaluation using lm_eval.

Usage:
    accelerate launch --num_processes=8 --main_process_port=29600 -m lidf.eval \
        --model_path /path/to/checkpoint \
        --tokenizer Qwen/Qwen3-8B \
        --tasks mmlu,arc_challenge,hellaswag,winogrande,piqa
"""

import argparse
import json
import os

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer", type=str, required=True)
    parser.add_argument("--tasks", type=str, default="mmlu,arc_challenge,hellaswag,winogrande,piqa")
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--mem_fraction", type=float, default=0.28)
    parser.add_argument("--batch_size", type=str, default="auto")
    parser.add_argument("--wandb_project", type=str, default=None, help="W&B project for eval logging")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name prefix")
    parser.add_argument("--wandb_run_id", type=str, default=None, help="W&B run ID to resume logging")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for lm_eval")
    parser.add_argument("--apply_chat_template", action="store_true", help="Apply chat template (for SFT/instruct models)")
    parser.add_argument("--num_fewshot", type=int, default=None, help="Number of few-shot examples (None=task default, 0=zero-shot)")
    parser.add_argument("--log_samples", action="store_true", help="Save per-sample inputs/outputs to samples.jsonl")
    parser.add_argument("--system_instruction", type=str, default=None, help="System instruction prepended to all prompts")
    parser.add_argument("--gen_kwargs", type=str, default=None, help="Comma-separated gen kwargs override (e.g., 'max_gen_toks=1024,do_sample=False')")
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, local_rank)

    import lidf.models  # noqa: F401  (registers the LiDF classes with AutoConfig / AutoModelForCausalLM)

    import lm_eval

    model_args = (
        f"pretrained={args.model_path},"
        f"tokenizer={args.tokenizer},"
        f"dtype=bfloat16"
    )
    tasks = [t.strip() for t in args.tasks.split(",")]

    eval_kwargs = dict(
        model="hf", model_args=model_args, tasks=tasks,
        num_fewshot=args.num_fewshot, batch_size=args.batch_size,
        apply_chat_template=args.apply_chat_template,
        system_instruction=args.system_instruction,
        random_seed=args.seed, numpy_random_seed=args.seed, torch_random_seed=args.seed,
        log_samples=args.log_samples,
    )
    if args.gen_kwargs:
        eval_kwargs["gen_kwargs"] = args.gen_kwargs
    results = lm_eval.simple_evaluate(**eval_kwargs)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        metrics = {}
        for task_name, task_result in results.get("results", {}).items():
            m = {}
            for key in ["acc,none", "acc_norm,none",
                        "exact_match,strict-match", "exact_match,flexible-extract",
                        "exact_match,remove_whitespace", "exact_match,none",
                        "exact_match,default"]:
                if key in task_result:
                    short = key.split(",")[0]  # acc / acc_norm / exact_match
                    m[short] = task_result[key]
            if m:
                metrics[task_name] = m

        os.makedirs(args.output_path, exist_ok=True)
        out_file = os.path.join(args.output_path, "eval_results.json")
        with open(out_file, "w") as f:
            json.dump({"step": os.path.basename(args.model_path), "metrics": metrics}, f, indent=2)

        if args.log_samples and "samples" in results:
            samples_file = os.path.join(args.output_path, "samples.jsonl")
            with open(samples_file, "w") as f:
                for task_name, task_samples in results["samples"].items():
                    for s in task_samples:
                        f.write(json.dumps({"task": task_name, **s}, ensure_ascii=False) + "\n")
            print(f"Samples saved to {samples_file}")

        print(f"\nResults saved to {out_file}")
        for t in tasks:
            v = metrics.get(t, {})
            acc = v.get("acc_norm", v.get("acc"))
            if acc is not None:
                print(f"  {t:<18} {acc * 100:.2f}%")

        # W&B eval logging
        if args.wandb_project:
            import re, wandb
            step_name = os.path.basename(args.model_path)
            step_num = int(re.search(r"(\d+)", step_name).group(1)) if re.search(r"(\d+)", step_name) else 0
            run_name = f"{args.wandb_run_name}_eval" if args.wandb_run_name else f"eval_{step_name}"
            wandb.init(project=args.wandb_project, name=run_name, reinit=True)
            log_dict = {}
            for t, v in metrics.items():
                acc = v.get("acc_norm", v.get("acc"))
                if acc is not None:
                    log_dict[f"eval/{t}"] = acc
            if log_dict:
                wandb.log(log_dict, step=step_num)
            wandb.finish()


if __name__ == "__main__":
    main()
