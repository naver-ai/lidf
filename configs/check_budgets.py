# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Assert that every allocation config has the per-layer count and FFN budget used in the paper.

Usage:
    python -m configs.check_budgets   (from the repository root)
"""

import importlib

# module -> {allocation: expected sum of per-layer FFN widths}
EXPECTED = {
    "configs.qwen25_3b_3way": {"pca": 242816, "uniform": 244224, "inverted": 243328},
    "configs.qwen3_8b_base": {"pca": 298752, "uniform": 298752, "inverted": 298752},
    "configs.llama3_8b": {"pca": 335616, "uniform": 335616, "inverted": 335616},
    "configs.gemma3_4b": {"pca": 220544, "uniform": 221952, "inverted": 223360},
}


def main() -> None:
    for name, expected in EXPECTED.items():
        cfg = importlib.import_module(name)
        assert set(cfg.CONFIGS) == set(expected), f"{name}: allocations {sorted(cfg.CONFIGS)}"
        teacher_total = cfg.TEACHER_INTERMEDIATE * cfg.NUM_LAYERS
        for alloc, budget in expected.items():
            dims = cfg.CONFIGS[alloc]
            assert len(dims) == cfg.NUM_LAYERS, f"{name}/{alloc}: {len(dims)} layers"
            assert all(128 <= d <= cfg.TEACHER_INTERMEDIATE for d in dims), f"{name}/{alloc}: out of range"
            assert sum(dims) == budget, f"{name}/{alloc}: sum {sum(dims)} != {budget}"
            print(f"OK {name:24s} {alloc:9s} sum={sum(dims):,} ({100 * sum(dims) / teacher_total:.1f}% of teacher)")
    print("ALL BUDGETS OK")


if __name__ == "__main__":
    main()
