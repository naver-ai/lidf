# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Qwen3-8B-Base 3-way width experiment configs.

Prune Qwen/Qwen3-8B-Base via Minitron, then KD-distill from the same Base model.

PCA widths used in the paper: d_theta at theta = 0.99, rounded to multiples of 128
(no budget scaling).

Budget: 298,752 sum intermediate (= 67.5% of teacher 12288 * 36 = 442,368).
All three configs (PCA / Uniform / Inverted) share this budget exactly.
"""

TEACHER_NAME = "Qwen/Qwen3-8B-Base"
NUM_LAYERS = 36
HIDDEN_SIZE = 4096
TEACHER_INTERMEDIATE = 12288

# PCA — raw Base PCA-guided widths at theta=0.99 (interpolated, 128-rounded).
PCA_DIMS = [
    7168, 2560, 2816, 3712, 5376, 7808,    # L0-5: edge
    9984, 8960, 10368, 9472, 9344, 9728,   # L6-11: rising
    9984, 10112, 10112, 10368, 10752, 10112,  # L12-17: peak
    10240, 10240, 10368, 10112, 9472, 9216,   # L18-23: peak -> falling
    8576, 8576, 8320, 8064, 8064, 8064,    # L24-29: middle
    8320, 8448, 8576, 7936, 6144, 1280,    # L30-35: edge (last layer minimal)
]

# Uniform — near-perfect flat distribution across 36 layers.
# Target per layer = 298,752 / 36 = 8298.67 (not a clean integer), so we split
# 24 layers @ 8296 + 12 layers @ 8304 (multiples of 8, Tensor-Core friendly)
# -> sum = 298,752 (exact match), max variation = 8 (~0.1%).
# 8304 layers placed every 3rd position (0,3,6,...,33) for even spread.
UNIFORM_DIMS = [8304 if i % 3 == 0 else 8296 for i in range(36)]

# Inverted — TRUE mirror around uniform: inv_l = 2*uni_l - pca_l,
# rounded to 128 multiples, clamped to [128, teacher_inter], budget rebalanced.
def _make_inverted(pca, uni, cap, target):
    def r128(x): return max(128, round(x/128)*128)
    inv = [min(cap, max(128, r128(2*u - p))) for u, p in zip(uni, pca)]
    diff = target - sum(inv); i = 0
    while diff != 0 and i < 10000:
        k = i % len(inv)
        if diff > 0 and inv[k] < cap: inv[k] += 32; diff -= 32
        elif diff < 0 and inv[k] > 128: inv[k] -= 32; diff += 32
        i += 1
    return inv
# Inverted is mirrored around the flat reference 8320 x 30 + 8192 x 6 (same 298,752 budget).
_INVERTED_REF_UNIFORM = [8320] * 30 + [8192] * 6
INVERTED_DIMS = _make_inverted(PCA_DIMS, _INVERTED_REF_UNIFORM, TEACHER_INTERMEDIATE, sum(PCA_DIMS))

assert len(PCA_DIMS) == NUM_LAYERS
assert len(UNIFORM_DIMS) == NUM_LAYERS
assert len(INVERTED_DIMS) == NUM_LAYERS

_budgets = {k: sum(v) for k, v in [("pca", PCA_DIMS), ("uniform", UNIFORM_DIMS), ("inverted", INVERTED_DIMS)]}
assert max(_budgets.values()) - min(_budgets.values()) == 0, f"Budget mismatch: {_budgets}"
assert sum(PCA_DIMS) == 298752, f"Expected sum 298752, got {sum(PCA_DIMS)}"

CONFIGS = {
    "pca": PCA_DIMS,
    "uniform": UNIFORM_DIMS,
    "inverted": INVERTED_DIMS,
}
