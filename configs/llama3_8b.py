# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""LLaMA-3-8B 3-way experiment: PCA-guided vs Uniform vs Inverted.

Teacher: meta-llama/Meta-Llama-3-8B (base). Intermediate: 14336, Layers: 32.
PCA widths used in the paper: d_theta at theta = 0.99, rounded to multiples of 128.
All three allocations sum to 335,616 (73.2% of 32 * 14336 = 458,752).
"""

TEACHER_NAME = "meta-llama/Meta-Llama-3-8B"
NUM_LAYERS = 32
HIDDEN_SIZE = 4096
TEACHER_INTERMEDIATE = 14336

PCA_DIMS = [
    8832, 10496, 10752, 11008, 11008, 11136, 11264, 11392,
    11392, 11264, 11520, 11648, 11648, 11136, 11264, 10496,
    10752, 10240, 10496, 10752, 10880, 10496, 10752, 10880,
    11136, 11008, 10880, 10240, 10240, 9600, 7552, 3456,
]

# Flat 10496, last two layers 10368 so the sum matches PCA exactly.
UNIFORM_DIMS = [10496] * 30 + [10368] * 2

# Point-wise mirror around uniform (2 * uniform - pca), capped at the teacher width.
INVERTED_DIMS = [
    12160, 10496, 10240, 9984, 9984, 9856, 9728, 9728,
    9728, 9856, 9600, 9472, 9472, 9984, 9856, 10624,
    10496, 10880, 10624, 10368, 10240, 10624, 10368, 10240,
    9984, 10112, 10240, 10752, 10752, 11392, 13440, 14336,
]

assert len(PCA_DIMS) == len(UNIFORM_DIMS) == len(INVERTED_DIMS) == NUM_LAYERS

CONFIGS = {
    "pca": PCA_DIMS,
    "uniform": UNIFORM_DIMS,
    "inverted": INVERTED_DIMS,
}
