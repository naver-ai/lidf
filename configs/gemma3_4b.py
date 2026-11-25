# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Gemma-3-4B allocations: PCA-guided, Uniform, and Inverted (the widths used in the paper).

Teacher: text tower of google/gemma-3-4b-pt, extracted with scripts/extract_gemma3_text.py
(the multimodal checkpoint exposes no top-level num_hidden_layers / model.layers).
Intermediate: 10240, Layers: 34.
PCA widths used in the paper (d_theta at theta = 0.99), sum 220,544 (63.3% of 34 * 10240 = 348,160).
UNIFORM (6528 * 34 = 221,952, +0.64%) and INVERTED (223,360, +1.28%) use the same
approximate-matching convention as configs/qwen25_3b_3way.py.
"""

TEACHER_NAME = "<OUTPUT_ROOT>/gemma3_4b_pt_text"  # output of scripts/extract_gemma3_text.py
SOURCE_MODEL = "google/gemma-3-4b-pt"
NUM_LAYERS = 34
HIDDEN_SIZE = 2560
TEACHER_INTERMEDIATE = 10240

PCA_DIMS = [
    3584, 4224, 5504, 5760, 6016, 5760, 5376, 7296, 7552,
    8064, 8064, 8448, 8064, 7936, 7936, 7040, 6912, 6784,
    7168, 7296, 7296, 7040, 6656, 5504, 5888, 6400, 6528,
    7040, 7424, 7296, 6144, 4480, 4480, 3584,
]

UNIFORM_DIMS = [6528] * NUM_LAYERS

INVERTED_DIMS = [
    9472, 8832, 7552, 7296, 7040, 7296, 7680, 5760, 5504,
    4992, 4992, 4608, 4992, 5120, 5120, 6016, 6144, 6272,
    5888, 5760, 5760, 6016, 6400, 7552, 7168, 6656, 6528,
    6016, 5632, 5760, 6912, 8576, 8576, 9472,
]

assert len(PCA_DIMS) == len(UNIFORM_DIMS) == len(INVERTED_DIMS) == NUM_LAYERS

CONFIGS = {
    "pca": PCA_DIMS,
    "uniform": UNIFORM_DIMS,
    "inverted": INVERTED_DIMS,
}
