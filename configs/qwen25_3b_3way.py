# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Qwen2.5-3B allocations: PCA-guided, Uniform, and Inverted
Teacher: Qwen/Qwen2.5-3B (base)
Intermediate: 11008, Layers: 36
Student total FFN sum ≈ 61% of teacher at θ=0.99
Students use the native adaptive-width Qwen2 class (LiDFQwen2ForCausalLM: q/k/v bias, no q/k norm),
so a full-width student reproduces the teacher exactly.
"""
TEACHER_NAME = "Qwen/Qwen2.5-3B"
NUM_LAYERS = 36
HIDDEN_SIZE = 2048
TEACHER_INTERMEDIATE = 11008

# PCA widths used in the paper: d_theta at theta = 0.99, rounded to multiples of 128
PCA_DIMS = [
    6784, 1152, 1664, 2944, 3200, 4224, 5248, 6016, 6656,
    6400, 6272, 7168, 6400, 8448, 7936, 8704, 8576, 8832,
    8576, 9088, 8448, 8320, 8448, 8832, 8576, 8576, 8320,
    7552, 7424, 7552, 6912, 6272, 6784, 6528, 6784, 3200,
]
assert len(PCA_DIMS) == NUM_LAYERS

# Uniform: flat width rounded to 128 (244,224 total; equal to the PCA budget up to rounding)
UNIFORM_DIM = 6784
UNIFORM_DIMS = [UNIFORM_DIM] * NUM_LAYERS

# Inverted: mirror around uniform (2*uniform - pca), capped at teacher
INVERTED_DIMS = [
    min(TEACHER_INTERMEDIATE, max(128, round((2 * UNIFORM_DIM - p) / 128) * 128))
    for p in PCA_DIMS
]

CONFIGS = {
    "pca":      PCA_DIMS,
    "uniform":  UNIFORM_DIMS,
    "inverted": INVERTED_DIMS,
}

if __name__ == "__main__":
    for name, dims in CONFIGS.items():
        print(f"{name}: sum={sum(dims):,}, pct of teacher={sum(dims)/(TEACHER_INTERMEDIATE*NUM_LAYERS)*100:.1f}%")
