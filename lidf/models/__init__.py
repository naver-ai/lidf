# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""LiDF Model Registry.

Supports Qwen2 (Qwen2.5), Qwen3, LLaMA, and Gemma3 architectures with adaptive FFN width.
"""

from .lidf_qwen2 import LiDFQwen2Config, LiDFQwen2ForCausalLM, LiDFQwen2DecoderLayer
from .lidf_qwen3 import LiDFQwen3Config, LiDFQwen3ForCausalLM, LiDFQwen3DecoderLayer
from .lidf_llama import LiDFLlamaConfig, LiDFLlamaForCausalLM, LiDFLlamaDecoderLayer
from .lidf_gemma import LiDFGemma3Config, LiDFGemma3ForCausalLM, LiDFGemma3DecoderLayer


# Map teacher model family -> LiDF classes
MODEL_REGISTRY = {
    "qwen2": {
        "config_class": LiDFQwen2Config,
        "model_class": LiDFQwen2ForCausalLM,
        "layer_class": LiDFQwen2DecoderLayer,
    },
    "qwen3": {
        "config_class": LiDFQwen3Config,
        "model_class": LiDFQwen3ForCausalLM,
        "layer_class": LiDFQwen3DecoderLayer,
    },
    "llama": {
        "config_class": LiDFLlamaConfig,
        "model_class": LiDFLlamaForCausalLM,
        "layer_class": LiDFLlamaDecoderLayer,
    },
    "gemma3": {
        "config_class": LiDFGemma3Config,
        "model_class": LiDFGemma3ForCausalLM,
        "layer_class": LiDFGemma3DecoderLayer,
    },
}

# config.model_type -> family (LiDF student configs are "lidf_<type>")
MODEL_TYPE_TO_FAMILY = {
    "qwen2": "qwen2",
    "qwen3": "qwen3",
    "llama": "llama",
    "gemma3": "gemma3",
    "gemma3_text": "gemma3",
}


def detect_model_family(model_name_or_path: str) -> str:
    """Detect the model family from the config's model_type (HF name or local path).

    The config, not the name, decides: Qwen2/Qwen2.5 (q/k/v bias, no q/k norm) and Qwen3
    (q/k norm, no bias) need different student classes.
    """
    from transformers import AutoConfig

    model_type = AutoConfig.from_pretrained(model_name_or_path).model_type
    family = MODEL_TYPE_TO_FAMILY.get(model_type.removeprefix("lidf_"))
    if family is None:
        raise ValueError(f"Unsupported model_type '{model_type}' for: {model_name_or_path}. "
                         f"Supported: {sorted(MODEL_TYPE_TO_FAMILY)}")
    return family


def retie_word_embeddings(model) -> None:
    """Re-tie lm_head to the input embeddings when the config says they are tied.

    A training checkpoint (FSDP/DDP save) stores both embed_tokens and lm_head; transformers 5 then loads
    them as two parameters, which adds a parameter and breaks the optimizer-state load on resume.
    The two tensors are equal in such a checkpoint, so re-tying restores the training-time model.
    """
    if model.config.tie_word_embeddings:
        model.get_output_embeddings().weight = model.get_input_embeddings().weight


def get_model_classes(model_name_or_path: str):
    """Get LiDF config/model/layer classes for a teacher model."""
    family = detect_model_family(model_name_or_path)
    return MODEL_REGISTRY[family]
