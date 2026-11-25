# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for LiDF (per-layer FFN width), Copyright (c) 2026-present NAVER Cloud Corp.
# Adapted from Hugging Face Transformers models/qwen2/modeling_qwen2.py
# so that each decoder layer has its own FFN width; see NOTICE.
"""LiDF Qwen2: Adaptive-Width native Qwen2 (Qwen2.5) Model.

Qwen2 with per-layer adaptive FFN intermediate sizes. Attention / norms / RoPE are the native
HF Qwen2 modules (q/k/v bias, no q/k norm), so a full-width student reproduces the teacher exactly.
"""

import types

import torch.nn as nn

from transformers.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen2 import modeling_qwen2
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    Qwen2DecoderLayer,
    Qwen2Model,
    Qwen2PreTrainedModel,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
)


class LiDFQwen2Config(Qwen2Config):
    model_type = "lidf_qwen2"

    def __init__(self, layer_intermediate_sizes=None, **kwargs):
        super().__init__(**kwargs)
        if layer_intermediate_sizes is None:
            self.layer_intermediate_sizes = [self.intermediate_size] * self.num_hidden_layers
        else:
            self.layer_intermediate_sizes = list(layer_intermediate_sizes)


class LiDFQwen2MLP(nn.Module):
    def __init__(self, config, intermediate_size: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LiDFQwen2DecoderLayer(Qwen2DecoderLayer):
    """Native Qwen2DecoderLayer (forward inherited) with a per-layer FFN width."""

    def __init__(self, config, layer_idx: int):
        GradientCheckpointingLayer.__init__(self)  # skip Qwen2DecoderLayer.__init__: no full-width MLP alloc
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen2Attention(config=config, layer_idx=layer_idx)
        self.mlp = LiDFQwen2MLP(config, intermediate_size=config.layer_intermediate_sizes[layer_idx])
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]


class LiDFQwen2PreTrainedModel(Qwen2PreTrainedModel):
    config_class = LiDFQwen2Config
    _no_split_modules = ["LiDFQwen2DecoderLayer"]


class LiDFQwen2Model(LiDFQwen2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LiDFQwen2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types
        self.post_init()

    forward = Qwen2Model.forward  # native mask construction (incl. sliding layers) and layer loop


class LiDFQwen2ForCausalLM(LiDFQwen2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = LiDFQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._return_hidden_states = False
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, **kwargs,
        )
        hidden_states = outputs.last_hidden_state

        # lidf.train KD path: return hidden states, fused JSD applies lm_head without materializing logits
        if self._return_hidden_states:
            return CausalLMOutputWithPast(loss=None, logits=hidden_states,
                                          past_key_values=outputs.past_key_values)

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=outputs.past_key_values)


def apply_liger_to_qwen2(model: LiDFQwen2ForCausalLM) -> None:
    """Apply Liger RoPE / RMSNorm / SwiGLU to the modules of this model instance only.

    liger_kernel's apply_liger_kernel_to_qwen2 rewrites modeling_qwen2 globals, which would also
    patch the native HF Qwen2 teacher; here only the student's own modules are replaced.

    Args:
        model: LiDF Qwen2 student, before DDP/FSDP wrapping.
    """
    from liger_kernel.transformers.monkey_patch import _patch_rms_norm_module, _patch_swiglu_module
    from liger_kernel.transformers.rope import liger_rotary_pos_emb
    from liger_kernel.transformers.swiglu import LigerSwiGLUMLP

    if model.config.hidden_act not in ("silu", "swish"):
        raise ValueError(f"Liger SwiGLU needs silu, got {model.config.hidden_act}")

    # Same Qwen2Attention.forward bytecode, with apply_rotary_pos_emb bound to the Liger kernel
    fwd = Qwen2Attention.forward
    rope_forward = types.FunctionType(
        fwd.__code__, {**vars(modeling_qwen2), "apply_rotary_pos_emb": liger_rotary_pos_emb},
        fwd.__name__, fwd.__defaults__, fwd.__closure__,
    )
    base = model.model
    _patch_rms_norm_module(base.norm)
    for layer in base.layers:
        layer.self_attn.forward = types.MethodType(rope_forward, layer.self_attn)
        _patch_rms_norm_module(layer.input_layernorm)
        _patch_rms_norm_module(layer.post_attention_layernorm)
        _patch_swiglu_module(layer.mlp, LigerSwiGLUMLP)


# Auto-registration
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

AutoConfig.register("lidf_qwen2", LiDFQwen2Config)
AutoModelForCausalLM.register(LiDFQwen2Config, LiDFQwen2ForCausalLM)
