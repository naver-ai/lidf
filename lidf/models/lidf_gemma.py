# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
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
# Adapted from Hugging Face Transformers models/gemma3/modeling_gemma3.py
# so that each decoder layer has its own FFN width; see NOTICE.
"""LiDF Gemma3: Adaptive-Width Gemma3 Model.

Gemma3 with per-layer adaptive FFN intermediate sizes.
Attention is identical to teacher, only MLP width varies per layer.
Reuses Gemma3 attention + 4 layernorms + sliding/full attention pattern.
"""

import torch
import torch.nn as nn

from transformers.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.gemma3.configuration_gemma3 import Gemma3TextConfig
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3Attention,
    Gemma3PreTrainedModel,
    Gemma3RMSNorm,
    Gemma3TextModel,
    Gemma3ForCausalLM,
)


class LiDFGemma3Config(Gemma3TextConfig):
    model_type = "lidf_gemma3"

    def __init__(self, layer_intermediate_sizes=None, **kwargs):
        num_layers = kwargs.get("num_hidden_layers", 26)
        if layer_intermediate_sizes is None:
            intermediate = kwargs.get("intermediate_size", 6912)
            self.layer_intermediate_sizes = [intermediate] * num_layers
        else:
            self.layer_intermediate_sizes = list(layer_intermediate_sizes)
        super().__init__(**kwargs)


class LiDFGemma3MLP(nn.Module):
    def __init__(self, config, intermediate_size: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class LiDFGemma3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.attention_type = config.layer_types[layer_idx]
        self.self_attn = Gemma3Attention(config=config, layer_idx=layer_idx)
        ffn_width = config.layer_intermediate_sizes[layer_idx]
        self.mlp = LiDFGemma3MLP(config, intermediate_size=ffn_width)
        self.input_layernorm = Gemma3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Gemma3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = Gemma3RMSNorm(self.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                position_ids=None, past_key_values=None, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class LiDFGemma3PreTrainedModel(Gemma3PreTrainedModel):
    config_class = LiDFGemma3Config
    base_model_prefix = "model"
    _no_split_modules = ["LiDFGemma3DecoderLayer"]


class LiDFGemma3TextModel(Gemma3TextModel):
    """Reuse Gemma3TextModel forward (handles sliding+full mask, dual rope) but swap decoder layers."""
    config_class = LiDFGemma3Config

    def __init__(self, config):
        # Skip Gemma3TextModel.__init__ (which builds Gemma3DecoderLayer); call grand-parent + redo.
        Gemma3PreTrainedModel.__init__(self, config)
        from transformers.models.gemma3.modeling_gemma3 import Gemma3TextScaledWordEmbedding, Gemma3RotaryEmbedding
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = Gemma3TextScaledWordEmbedding(
            config.vocab_size, config.hidden_size, self.padding_idx,
            embed_scale=self.config.hidden_size ** 0.5,
        )
        self.layers = nn.ModuleList(
            [LiDFGemma3DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = Gemma3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Gemma3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class LiDFGemma3ForCausalLM(LiDFGemma3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = LiDFGemma3TextModel(config)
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

        if self._return_hidden_states:
            return CausalLMOutputWithPast(loss=None, logits=hidden_states,
                                          past_key_values=outputs.past_key_values)

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        if self.config.final_logit_softcapping is not None:
            logits = logits / self.config.final_logit_softcapping
            logits = torch.tanh(logits)
            logits = logits * self.config.final_logit_softcapping

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=outputs.past_key_values)


# Auto-registration
from transformers import AutoConfig, AutoModelForCausalLM
AutoConfig.register("lidf_gemma3", LiDFGemma3Config)
AutoModelForCausalLM.register(LiDFGemma3Config, LiDFGemma3ForCausalLM)
