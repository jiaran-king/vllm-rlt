"""Dense decoder layer and per-pass KV owners for Ouro."""

import torch
from torch import nn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer

from vllm_rlt.config import LoopRuntimeConfig


class _OuroLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config, prefix):
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        if options.silu_and_mul:
            from vllm_rlt.ops.silu_and_mul import RltSiluAndMul

            self.mlp.act_fn = RltSiluAndMul()
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        owner = self.self_attn.attn
        self.pass_caches = nn.ModuleList(
            Attention(
                owner.num_heads,
                owner.head_size,
                self.self_attn.scaling,
                num_kv_heads=owner.num_kv_heads,
                cache_config=vllm_config.cache_config,
                per_layer_sliding_window=owner.sliding_window,
                attn_backend=owner.get_attn_backend(),
                prefix=f"{owner.layer_name}.pass{depth}",
            )
            for depth in range(1, config.total_ut_steps)
        )

    @staticmethod
    def _linear(projection, hidden, prefill_sizes):
        if prefill_sizes:
            # A different GEMM row count can change BF16 rounding throughout
            # the recurrence, including the first greedy token after prefill.
            return torch.cat([projection(row)[0] for row in hidden.split(prefill_sizes)])
        return projection(hidden)[0]

    def _project(self, positions, hidden, prefill_sizes):
        attention = self.self_attn
        normalized = self.input_layernorm(hidden)
        qkv = self._linear(attention.qkv_proj, normalized, prefill_sizes)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        return query, key, value

    def _finish(self, hidden, attention_output, prefill_sizes, projection_sizes):
        projected = self._linear(self.self_attn.o_proj, attention_output, projection_sizes)
        hidden = hidden + self.input_layernorm_2(projected)
        normalized = self.post_attention_layernorm(hidden)
        if projection_sizes != prefill_sizes:
            up = self._linear(self.mlp.gate_up_proj, normalized, projection_sizes)
            mlp = self._linear(self.mlp.down_proj, self.mlp.act_fn(up), prefill_sizes)
        elif prefill_sizes:
            mlp = torch.cat([self.mlp(row) for row in normalized.split(prefill_sizes)])
        else:
            mlp = self.mlp(normalized)
        return hidden + self.post_attention_layernorm_2(mlp)

    def _cache(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def forward(self, positions, hidden, depth, prefill_sizes=(), projection_sizes=None):
        if projection_sizes is None:
            projection_sizes = prefill_sizes
        query, key, value = self._project(positions, hidden, projection_sizes)
        hidden = self._finish(
            hidden, self._cache(depth)(query, key, value), prefill_sizes, projection_sizes
        )
        return hidden, key, value
