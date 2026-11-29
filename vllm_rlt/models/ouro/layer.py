"""Dense decoder layer and per-pass KV owners for Ouro."""

from itertools import groupby

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.models.ouro.attention import decode_attention, supported_metadata
from vllm_rlt.models.ouro.norm import residual_norm
from vllm_rlt.models.ouro.projection import batch_down
from vllm_rlt.worker.loop_state import loop_execution


class _OuroLayer(LlamaDecoderLayer):
    hopper_decode = False
    batch_prompt_down = False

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
        fused = self.hopper_decode and not prefill_sizes and hidden.size(0) <= 32
        if fused:
            hidden, normalized = residual_norm(
                projected, hidden, self.input_layernorm_2, self.post_attention_layernorm
            )
        else:
            hidden = hidden + self.input_layernorm_2(projected)
            normalized = self.post_attention_layernorm(hidden)
        if projection_sizes != prefill_sizes:
            up = self._linear(self.mlp.gate_up_proj, normalized, projection_sizes)
            activated = self.mlp.act_fn(up)
            if self.batch_prompt_down:
                mlp = self._down(activated, prefill_sizes, projection_sizes)
            else:
                mlp = self._linear(self.mlp.down_proj, activated, prefill_sizes)
        elif prefill_sizes:
            mlp = torch.cat([self.mlp(row) for row in normalized.split(prefill_sizes)])
        else:
            mlp = self.mlp(normalized)
        if fused:
            return residual_norm(mlp, hidden, self.post_attention_layernorm_2)[0]
        return hidden + self.post_attention_layernorm_2(mlp)

    def _down(self, hidden, sizes, projection_sizes):
        projection = self.mlp.down_proj
        if not projection_sizes:
            return batch_down(hidden, projection.weight)
        outputs = []
        offset = 0
        for width, run in groupby(sizes):
            count = sum(1 for _ in run)
            length = width * count
            block = hidden.narrow(0, offset, length)
            if width == 128 and count > 1:
                outputs.append(batch_down(block, projection.weight))
            else:
                outputs.extend(projection(row)[0] for row in block.split(width))
            offset += length
        return torch.cat(outputs)

    def _cache(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def decode(self, owner, query, key, value, cache, metadata, slots):
        q = query.view(-1, owner.num_heads, owner.head_size)
        k = key.view(-1, owner.num_kv_heads, owner.head_size)
        v = value.view(-1, owner.num_kv_heads, owner.head_size_v)
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        owner.impl.do_kv_cache_update(owner, k, v, cache, slots)
        if self.hopper_decode and supported_metadata(metadata):
            decode_attention(q, cache, metadata, out, owner.impl.scale)
        else:
            owner.impl.forward(owner, q, k, v, cache, metadata, output=out)
        return out.view_as(query)

    def forward(self, positions, hidden, depth, prefill_sizes=(), projection_sizes=None):
        if projection_sizes is None:
            projection_sizes = prefill_sizes
        query, key, value = self._project(positions, hidden, projection_sizes)
        owner = self._cache(depth)
        step = loop_execution.get() if self.hopper_decode else None
        if step is not None and not step.ordered[0].prefill:
            context = get_forward_context()
            output = self.decode(
                owner,
                query,
                key,
                value,
                owner.kv_cache,
                context.attn_metadata[owner.layer_name],
                context.slot_mapping[owner.layer_name],
            )
        else:
            output = owner(query, key, value)
        hidden = self._finish(hidden, output, prefill_sizes, projection_sizes)
        return hidden, key, value
