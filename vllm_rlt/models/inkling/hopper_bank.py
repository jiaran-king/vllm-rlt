"""Read the previous pass's two fixed blocks for all twelve core layers at once."""

from functools import partial

import torch
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res


def _bank_messages(bank, queries):
    # At one token both four and 48 queries select the native eight-warp
    # row reduction. Every query still reads the same two previous-pass blocks.
    layers, streams, width = queries.shape
    messages = attn_res(bank[:1], bank[1], None, queries.flatten(0, 1), None, 0.0, True)
    return messages.view(layers, streams, 1, width)


def _banked_core(model, stack, blocks, inputs, bank, positions, tau, depth, plan):
    tokens = positions.numel()
    if (
        tokens != 1
        or bank.shape != (2, tokens, 2304)
        or bank.dtype != torch.bfloat16
        or bank.stride()[1:] != (2304, 1)
        or inputs is None
        or any(fused for fused, _ in plan)
    ):
        return None
    messages = _bank_messages(bank, model.message_queries)
    for i, layer_messages in zip(model.loop_core, messages.unbind(), strict=True):
        layer = model.layers[i]
        owner = layer.conv_states[depth]
        norm = layer.attn_norm
        attn_inputs = layer.blend(
            slice(0, 3),
            inputs.expand(3, -1, -1),
            layer_messages[:3],
            norm.weight.expand(3, -1),
            norm.eps,
        )
        projected = layer.attention(positions, attn_inputs, tau, pass_idx=depth)
        residual = stack[blocks] if i % model.block_size else None
        attn_out = torch.empty_like(stack[blocks])
        blocks += residual is None
        mixed = layer.attn_sconv.conv_mix(
            projected,
            positions,
            attn_out,
            stack[:blocks],
            residual,
            model.attn_res.mlp_queries[i],
            None,
            owner=owner,
        )
        norm = layer.mlp_norm
        mlp_input = layer.blend(slice(3, 4), mixed, layer_messages[3:], norm.weight, norm.eps)
        mlp_out = layer.mlp(mlp_input[0], pass_idx=depth)
        next_norm = model.layers[i + 1].attn_norm if i + 1 == model.loop_core.stop else None
        inputs = layer.mlp_sconv.conv_mix(
            mlp_out,
            positions,
            stack[blocks],
            stack[:blocks],
            None,
            model.attn_res.attn_queries[i],
            next_norm,
            addend=attn_out,
            residual=residual,
            owner=owner,
        )
    return blocks, inputs


def bind_banked_core(adapter):
    model = adapter.model
    queries = model.message_queries
    if (
        model.loop_core != range(6, 18)
        or model.loop_core.stop >= len(model.layers)
        or model.allreduce_workspace is not None
        or get_tensor_model_parallel_world_size() != 1
        or queries.shape != (12, 4, 2304)
        or queries.dtype != torch.float32
        or not queries.is_contiguous()
    ):
        return
    adapter._rlt_banked_core = partial(_banked_core, model)
