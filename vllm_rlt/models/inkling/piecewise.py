"""Run compact convolution and live attention at piecewise graph breaks."""

from contextvars import ContextVar

import numpy as np
import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.models.inkling2.nvidia.ops.sconv import _conv
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.models.inkling.mixed_core import (
    _attention_metadata,
)

_compact_groups = ContextVar("rlt_compact_groups")


@eager_break_during_capture
def _compact_attention(attn, positions, q, r, gate, sinks, k, v, kd, vd, tau, out):
    for depth, rows, metadata in _compact_groups.get():
        with _attention_metadata(metadata):
            attn._attention(
                positions[rows],
                q[rows],
                r[rows],
                gate[rows],
                sinks[rows],
                k[rows],
                v[rows],
                None if kd is None else kd[rows],
                None if vd is None else vd[rows],
                None if tau is None else tau[rows],
                out[rows],
                depth,
            )


@triton.jit
def _compact_conv_kernel(
    X,
    Positions,
    Weight,
    Out,
    RowGroup,
    Bindings,
    channels: tl.constexpr,
    width: tl.constexpr,
    offset: tl.constexpr,
    stream_width: tl.constexpr,
    stride_w0: tl.constexpr,
    stride_w1: tl.constexpr,
    tile: tl.constexpr,
):
    # One token per tile can select its own cache without branching on the
    # depth combination. _conv implements the native cache read/write order.
    row = tl.program_id(0)
    group = tl.load(RowGroup + row) >> 1
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    out = Out + row * channels + col
    if group < 0:
        tl.store(out, 0, col < channels)
        return
    binding = Bindings + group * 12
    start = tl.load(binding).to(tl.int32)
    cache = tl.load(binding + 1).to(tl.pointer_type(tl.bfloat16))
    block_stride = tl.load(binding + 2)
    head_stride = tl.load(binding + 3)
    token_stride = tl.load(binding + 4)
    block_size = tl.load(binding + 5).to(tl.int32)
    table = tl.load(binding + 6).to(tl.pointer_type(tl.int32))
    table_stride = tl.load(binding + 7)
    columns = tl.load(binding + 11).to(tl.int32)
    slots = tl.load(binding + 8).to(tl.pointer_type(tl.int64))
    seq_idx = tl.load(binding + 9).to(tl.pointer_type(tl.int32))
    query_start = tl.load(binding + 10).to(tl.pointer_type(tl.int32))
    local_row = row - start + tl.arange(0, 1)
    value = _conv(
        X + start * channels,
        channels,
        cache,
        (col // stream_width) * head_stride + offset + col % stream_width,
        block_stride,
        token_stride,
        block_size,
        Weight,
        stride_w0,
        stride_w1,
        Positions + start,
        seq_idx,
        slots,
        table,
        table_stride,
        columns,
        query_start,
        (width + 1) ** -0.5,
        local_row,
        col,
        local_row >= 0,
        col < channels,
        width,
    )
    tl.store(out, tl.reshape(value, (tile,)), col < channels)


def _compact_conv_bindings(model, groups, device):
    # Keep the actual cache and metadata pointers for
    # this forward; an extensible KV allocation can change between captures.
    variants = 2 * len(model.layers[model.loop_core.start].conv_states)
    bindings = np.zeros((len(model.loop_core), variants, 12), dtype=np.int64)
    for g, (depth, rows, metadata) in enumerate(groups):
        for j, i in enumerate(model.loop_core):
            owner = model.layers[i].conv_states[depth]
            cache = owner.kv_cache
            if cache.dtype != torch.bfloat16:
                return None
            md = metadata[owner.prefix]
            bindings[j, g] = (
                rows.start,
                cache.data_ptr(),
                *cache.stride()[:3],
                cache.shape[2],
                md.block_table.data_ptr(),
                md.block_table.stride(0),
                md.slot_mapping.data_ptr(),
                md.seq_idx.data_ptr(),
                md.query_start.data_ptr(),
                md.block_table.shape[1],
            )
    return async_tensor_h2d(bindings, device=device)


def _compact_conv(conv, owner, x, positions, rows, bindings):
    weight = conv.conv_weight
    offset, stream_width = owner.stream_ranges[conv.stream]
    tokens, channels = x.shape
    out = torch.empty_like(x)
    tile = min(512, triton.next_power_of_2(channels))
    _compact_conv_kernel[(tokens, cdiv(channels, tile))](
        x,
        positions,
        weight,
        out,
        rows,
        bindings,
        channels,
        weight.shape[1],
        offset,
        stream_width,
        *weight.stride(),
        tile,
    )
    return out


class _CompactMix:
    """Apply the same AttnRes reduction as this device's native conv_mix."""

    def __init__(self, x, positions):
        self.positions = positions
        self.native = not current_platform.is_device_capability_family(120)
        if self.native:
            # With invalid slots the native convolution returns its input times
            # conv_scale. A unit scale keeps the already convolved bf16 row and
            # preserves native reduction order at the expert routing boundary.
            self.slots = torch.full_like(positions, -1)
            self.zeros = torch.zeros_like(positions, dtype=torch.int32)
            hidden = x.shape[-1]
            self.cache = x.new_zeros((1, 1, 1, hidden))
            self.weight = x.new_zeros((hidden, 4))
            self.scratch = torch.empty_like(x)

    def __call__(self, x, stack, last, query, norm):
        if not self.native:
            return attn_res(
                stack,
                x if last is None else last,
                None if last is None else x,
                query,
                None if norm is None else norm.weight,
                0.0 if norm is None else norm.eps,
                True,
            )
        output = x.new_empty(
            (query.size(0), *x.shape), dtype=torch.float32 if norm is None else x.dtype
        )
        torch.ops._C.inkling2_conv_mix(
            x,
            self.cache,
            self.weight,
            self.positions,
            self.zeros,
            self.slots,
            self.zeros[:1].view(1, 1),
            self.zeros,
            0,
            x.size(1),
            1.0,
            None,
            None,
            self.scratch,
            stack,
            last,
            query,
            None if norm is None else norm.weight,
            1e-6,
            0.0 if norm is None else norm.eps,
            output,
        )
        return output
