"""Route and evaluate single-rank Inkling experts on H20."""

import torch
from vllm import envs
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
from vllm.models.inkling2.nvidia.moe import Inkling2MoE
from vllm.models.inkling2.nvidia.ops.activation import _sigmoid_approx, _softcap
from vllm.models.inkling2.nvidia.ops.linear import _k_group_kernel, k_group_partials
from vllm.models.inkling2.nvidia.ops.moe import (
    _load_bias,
    _log_sigmoid,
    _routing_weights,
    _top_keys,
    combine,
)
from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts, swiglu
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["rows"])
def _align_decode(
    Ids, Sorted, Experts, Count, rows, E: tl.constexpr, M: tl.constexpr, B: tl.constexpr
):
    expert = tl.program_id(0)
    row = tl.arange(0, B)
    ids = tl.load(Ids + row, row < rows, other=E)
    # For a short batch the whole assignment list fits in a CTA. Each expert
    # computes its own tile offset without a global count/scatter barrier.
    counts = tl.histogram(tl.where(ids >= 0, ids, E), E)
    tiles = tl.cdiv(counts, M)
    first = tl.sum(tl.where(tl.arange(0, E) < expert, tiles, 0))
    if expert == 0:
        tl.store(Count, tl.sum(tiles) * M)

    match = ids == expert
    count = tl.sum(match.to(tl.int32))
    if count > 0:
        rank = tl.cumsum(match.to(tl.int32)) - 1
        tl.store(Sorted + first * M + rank, row, match)
        blocks = tl.cdiv(count, M)
        tail = tl.arange(0, triton.next_power_of_2(M))
        tl.store(Sorted + first * M + count + tail, rows, tail < blocks * M - count)
        block = tl.arange(0, triton.next_power_of_2(triton.cdiv(B, M)))
        tl.store(Experts + first + block, expert, block < blocks)


def align_decode(ids, tile, experts):
    rows = ids.numel()
    capacity = min(rows * tile, rows + experts * (tile - 1))
    sorted_ids = ids.new_empty(capacity)
    expert_ids = ids.new_empty(triton.cdiv(capacity, tile))
    count = ids.new_empty(1)
    _align_decode[(experts,)](
        ids,
        sorted_ids,
        expert_ids,
        count,
        rows,
        experts,
        tile,
        triton.next_power_of_2(rows),
        num_warps=4,
    )
    return sorted_ids, expert_ids, count


@triton.jit
def _select_h20(
    Partials,
    Bias,
    Padding,
    Ids,
    Weights,
    Map,
    Sorted,
    Experts,
    Count,
    tokens,
    scale,
    SINGLE_TILE: tl.constexpr,
):
    token = tl.program_id(0) + tl.arange(0, 1)
    logits, _, top = _top_keys(Partials, _load_bias(Bias, 128, 128), token, tokens, 128, 128, 3, 8)
    ids = 128 - (top & 0xFFFF).to(tl.int32)
    # The key already encodes the tie-breaking expert ID. Gather the eight
    # original logits without materializing an 8-by-128 comparison per token.
    weights = _routing_weights(_log_sigmoid(tl.gather(logits, ids, 1)), scale, 8)
    slots = tl.arange(0, 8)
    rows = token[:, None] * 8 + slots[None, :]
    if Padding is not None:
        ids = tl.where(tl.load(Padding + token)[:, None], -1, ids)
    tl.store(Ids + rows, ids)
    tl.store(Weights + rows, weights)
    tl.store(Map + rows, tl.where(ids >= 0, rows, -1))
    if SINGLE_TILE:
        # A singleton visits eight distinct experts. In ascending expert
        # order each gets one source slot followed by tile padding.
        local = tl.reshape(ids, (8,))
        order = tl.sort(tl.where(local < 0, 128, local) * 8 + slots)
        valid = order < 128 * 8
        col = tl.arange(0, triton.next_power_of_2(SINGLE_TILE))[None, :]
        tl.store(Experts + slots, order // 8, valid)
        tl.store(
            Sorted + slots[:, None] * SINGLE_TILE + col,
            tl.where(col == 0, (order % 8)[:, None], 8),
            valid[:, None] & (col < SINGLE_TILE),
        )
        tl.store(Count, tl.sum(valid.to(tl.int32), 0) * SINGLE_TILE)


def _route_decode(x, gate, padding, tile):
    tokens = x.shape[0]
    if tokens > 48:
        partials = k_group_partials(x, gate.weight)
    else:
        # Match the pinned projection's three independent K accumulators. Narrow
        # N tiles give the 78 SMs more independent CTAs per K group.
        partials = x.new_empty((3, tokens, 128), dtype=torch.float32)
        _k_group_kernel[(8, triton.cdiv(tokens, 16), 3)](
            x,
            gate.weight,
            partials,
            tokens,
            128,
            2304,
            16,
            16,
            True,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
            launch_pdl=True,
        )
    ids = x.new_empty((tokens, 8), dtype=torch.int32)
    weights = x.new_empty(tokens * 8, dtype=torch.float32)
    mapping = ids.new_empty(tokens * 8)
    singleton = tokens == 1
    alignment = (
        (ids.new_empty(8 * tile), ids.new_empty(8), ids.new_empty(1))
        if singleton
        else (None, None, None)
    )
    _select_h20[(tokens,)](
        partials,
        gate.bias,
        padding,
        ids,
        weights,
        mapping,
        *alignment,
        tokens,
        gate.route_scale,
        tile if singleton else 0,
        num_warps=4,
    )
    return ids, weights, mapping, alignment if singleton else None


@triton.jit
def _weighted_swiglu(
    GateUp,
    Weights,
    Map,
    Out,
    rows,
    N: tl.constexpr,
    GATE: tl.constexpr,
    UP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = off // N
    valid = (row < rows) & (tl.load(Map + row, row < rows, other=-1) >= 0)
    pairs = tl.load(GateUp.to(tl.pointer_type(tl.uint32)) + off, valid, other=0)
    gate = (pairs << 16).to(tl.float32, bitcast=True)
    up = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
    gamma = tl.load(Weights + row, row < rows, other=0.0)
    value = ((_softcap(gate, GATE) * _sigmoid_approx(gate)) * _softcap(up, UP)) * gamma
    tl.store(Out + off, value, valid)


def _activate(gate_up, weights, mapping, experts):
    rows, width = gate_up.shape
    if rows < 8 * 8:
        return swiglu(gate_up, weights, mapping, experts.gate_cap, experts.up_cap)
    n = width // 2
    out = gate_up.new_empty((rows, n))
    block = 512 if rows <= 128 * 8 else 1024
    _weighted_swiglu[(triton.cdiv(rows * n, block),)](
        gate_up,
        weights,
        mapping,
        out,
        rows,
        n,
        experts.gate_cap,
        experts.up_cap,
        block,
        num_warps=4,
    )
    return out


def bind_hopper_moe(moe):
    if type(moe) is not Inkling2MoE or not hasattr(moe, "routing_captures"):
        return
    # The split-GEMM launch takes explicit M, N and K tiles in the pinned ABI.
    if getattr(_k_group_kernel, "arg_names", ()) != [
        "X",
        "W",
        "Y",
        "M",
        "N",
        "K",
        "BM",
        "BN",
        "SPLIT",
    ]:
        return
    gate, experts = moe.gate, moe.experts
    if (
        gate.topk != 8
        or experts.topk != 8
        or tuple(gate.weight.shape) != (128, 2304)
        or gate.weight.dtype != torch.bfloat16
        or gate.bias.shape != (128,)
        or gate.bias.dtype != torch.float32
    ):
        return
    native = moe.forward
    backend = experts.humming

    def forward(x, reduce=True, push=None, lora=None, pass_idx=0):
        if (
            not x.is_cuda
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or x.shape[1] != 2304
            or not 0 < x.shape[0] <= 1024
            or not reduce
            or push is not None
            or lora is not None
            or moe.routing_captures[pass_idx].capture_fn is not None
        ):
            return native(x, reduce, push, lora, pass_idx)
        tokens = x.shape[0]
        rows = tokens * 8
        tile = backend._block_m("w13", rows)
        if tile != backend._block_m("w2", rows):
            return native(x, reduce, push, lora, pass_idx)
        padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            padding = get_forward_context().is_padding
        x = x.contiguous()
        if tokens <= 64:
            ids, weights, mapping, alignment = _route_decode(x, gate, padding, tile)
        else:
            ids, weights, mapping = select_experts(
                x, gate.weight, gate.bias, 8, gate.route_scale, experts.expert_bounds, padding
            )
            alignment = None
        if alignment is None:
            if experts.nvfp4 and tokens <= 64:
                alignment = align_decode(ids, tile, 128)
            else:
                alignment = moe_align_block_size(ids, tile, 128, ignore_invalid_experts=True)
        gate_up = backend._gemm("w13", x, rows, alignment, 8, rows)
        activated = _activate(gate_up, weights, mapping, experts)
        down = backend._gemm("w2", activated, rows, alignment, 1, rows)
        return combine(down, mapping, 8, x.dtype)

    moe.forward = forward
