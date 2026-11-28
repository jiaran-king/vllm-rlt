"""Preserve Inkling's per-cohort softmax reductions in one Hopper attention grid."""

from contextvars import ContextVar
from functools import partial

import torch
from vllm.models.inkling2.nvidia.ops.attention import (
    _gate_sink_kernel,
    _rel_decode_combine_kernel,
    plan_decode_attention,
)
from vllm.models.inkling2.nvidia.ops.attention_sm90 import (
    MODE_GATED,
    MODE_OUT_LSE,
    MODE_PARTIAL,
    _rel_attention_kernel,
)
from vllm.triton_utils import tl, triton

# Only consulted while constructing a compact attention grid. Captured kernels
# still choose each real row's native split and reduction style on device.
cohort_floor = ContextVar("rlt_compact_cohort_floor", default=1)


def balanced_cohort_floor(tokens, depths):
    # There are at most two exit variants per depth. Bucket a reasonably
    # occupied cohort separately from the general (including singleton) case.
    # Reserve a full 16-row MMA tile for each half of the controller GEMM.
    return triton.next_power_of_2(triton.cdiv(tokens, 2 * depths)) if tokens >= 32 else 1


_GATED = tl.constexpr(MODE_GATED)
_OUT_LSE = tl.constexpr(MODE_OUT_LSE)
_PARTIAL = tl.constexpr(MODE_PARTIAL)


@triton.jit
def _cohort_attention(
    Q,
    K,
    V,
    Rel,
    Tables,
    Lengths,
    Starts,
    Out,
    Part,
    Lse,
    Gate,
    Sink,
    Cohorts,
    Plans,
    scale,
    tokens,
    strides: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    WINDOW: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    req = tl.program_id(2)
    count = tl.load(Cohorts + req)
    splits = tl.load(Plans + count)
    if count == 0 or tl.program_id(1) >= (H // G) * tl.maximum(1, splits):
        return
    # Keep the native CTA layout, key-tile partition, accumulator precision
    # and gate for each reference sub-batch, including its unsplit FA4 route.
    inputs = (Q, K, V, Rel, Tables, Lengths, Starts)
    reduction = (Lse, Gate, Sink, scale, tokens)
    geometry: tl.constexpr = (H, G, D, E, PAGE, WINDOW, False)
    if splits == 0:
        _rel_attention_kernel(
            *inputs,
            Part,
            *reduction,
            1,
            *strides[:7],
            H * D,
            D,
            1,
            H,
            *strides[7:],
            *geometry,
            _OUT_LSE,
            M,
            N,
        )
    elif splits == 1:
        _rel_attention_kernel(
            *inputs,
            Out,
            *reduction,
            1,
            *strides[:7],
            H * D,
            0,
            0,
            0,
            *strides[7:],
            *geometry,
            _GATED,
            M,
            N,
        )
    else:
        _rel_attention_kernel(
            *inputs,
            Part,
            *reduction,
            splits,
            *strides[:7],
            0,
            0,
            0,
            0,
            *strides[7:],
            *geometry,
            _PARTIAL,
            M,
            N,
        )


@triton.jit
def _cohort_combine(
    Part,
    Lse,
    Gate,
    Sink,
    Out,
    Cohorts,
    Plans,
    tokens,
    stride_gate,
    stride_sink,
    H: tl.constexpr,
    D: tl.constexpr,
    choices: tl.constexpr,
    widths: tl.constexpr,
    small: tl.constexpr,
    block_d: tl.constexpr,
    handle_unsplit: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(Cohorts + row)
    splits = tl.load(Plans + count)
    if count == 0 or splits == 1:
        return
    if splits == 0:
        if not handle_unsplit or tl.program_id(2) != 0:
            return
        _gate_sink_kernel(
            Part, Gate, Lse, Sink, Out, H * D, stride_gate, H, 1, stride_sink, H, D, D
        )
    else:
        if (count * H < 512) != small:
            return
        for index in tl.static_range(len(choices)):
            if splits == choices[index]:
                _rel_decode_combine_kernel(
                    Part,
                    Lse,
                    Gate,
                    Sink,
                    Out,
                    tokens,
                    tokens,
                    stride_gate,
                    stride_sink,
                    H,
                    D,
                    choices[index],
                    widths[index],
                    block_d,
                    True,
                )


def bind_cohort_attention(view, attn, cohorts):
    modes = [
        plan_decode_attention(
            attn.is_local, n, 1, attn.num_heads, attn.num_kv_heads, attn.rel_extent
        )
        for n in range(1, cohorts.numel() + 1)
    ]
    plans = torch.tensor([0, *modes], dtype=torch.int32, device=cohorts.device)

    # _attention still owns the upstream K/V prologue. Its one decode call
    # now chooses the original split and gate inside each request's CTA.
    view._plan_decode = lambda md, n: (n, n, 1)
    view._decode_attention = partial(_decode, attn, cohorts, plans, modes)


def _decode(attn, cohorts, plans, modes, md, cache, q, rel, gate, sinks, out, _splits, tokens):
    k, v = attn._split_kv_cache(cache)
    heads, dim = q.shape[1:]
    group = heads // k.size(2)
    minimum = cohort_floor.get()
    allowed = modes[minimum - 1 : tokens]
    choices = tuple(sorted(set(n for n in allowed if n > 1)))
    max_splits = max(choices, default=1)
    part = q.new_empty((max_splits, tokens, heads, dim), dtype=torch.float32)
    lse = q.new_empty((max_splits, tokens, heads), dtype=torch.float32)
    m = 16 if group <= 16 else 32 if group <= 32 else 64 if group <= 64 else 128
    n = 128 if m <= 32 else 64
    strides = (
        q.stride(0),
        q.stride(1),
        *k.stride()[:3],
        rel.stride(0),
        md.block_table.stride(0),
        gate.stride(0),
        sinks.stride(0),
    )
    _cohort_attention[(1, k.size(2) * max_splits, tokens)](
        q,
        k,
        v,
        rel,
        md.block_table,
        md.seq_lens,
        md.query_start_loc,
        out,
        part,
        lse,
        gate,
        sinks,
        cohorts,
        plans,
        attn.scaling,
        tokens,
        strides,
        heads,
        group,
        dim,
        attn.rel_extent,
        k.size(1),
        attn.sliding_window if attn.is_local else 0,
        m,
        n,
        num_warps=8 if m >= 128 else 4,
        num_stages=2,
    )
    # The native reduction tree depends on its CTA width and warp count.
    # Preserve both even when two subgroup sizes choose the same split count.
    styles = {}
    for count, splits in enumerate(allowed, minimum):
        if splits > 1:
            small = count * heads < 512
            style = (small, 32 if small else dim, 4 if small else 1 + (splits > 32))
            styles.setdefault(style, set()).add(splits)
    unsplit = 0 in allowed
    if unsplit and not styles:
        styles[(False, dim, 4)] = set()
    for (small, block_d, warps), split_counts in styles.items():
        choices = tuple(sorted(split_counts))
        widths = tuple(triton.next_power_of_2(n) for n in choices)
        _cohort_combine[(tokens, heads, dim // block_d)](
            part,
            lse,
            gate,
            sinks,
            out,
            cohorts,
            plans,
            tokens,
            gate.stride(0),
            sinks.stride(0),
            heads,
            dim,
            choices,
            widths,
            small,
            block_d,
            unsplit,
            num_warps=warps,
            launch_pdl=True,
        )
        unsplit = False
