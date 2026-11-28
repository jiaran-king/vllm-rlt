"""Choose the first-pass norm or the recurrent message blend in one Hopper kernel."""

import torch
from vllm.models.inkling2.nvidia.ops.loop import _blend_rms_norm_kernel, pair_rms_norm
from vllm.models.inkling2.nvidia.ops.norm import rsqrt
from vllm.triton_utils import tl, triton


@triton.jit
def _conv_mix_rstd(raw, eps, D: tl.constexpr, VECS: tl.constexpr, THREADS: tl.constexpr):
    # convMixKernel accumulates four fp32 pairs per eight-channel vector.
    # First sum lanes with its 16..1 xor tree, then add warp sums in order.
    lane = tl.arange(0, triton.next_power_of_2(THREADS))
    even = tl.full((triton.next_power_of_2(THREADS),), 0, tl.float32)
    odd = tl.full((triton.next_power_of_2(THREADS),), 0, tl.float32)
    for v in tl.static_range(VECS):
        for p in tl.static_range(4):
            offset = (v * THREADS + lane) * 8 + 2 * p
            x = tl.load(raw + offset, lane < THREADS, 0)
            y = tl.load(raw + offset + 1, lane < THREADS, 0)
            even = tl.fma(x, x, even)
            odd = tl.fma(y, y, odd)
    total = even + odd
    for bit in tl.static_range(5):
        total += tl.gather(total, lane ^ (16 >> bit), 0)
    sum_sq = tl.full((1,), 0, tl.float32)
    for warp in tl.static_range(THREADS // 32):
        sum_sq += tl.gather(total, tl.arange(0, 1) + warp * 32, 0)
    return rsqrt(tl.div_rn(sum_sq, D) + eps)


@triton.jit
def _compact_blend(
    Dest,
    Message,
    GainForget,
    NormW,
    Out,
    Tags,
    stride_dest,
    stride_w,
    tokens,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    VECS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    SHALLOW_PREFIX: tl.constexpr = 0,
):
    stream, row = tl.program_id(0), tl.program_id(1)
    if tl.load(Tags + row) & 1:
        # The native kernel indexes every operand with the full grid row.
        # Controller intermediates omit the guaranteed first-pass prefix.
        shift = (stream + 1) * SHALLOW_PREFIX * D
        _blend_rms_norm_kernel(
            Dest,
            Message - shift,
            GainForget - 2 * shift,
            NormW,
            Out,
            stride_dest,
            stride_w,
            tokens,
            eps,
            D,
            BLOCK,
        )
    else:
        raw = Dest + stream * stride_dest + row * D
        col = tl.arange(0, BLOCK)
        value = tl.load(raw + col, col < D, 0)
        if NORMALIZE:
            inv = _conv_mix_rstd(raw, eps, D, VECS, D // (8 * VECS))
            weight = tl.load(NormW + stream * stride_w + col, col < D, 0).to(tl.float32)
            value = (value * inv) * weight
        tl.store(Out + (stream * tokens + row) * D + col, value, col < D)


def compact_blend(layer, streams, dest, message, weights, eps, rows, *, normalize, shallow_prefix):
    # Keep the two BF16 GEMMs and the deep-row blend exactly as in layer.blend.
    pair = pair_rms_norm(dest[:, shallow_prefix:], message)
    hidden = torch.bmm(pair, layer.controller_down[streams].transpose(1, 2))
    gain_forget = torch.bmm(
        hidden, layer.controller_gain_forget[streams].transpose(1, 2), out_dtype=torch.float32
    )
    s, tokens, d = dest.shape
    output = message.new_empty((s, tokens, d), dtype=torch.bfloat16)
    # Local attention broadcasts a single native mix over its three streams.
    one_query = s == 1 or dest.stride(0) == 0
    vecs = (2 if (d // 8) % 64 == 0 else 1) if one_query else 3
    _compact_blend[(s, tokens)](
        dest,
        message,
        gain_forget,
        weights,
        output,
        rows,
        dest.stride(0),
        weights.stride(0),
        tokens,
        eps,
        d,
        triton.next_power_of_2(d),
        vecs,
        normalize,
        shallow_prefix,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return output
