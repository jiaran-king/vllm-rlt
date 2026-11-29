"""Fuse Ouro decode residuals while preserving both native BF16 rounding points."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _normalize(row, weight, eps: tl.constexpr):
    # Match the native width-2048 RMSNorm. Each lane sums eight consecutive
    # squares, each warp reduces in ascending strides, then lane zero sums the warps.
    lanes = tl.arange(0, 256)
    partial = tl.full((256,), 0, tl.float32)
    for column in tl.static_range(8):
        x = tl.gather(row, lanes * 8 + column, 0)
        partial = tl.fma(x, x, partial)
    for bit in tl.static_range(5):
        partial += tl.gather(partial, lanes ^ (1 << bit), 0)
    warps = tl.gather(partial, tl.arange(0, 8) * 32, 0)
    total = tl.full((1,), 0, tl.float32)
    for warp in tl.static_range(8):
        total += tl.gather(warps, tl.full((1,), warp, tl.int32), 0)
    inv = tl.rsqrt(total * (1.0 / 2048) + eps)
    return (row * inv * weight).to(tl.bfloat16)


@triton.jit
def _residual_norm(
    X,
    Residual,
    Weight,
    NextWeight,
    Output,
    Normalized,
    eps: tl.constexpr,
    next_eps: tl.constexpr,
    again: tl.constexpr,
):
    row = tl.program_id(0)
    dim = tl.arange(0, 2048)
    x = tl.load(X + row * 2048 + dim).to(tl.float32)
    weight = tl.load(Weight + dim).to(tl.float32)
    branch = _normalize(x, weight, eps)
    skip = tl.load(Residual + row * 2048 + dim).to(tl.float32)
    res = (branch.to(tl.float32) + skip).to(tl.bfloat16)
    tl.store(Output + row * 2048 + dim, res)
    if again:
        w2 = tl.load(NextWeight + dim).to(tl.float32)
        norm = _normalize(res.to(tl.float32), w2, next_eps)
        tl.store(Normalized + row * 2048 + dim, norm)


def residual_norm(x, res, norm, following=None):
    out = torch.empty_like(x)
    y = None if following is None else torch.empty_like(x)
    _residual_norm[(x.size(0),)](
        x,
        res,
        norm.weight,
        None if following is None else following.weight,
        out,
        y,
        norm.variance_epsilon,
        0 if following is None else following.variance_epsilon,
        following is not None,
        num_warps=8,
    )
    return out, y
