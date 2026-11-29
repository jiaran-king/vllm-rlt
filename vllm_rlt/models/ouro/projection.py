"""Preserve the native 128-row BF16 down projection's split-K accumulation."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _sum_down_partials(First, Second, Third, Output, count, tile: tl.constexpr):
    offset = tl.program_id(0) * tile + tl.arange(0, tile)
    mask = offset < count
    first = tl.load(First + offset, mask, 0.0)
    second = tl.load(Second + offset, mask, 0.0)
    third = tl.load(Third + offset, mask, 0.0)
    tl.store(Output + offset, (first + second) + third, mask)


def batch_down(hidden, weight):
    # For 128x5632 times 5632x2048 on H20-3e, cuBLASLt divides 88
    # K tiles of width 64 across three CTAs. Round once after their FP32 sum.
    widths = (1920, 1920, 1792)
    partials = [
        torch.mm(x, w.T, out_dtype=torch.float32)
        for x, w in zip(hidden.split(widths, dim=1), weight.split(widths, dim=1), strict=True)
    ]
    output = hidden.new_empty((hidden.size(0), weight.size(0)))
    _sum_down_partials[(triton.cdiv(output.numel(), 1024),)](
        *partials, output, output.numel(), 1024
    )
    return output
