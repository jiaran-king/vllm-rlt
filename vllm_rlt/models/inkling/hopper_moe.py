"""Align short Inkling expert batches for the indexed H20 GEMMs."""

from vllm.models.inkling2.nvidia.ops.moe import combine
from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu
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


def bind_decode_experts(experts):
    native = experts.forward

    def forward(x, routing, quantized, plan, reduce=True, push=None):
        ids, weights, src2dst = routing
        rows = ids.numel()
        backend = experts.humming
        if rows > 4 * backend.num_experts or rows == 0 or not reduce or push is not None:
            return native(x, routing, quantized, plan, reduce, push)
        tile = backend._block_m("w13", rows)
        if tile != backend._block_m("w2", rows):
            return native(x, routing, quantized, plan, reduce, push)
        alignment = align_decode(ids, tile, backend.num_experts)
        gate_up = backend._gemm("w13", x, rows, alignment, ids.size(1), rows)
        activated = swiglu(gate_up, weights, src2dst, experts.gate_cap, experts.up_cap)
        down = backend._gemm("w2", activated, rows, alignment, 1, rows)
        return combine(down, src2dst, ids.size(1), x.dtype)

    experts.forward = forward
