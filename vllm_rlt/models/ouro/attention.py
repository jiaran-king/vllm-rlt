"""Paired Triton split-KV segments for BF16 single-query SM90 attention."""

from vllm.triton_utils import tl, triton


@triton.jit
def _sum_mma_row(probabilities):
    # Native MMA m16n8k16 assigns adjacent columns to a lane. Its FP32
    # sum combines column distances 1, 4, 2 and finally the two 8-column tiles.
    even, odd = tl.split(tl.reshape(probabilities, (2, 8, 2)))
    pairs = tl.reshape(even + odd, (2, 2, 2, 2))
    low, high = tl.split(tl.permute(pairs, (0, 1, 3, 2)))
    low, high = tl.split(low + high)
    low, high = tl.split(low + high)
    return low + high


@triton.jit
def _decode_attention_segments(
    Q,
    Cache,
    Table,
    Lengths,
    Starts,
    Partials,
    Maxima,
    Sums,
    q_stride: tl.constexpr,
    head_stride: tl.constexpr,
    page_stride: tl.constexpr,
    kv_head_stride: tl.constexpr,
    token_stride: tl.constexpr,
    table_stride: tl.constexpr,
    page_size: tl.constexpr,
    scale: tl.constexpr,
):
    sequence = tl.program_id(0)
    head = tl.program_id(1)
    first_segment = 2 * tl.program_id(2)
    row = tl.load(Starts + sequence)
    length = tl.load(Lengths + sequence)
    if tl.load(Starts + sequence + 1) == row or length <= 0:
        return
    tiles = tl.cdiv(length, 16)
    per_segment = tl.cdiv(tiles, 16)
    if first_segment * per_segment >= tiles:
        return

    dim = tl.arange(0, 128)
    cols = tl.arange(0, 32)
    rows = tl.arange(0, 16)
    query = tl.load(Q + row * q_stride + head * head_stride + dim)
    query = tl.broadcast_to(query[None, :], (16, 128))
    maxima = tl.full((2,), float("-inf"), tl.float32)
    sums = tl.full((2,), 1, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    for tile in range(per_segment):
        pos = ((first_segment + cols // 16) * per_segment + tile) * 16 + cols % 16
        page = tl.load(Table + sequence * table_stride + pos // page_size, pos < length, 0)
        offsets = (
            page.to(tl.int64) * page_stride
            + head * kv_head_stride
            + (pos % page_size) * token_stride
        )
        ptr = Cache + offsets[:, None] + dim[None, :]
        key = tl.load(ptr, pos[:, None] < length, 0)
        value = tl.load(ptr + 128, pos[:, None] < length, 0)
        scores = tl.dot(query, tl.trans(key)) * scale
        scores = tl.reshape(tl.gather(scores, tl.full((1, 32), 0, tl.int32), 0), (2, 16))
        scores = tl.where(tl.reshape(pos < length, (2, 16)), scores, float("-inf"))
        next_max = tl.maximum(maxima, tl.max(scores, 1))
        shift = tl.where(next_max > float("-inf"), next_max, 0.0)
        probabilities = tl.exp(scores - shift[:, None])
        alpha = tl.exp(maxima - shift)
        sums = sums * alpha + _sum_mma_row(probabilities)
        maxima = next_max
        # Each MMA output row selects just its own 16 original values.
        weights = tl.where(
            rows[:, None] == cols[None, :] // 16, tl.reshape(probabilities, (32,))[None, :], 0.0
        ).to(query.dtype)
        acc = acc * tl.gather(alpha, rows % 2, 0)[:, None] + tl.dot(weights, value)

    start = (row * 16 + head) * 16 + first_segment
    tl.store(Maxima + start + tl.arange(0, 2), maxima)
    tl.store(Sums + start + tl.arange(0, 2), sums)
    tl.store(Partials + (start + rows[:, None]) * 128 + dim[None, :], acc, rows[:, None] < 2)


def decode_attention(query, cache, metadata, output, scale):
    from vllm.v1.attention.ops.triton_unified_attention import reduce_segments

    lengths, starts, table = metadata.seq_lens, metadata.query_start_loc, metadata.block_table
    partials = metadata.softmax_segm_output
    maxima, sums = metadata.softmax_segm_max, metadata.softmax_segm_expsum
    _decode_attention_segments[(lengths.numel(), 16, 8)](
        query,
        cache,
        table,
        lengths,
        starts,
        partials,
        maxima,
        sums,
        query.stride(0),
        query.stride(1),
        *cache.stride()[:3],
        table.stride(0),
        cache.size(2),
        scale,
        num_warps=1,
    )
    reduce_segments[(query.size(0), 16)](
        output_ptr=output,
        segm_output_ptr=partials,
        segm_max_ptr=maxima,
        segm_expsum_ptr=sums,
        seq_lens_ptr=lengths,
        num_seqs=lengths.numel(),
        num_query_heads=16,
        out_scale_inv=1.0,
        output_stride_0=output.stride(0),
        output_stride_1=output.stride(1),
        block_table_stride=table.stride(0),
        TILE_SIZE=16,
        HEAD_SIZE=128,
        HEAD_SIZE_PADDED=128,
        query_start_len_ptr=starts,
        BLOCK_Q=16,
        NUM_SEGMENTS_PER_SEQ=16,
        USE_FP8=False,
    )


def supported_metadata(metadata):
    return (
        metadata is not None
        and metadata.max_query_len == 1
        and metadata.causal is True
        and metadata.num_par_softmax_segments == 16
        and metadata.seq_lens.numel() <= metadata.seq_threshold_3D
        and metadata.mm_prefix_range_tensor is None
        and metadata.rswa_prefix_lens is None
    )
