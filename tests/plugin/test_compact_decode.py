import pytest
import torch


@pytest.mark.parametrize("offsets,stride", [((0, 0, 0), 8), ((32, 0, 64), 8), ((8, 0, 16), 24)])
def test_stacked_pages_alias_each_depth_without_allocating(offsets, stride):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling_compact_decode import depth_cache_view

    raw = torch.arange(128)
    caches = [raw.as_strided((4, 1, 2, 4), (stride, 8, 4, 1), o) for o in offsets]
    parent, starts, scales = depth_cache_view(caches)
    assert parent.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    for native, start, scale in zip(caches, starts, scales, strict=True):
        for page in range(4):
            assert parent[start + scale * page].data_ptr() == native[page].data_ptr()
    assert depth_cache_view([caches[0], caches[0].clone()]) is None


def test_extensible_commit_updates_captured_bounds_in_place():
    pytest.importorskip("vllm")
    import numpy as np

    from vllm_rlt.models.inkling_compact_decode import CompactDecodeKV

    cache = object.__new__(CompactDecodeKV)
    cache.capacity = np.array([[20, 16], [16, 20]])
    with torch.inference_mode():
        cache.plans = torch.zeros((2, 2, 6), dtype=torch.int64)
        captured = cache.plans[:, :, 3]
    # Worker.extend_kv_cache runs after the inference-mode capture has ended.
    cache.set_committed_blocks(7)
    assert captured.tolist() == [[7, 7], [7, 7]]
    cache.set_committed_blocks(19)
    assert captured.tolist() == [[19, 16], [16, 19]]


@pytest.mark.gpu
def test_page_routing_graph_replays_overlaid_groups_dirty_rows_and_padding():
    from vllm_rlt.models.inkling_compact_decode import _route_decode_pages

    dev = torch.device("cuda")

    def tensor(data, dtype):
        return torch.tensor(data, dtype=dtype, device=dev)

    # Two groups have independent block IDs and different physical table widths.
    a = tensor([[1, 2, 4], [2, 1, 2], [1, 1, 1], [1, 2, 2]], torch.int32)
    b = tensor([[2, 0], [3, 7], [2, 2], [3, 1]], torch.int32)
    ptrs = tensor([a.data_ptr(), b.data_ptr()], torch.uint64)
    strides = tensor([3, 2], torch.int64)
    slots = tensor([[4, 0, 4, -1], [8, 13, 8, 16]], torch.int64)
    plans = tensor(
        [[[0, 0, 1, 4, 4, 3], [1, 4, 1, 4, 4, 2]], [[1, 0, 2, 4, 4, 2], [0, 1, 2, 4, 4, 3]]],
        torch.int64,
    )
    tags = tensor([0, 2, -2, 2], torch.int32)
    lengths = tensor([9, 8, 1, 0], torch.int32)
    tables = torch.zeros((2, 4, 3), dtype=torch.int32, device=dev)
    shifted = torch.empty((2, 4), dtype=torch.int64, device=dev)

    cohorts = torch.empty_like(tags)
    previous = torch.zeros((2, 4), device=dev, dtype=torch.int32)

    def route():
        _route_decode_pages[(2, 4)](
            tags,
            lengths,
            plans,
            ptrs,
            strides,
            slots,
            tables,
            shifted,
            cohorts,
            previous,
            2,
            4,
            3,
            4,
            4,
        )

    route()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        route()
    graph.replay()
    assert tables[0].tolist() == [[1, 2, 0], [7, 0, 0], [0] * 3, [0] * 3]
    assert shifted.tolist() == [[4, 29, -1, -1], [16, -1, -1, -1]]
    tags.copy_(tensor([2, 0, 0, 2], torch.int32))
    lengths.copy_(tensor([1, 1, 0, 6], torch.int32))
    graph.replay()
    assert tables[0].tolist() == [[6, 0, 0], [2, 0, 0], [0] * 3, [7, 5, 0]]
    assert shifted.tolist() == [[24, -1, -1, -1], [12, 25, -1, -1]]


@pytest.mark.gpu
@pytest.mark.parametrize("local", [True, False])
def test_hopper_decode_keeps_subgroup_split_rounding(local):
    from copy import copy
    from dataclasses import replace

    from vllm.models.inkling2.nvidia.attention import Inkling2Attention, Inkling2AttentionMetadata

    from vllm_rlt.models.inkling_sm90_decode import bind_cohort_attention

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper relative attention")
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(18422)

    def random(shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)

    attn = object.__new__(Inkling2Attention)
    torch.nn.Module.__init__(attn)
    attn.num_heads, attn.num_kv_heads, attn.head_dim = 16, 8, 128
    attn.is_local, attn.rel_extent, attn.sliding_window = local, 512, 512
    attn.fp8_kv, attn.scaling = False, 128**-0.5
    counts = (2, 12, 17)
    tokens = 32
    cache = random((65, 8, 64, 256))
    table = torch.randint(
        1, 65, (tokens, 33), dtype=torch.int32, device=device, generator=generator
    )
    lengths = torch.randint(
        257, 2049, (tokens,), dtype=torch.int32, device=device, generator=generator
    )
    starts = torch.arange(tokens + 1, dtype=torch.int32, device=device)
    md = Inkling2AttentionMetadata(tokens, 1, starts, 2048, lengths, table, starts[:tokens])
    q = random((tokens, 16, 128))
    rel = random((tokens + 128, 16, 768))
    gate, sinks = random((tokens, 16 * 128)), random((tokens, 16))
    ref = torch.zeros_like(gate)
    cohorts = torch.zeros_like(lengths)
    start = 0
    for count in counts:
        rows = slice(start, start + count)
        sub = replace(
            md,
            num_actual_tokens=count,
            query_start_loc=starts[: count + 1],
            seq_lens=lengths[rows],
            block_table=table[rows],
        )
        _, _, splits = attn._plan_decode(sub, count)
        assert splits
        attn._decode_attention(
            sub,
            cache,
            q[rows],
            rel[start : start + count + 128],
            gate[rows],
            sinks[rows],
            ref[rows],
            splits,
            count,
        )
        cohorts[rows] = count
        start += count
    view = copy(attn)
    bind_cohort_attention(view, attn, cohorts)
    out = torch.zeros_like(ref)
    view._decode_attention(md, cache, q, rel, gate, sinks, out, 1, tokens)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
