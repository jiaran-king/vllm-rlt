from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("offsets,stride", [((0, 0, 0), 8), ((32, 0, 64), 8), ((8, 0, 16), 24)])
def test_stacked_pages_alias_each_depth_without_allocating(offsets, stride):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.compact_kv import depth_cache_view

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

    from vllm_rlt.models.inkling.compact_kv import CompactDecodeKV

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
    from vllm_rlt.models.inkling.compact_kv import _route_decode_pages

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
@pytest.mark.parametrize(
    ("counts", "tokens", "minimum"),
    [((2, 12, 17), 32, 1), ((8, 8, 15), 32, 8), ((16, 16, 31), 64, 16)],
)
def test_hopper_decode_keeps_subgroup_split_rounding(local, counts, tokens, minimum):
    from copy import copy
    from dataclasses import replace

    from vllm.models.inkling2.nvidia.attention import Inkling2Attention, Inkling2AttentionMetadata

    from vllm_rlt.models.inkling.sm90_attention import bind_cohort_attention, cohort_floor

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
    handle = cohort_floor.set(minimum)
    try:
        view._decode_attention(md, cache, q, rel, gate, sinks, out, 1, tokens)
    finally:
        cohort_floor.reset(handle)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("width", "native_queries"), [(2304, 1), (2304, 3), (4608, 1), (4608, 3)])
@pytest.mark.parametrize("shallow_prefix", [0, 16])
def test_compact_blend_matches_native_mix_and_message_rows(width, native_queries, shallow_prefix):
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.ops.loop import blend_rms_norm
    from vllm.triton_utils import triton

    from vllm_rlt.models.inkling.compact_blend import _compact_blend
    from vllm_rlt.models.inkling.piecewise import _CompactMix

    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("Hopper compact decode")
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(27)
    tokens = 32

    def random(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=gen)

    stack = random((2, tokens, width), torch.bfloat16)
    x = random((tokens, width), torch.bfloat16)
    queries = random((native_queries, width), torch.float32) * width**-0.5
    weight = random((native_queries, width), torch.bfloat16)
    mix = _CompactMix(x, torch.arange(tokens, device=device))
    raw = mix(x, stack, None, queries, None).expand(3, -1, -1)
    normalized = mix(x, stack, None, queries, SimpleNamespace(weight=weight, eps=1e-6))
    weights = weight.expand(3, -1)
    message = random(raw.shape, torch.float32)
    gain = random((3, tokens, 2 * width), torch.float32)
    tags = torch.arange(tokens, device=device) % 2
    tags[:shallow_prefix] = 0
    expected = torch.where(
        tags.bool()[None, :, None], blend_rms_norm(raw, message, gain, weights, 1e-6), normalized
    )
    out = torch.empty_like(expected)
    vecs = (2 if (width // 8) % 64 == 0 else 1) if native_queries == 1 else 3
    _compact_blend[(3, tokens)](
        raw,
        message[:, shallow_prefix:].contiguous(),
        gain[:, shallow_prefix:].contiguous(),
        weights,
        out,
        tags,
        raw.stride(0),
        weights.stride(0),
        tokens,
        1e-6,
        width,
        triton.next_power_of_2(width),
        vecs,
        True,
        shallow_prefix,
        num_warps=8,
        enable_fp_fusion=False,
    )
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def test_full_compact_result_retires_its_incoming_ordinary_frame(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop import LoopOp, LoopSpan
    from vllm_rlt.models.inkling import adapter as inkling_adapter
    from vllm_rlt.models.inkling import compact_decode as inkling_compact_decode
    from vllm_rlt.models.inkling import state as inkling_state
    from vllm_rlt.worker.loop_state import LoopExecution

    stack = torch.zeros(4, 2, 4, dtype=torch.bfloat16)
    frame = inkling_state._InklingState(stack, stack[0], stack[:1].float(), stack[1:2], 0, 0)
    states = {}
    spans = tuple(LoopSpan(str(i), 0, 1, i + 1, last_core=True) for i in range(2))
    frame.store_rows(spans, states, copy=False, keep_frame=True)

    def replay(variant, step, fn, output_stack, *args, **kwargs):
        output_stack.fill_(11)
        return torch.full((1, 2, 4), 7, dtype=stack.dtype), stack[:1].float()

    step = LoopExecution(LoopOp.CORE, spans, states, {}, SimpleNamespace(run=replay))
    step.ordered = spans
    step.model_payload = inkling_state.InklingExecution(
        compact_decode=SimpleNamespace(plans=torch.empty(1, 3))
    )
    adapter = SimpleNamespace(model=SimpleNamespace(loop_core=range(1), block_size=1))
    monkeypatch.setattr(
        inkling_compact_decode, "async_tensor_h2d", lambda data, *, device: torch.as_tensor(data)
    )
    inkling_compact_decode.execute_compact_core(adapter, step, torch.arange(2), None)
    restored = inkling_adapter.LoopInklingForConditionalGeneration._take_state(adapter, step)
    assert restored.num_blocks == 1
    assert restored.bank is None
    assert restored.stack[:2].eq(11).all() and restored.inputs.eq(7).all()


def test_full_route_declines_unresolved_cache_name():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.compact_kv import CompactDecodeKV

    cache = torch.ones(2, 1, 4, 4)
    layer = SimpleNamespace(
        attn=SimpleNamespace(_pass_cache=lambda depth: ("absent", cache)),
        conv_states=[SimpleNamespace(prefix="conv", kv_cache=cache)],
    )
    runner = SimpleNamespace(
        block_tables=object(),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(layer_names=["conv"], block_size=4)]
        ),
        get_model=lambda: SimpleNamespace(
            model=SimpleNamespace(layers=[layer], loop_core=range(1))
        ),
    )
    assert CompactDecodeKV.from_runner(runner) is None


def test_piecewise_declines_non_bf16_conv_before_consuming_live_state(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.core.loop import LoopOp, LoopSpan
    from vllm_rlt.models.inkling import compact_decode
    from vllm_rlt.models.inkling.state import InklingExecution
    from vllm_rlt.worker.loop_state import LoopExecution

    layers = [
        SimpleNamespace(conv_states=[SimpleNamespace(kv_cache=torch.empty(2, dtype=torch.float16))])
    ]
    adapter = SimpleNamespace(model=SimpleNamespace(layers=layers, loop_core=range(1)))
    span = LoopSpan("a", 7, 1, 0)
    live = object()
    step = LoopExecution(
        LoopOp.CORE, (span,), {"a": {7: live}}, {}, SimpleNamespace(can_run_compact=lambda _: True)
    )
    step.ordered = (span,)
    step.model_payload = InklingExecution(core_group_metadata=({},))
    monkeypatch.setattr(compact_decode, "_eager_compact_core", lambda a, s, p, t: s.state["a"][7])
    assert compact_decode.execute_compact_core(adapter, step, torch.tensor([7]), None) is live


def test_ordinary_inkling_loads_without_optional_compact_kernels():
    pytest.importorskip("vllm")
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import sys
        from types import SimpleNamespace as NS
        from vllm_rlt.core.loop import LoopOp, LoopSpan
        # Simulate a changed private kernel at the plugin import boundary.
        from vllm.models.inkling2.nvidia.ops import loop as native_loop
        del native_loop._blend_rms_norm_kernel
        from vllm_rlt.models.inkling_plugin import LoopInklingForConditionalGeneration as Model
        from vllm_rlt.models.inkling.core_routes import balanced_cohort_floor
        assert balanced_cohort_floor(32, 3) == 8
        assert "vllm_rlt.models.inkling.compact_decode" not in sys.modules
        assert "vllm_rlt.models.inkling.sm90_attention" not in sys.modules
        runner = NS(_compact_mixed_core=True, fast_prefill=None, _can_reuse_inputs=lambda _:True,
                    _mixed_core=True, _packed_prefill=False,
                    vllm_config=NS(kv_transfer_config=None),
                    _merge_decode_core=False, _merge_prefill_core=False, _decode_state_slots=False)
        spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 8, 1, 1))
        plan = NS(op=LoopOp.CORE, spans=spans, scheduled_spec_decode_tokens={})
        groups = Model.execution_groups(runner, plan)
        assert [g.spans for g in groups] == [(spans[0],), (spans[1],)]
        assert all(not g.compact for g in groups)
    """)
    subprocess.run([sys.executable, "-c", script], check=True)
