from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def hopper():
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    return torch.Generator(device="cuda").manual_seed(413)


def test_mxfp8_h20_schedule_selects_the_measured_bands_only():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.hopper_tuning import _h20_ranges

    def config(m, n, wn):
        return dict(
            block_shape=(m, n, 64),
            warp_shape=(m, wn, 64),
            mma_type="wgmma",
            use_stream_k=False,
            use_f16_accum=False,
            num_stages=4,
        )

    original = config(40, 256, 64)
    choices = [config(8, 128, 32), config(16, 256, 32), config(16, 256, 64), config(32, 256, 32)]
    tuning = [(i, i + 1, c) for i, c in enumerate(choices)]
    ranges = _h20_ranges(tuning, [(0, 16384, original)], 128, 8, nvfp4=False)
    for tokens, want in (
        (1, original),
        (2, choices[0]),
        (8, choices[0]),
        (16, original),
        (24, choices[1]),
        (32, choices[1]),
        (40, choices[2]),
        (64, choices[2]),
        (127, original),
        (128, choices[3]),
        (192, choices[3]),
        (256, original),
        (384, original),
        (512, choices[3]),
        (1024, choices[3]),
        (1025, original),
    ):
        assert next(c for lo, hi, c in ranges if lo < 8 * tokens <= hi) is want


def test_nvfp4_pipeline_keeps_indexed_gathers_and_the_bf16_accumulation_order():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.hopper_tuning import _nvfp4_pipeline

    decode = dict(
        block_shape=(16, 256, 64),
        warp_shape=(16, 32, 64),
        mma_type="wgmma",
        use_stream_k=False,
        use_f16_accum=False,
        num_ctas_per_sm=3,
        num_sms=78,
        num_stages=4,
        use_tma_a=False,
        use_tma_c=False,
    )
    assert _nvfp4_pipeline(decode, 128, 512, 128, 8, 2304) == {
        **decode,
        "use_warp_spec": True,
        "use_tma": True,
        "use_tma_bs2": False,
    }
    prefill = {**decode, "block_shape": (32, 256, 64), "warp_shape": (32, 32, 64)}
    assert _nvfp4_pipeline(prefill, 4096, 8192, 128, 8, 2304) == {**prefill, "use_warp_spec": True}
    for change in (
        {"use_stream_k": True},
        {"use_f16_accum": True},
        {"warp_shape": (16, 32, 32)},
        {"use_tma_a": True},
    ):
        other = {**decode, **change}
        assert _nvfp4_pipeline(other, 128, 512, 128, 8, 2304) is other


@pytest.mark.gpu
def test_banked_queries_preserve_each_native_fp32_message(hopper):
    tokens = 1
    from vllm.models.inkling2.nvidia.ops.attn_res import attn_res

    from vllm_rlt.models.inkling.hopper_bank import _bank_messages

    # Row gathering can leave a gap between the two contiguous bank blocks.
    storage = torch.randn((2, tokens + 7, 2304), device="cuda", generator=hopper).bfloat16()
    bank = storage[:, 3 : 3 + tokens]
    queries = torch.randn((12, 4, 2304), device="cuda", generator=hopper) * 2304**-0.5
    expected = torch.stack([attn_res(bank[:1], bank[1], None, q, None, 0.0, True) for q in queries])
    actual = _bank_messages(bank, queries)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 31, 64, 192, 1024])
def test_rank64_blend_preserves_both_controller_roundings(hopper, tokens):
    from vllm.models.inkling2.nvidia.ops.loop import blend_rms_norm, pair_rms_norm

    from vllm_rlt.models.inkling.hopper_recurrent import hopper_blend

    def tensor(shape, scale=1.0):
        return torch.randn(shape, device="cuda", generator=hopper) * scale

    width = 2304
    layer = SimpleNamespace(
        controller_down=tensor((4, 64, 2 * width), 0.015).bfloat16(),
        controller_gain_forget=tensor((4, 2 * width, 64), 0.1).bfloat16(),
    )
    for streams, broadcast in ((slice(0, 3), True), (slice(0, 3), False), (slice(3, 4), False)):
        s = streams.stop - streams.start
        dest = tensor((1 if broadcast else s, tokens, width)).expand(s, -1, -1)
        message = tensor((s, tokens, width))
        weight = tensor((1 if broadcast else s, width)).expand(s, -1).bfloat16()
        pair = pair_rms_norm(dest, message)
        h = torch.bmm(pair, layer.controller_down[streams].mT)
        gates = torch.bmm(h, layer.controller_gain_forget[streams].mT, out_dtype=torch.float32)
        expected = blend_rms_norm(dest, message, gates, weight, 1e-6)
        actual = hopper_blend(layer, streams, dest, message, weight, 1e-6)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 8, 31, 64, 256, 1024])
def test_batched_kv_and_dynamic_taps_read_each_stream_and_weight(hopper, tokens):
    from vllm.models.inkling2.nvidia.attention import Inkling2Attention
    from vllm.models.inkling2.nvidia.sconv import Inkling2ShortConv

    from vllm_rlt.models.inkling.hopper_recurrent import project_streams

    def tensor(*shape):
        return torch.randn(shape, device="cuda", generator=hopper, dtype=torch.bfloat16)

    splits = [3072, 384, 3072, 24, 1024, 1024]
    attn = object.__new__(Inkling2Attention)
    torch.nn.Module.__init__(attn)
    attn.is_local = False
    attn.split_sizes = splits
    attn.q_side_splits = [*splits[:4], 0]
    attn.qkvr = SimpleNamespace(weight=tensor(sum(splits), 2304))
    for name in ("k_sconv", "v_sconv"):
        conv = object.__new__(Inkling2ShortConv)
        torch.nn.Module.__init__(conv)
        conv.dynamic = True
        conv.weight_proj = torch.nn.Parameter(tensor(32, 2304), requires_grad=False)
        setattr(attn, name, conv)
    inputs = tensor(3, tokens, 2304)
    expected = project_streams(attn, inputs)
    attn._rlt_batched_kv = True
    actual = project_streams(attn, inputs)
    for want, got in zip(expected, actual, strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.gpu
def test_indexed_humming_projections_are_bitwise_exact_across_row_tiles(hopper):
    import json

    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    from vllm_rlt.models.inkling.hopper_tuning import tune_humming_experts

    if torch.cuda.get_device_properties(0).multi_processor_count != 78:
        pytest.skip("H20 indexed schedules")
    shapes = ((2304, 2304), (2304, 1152))
    weights = {}
    for name, (n, k) in zip(("w13", "w2"), shapes, strict=True):
        weights[name] = (
            torch.randint(
                256, (128, n, k // 2), dtype=torch.uint8, device="cuda", generator=hopper
            ),
            torch.full((128, n, k // 16), 0.125, device="cuda", dtype=torch.float8_e4m3fn),
            torch.ones(128, device="cuda"),
        )
    backend = HummingExperts(weights, shapes, nvfp4=True)
    experts = SimpleNamespace(humming=backend, ep_size=1, nvfp4=True, shapes=shapes, topk=8)
    native = dict(backend.tunings)
    tune_humming_experts(experts, h20=False)
    before = dict(backend.tunings)
    backend.tunings = native
    tune_humming_experts(experts, h20=True)
    after = dict(backend.tunings)
    for rows, expected in (
        (8, (8, 128, 5 if torch.cuda.get_device_name() == "NVIDIA H20-3e" else 4)),
        (16, (8, 128, 5)),
        (256, (16, 256, 4)),
        (64 * 8, (16, 256, 4)),
        (1024, (24, 256, 4)),
        (8192, (32, 256, 4)),
    ):
        for ranges in after.values():
            config = next(c for lo, hi, c in ranges if lo < rows <= hi)
            assert (*config["block_shape"][:2], config["num_stages"]) == expected
            if torch.cuda.get_device_name() == "NVIDIA H20-3e":
                if rows == 8:
                    assert config["num_sms"] * config["num_ctas_per_sm"] == 144
                assert config.get("use_warp_spec", False) == (rows >= 256)
                assert config.get("use_tma", False) == (256 <= rows <= 4096)
    for tokens in (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 128, 192, 256, 384, 512, 768, 1024):
        # A hot subset and a padded last token exercise sorting and both tails.
        ids = torch.randint(32, (tokens, 8), device="cuda", dtype=torch.int32, generator=hopper)
        if tokens > 1:
            ids[-1].fill_(-1)
        valid = ids.reshape(-1) >= 0
        rows = ids.numel()
        for name, (_, k) in zip(("w13", "w2"), shapes, strict=True):
            topk = 8 if name == "w13" else 1
            x = torch.randn(
                (rows // topk, k), device="cuda", dtype=torch.bfloat16, generator=hopper
            )
            outputs = []
            for table in (before, after):
                backend.tunings[name] = table[name]
                backend.tuning_strs[name] = json.dumps(table[name])
                alignment = moe_align_block_size(
                    ids, backend._block_m(name, rows), 128, ignore_invalid_experts=True
                )
                outputs.append(backend._gemm(name, x, rows, alignment, topk, rows)[valid])
            assert torch.isfinite(outputs[0]).all()
            assert torch.equal(outputs[0].view(torch.int16), outputs[1].view(torch.int16))


@pytest.mark.gpu
def test_live_routes_reuse_one_kernel_across_source_strides_and_row_counts(hopper):
    from vllm_rlt.models.inkling.core_routes import CoreRoutes, _route_live_rows, route_live_rows

    hidden = 2304
    cache = _route_live_rows.device_caches[torch.cuda.current_device()][0]
    keys = None
    # Alongside W7's pitches, cover singleton, aligned and unaligned counts
    # on both lanes. These select distinct Triton integer keys by default.
    for stride, continuing, terminal, width in (
        (36_864, 2, 2, 3),
        (147_456, 1, 15, 16),
        (1_769_472, 16, 1, 16),
        (147_456, 16, 16, 32),
    ):
        live = continuing + terminal
        order = sorted(range(live), key=lambda row: row % 2)
        crows, trows = sorted(order[:continuing]), sorted(order[continuing:])
        offsets = [None] * live
        for lane, indices in enumerate((crows, trows)):
            for dst, src in enumerate(indices):
                offsets[src] = (src, dst, lane)
        routes = CoreRoutes(
            ([], []),
            (continuing, terminal),
            torch.tensor(offsets, device="cuda", dtype=torch.int32).flatten(),
        )
        rows = torch.arange(live, device="cuda", dtype=torch.int32)
        reference = torch.randn((3, live, hidden), device="cuda", generator=hopper).bfloat16()

        def pitched(values):
            out = torch.empty_strided(
                values.shape, (stride, hidden, 1), device="cuda", dtype=values.dtype
            )
            return out.copy_(values)

        stack = pitched(reference)
        old_inputs = pitched(-reference[:2])
        inputs = pitched(reference[:2] + 1)
        state = SimpleNamespace(
            stack=stack, prelude=reference[2], inputs=old_inputs, bank=True, prelude_blocks=1
        )
        cstack, cp, ci, bank, tstack, tp, ti = route_live_rows(
            state, 2, inputs, routes, rows, width
        )
        if keys is None:
            keys = set(cache)
        else:
            assert set(cache) == keys
        for output, expected in (
            (cstack[0, :continuing], stack[0, crows]),
            (cstack[1, :continuing], state.prelude[crows]),
            (cp[:continuing], state.prelude[crows]),
            (ci[:, :continuing], old_inputs[:, crows]),
            (bank[0, :continuing], stack[2, crows]),
            (tstack, stack[:, trows]),
            (tp, state.prelude[trows]),
            (ti, inputs[:, trows]),
        ):
            assert torch.equal(output, expected)
        for padding in (
            cstack[:2, continuing:],
            cp[continuing:],
            ci[:, continuing:],
            bank[:, continuing:],
        ):
            assert torch.count_nonzero(padding) == 0


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 3, 15, 24, 32, 64])
def test_decode_alignment_preserves_routed_rows_and_tile_padding(hopper, tokens):
    from vllm_rlt.models.inkling.hopper_moe import align_decode

    experts, topk = 128, 8
    # A common hot expert spans tiles. The remaining slots can move to
    # different experts each replay, including an entirely padded batch.
    ids = torch.randint(experts, (tokens, topk), device="cuda", dtype=torch.int32, generator=hopper)
    ids[:, 0] = 0
    for tile in (8, 16):
        for mask in (False, True):
            routed = ids.masked_fill(torch.arange(tokens, device="cuda")[:, None] % 3 == 2, -1)
            if mask:
                routed.fill_(-1)
            sorted_ids, expert_ids, total = align_decode(routed, tile, experts)
            expected_rows, expected_experts = [], []
            by_expert = [[] for _ in range(experts)]
            for row, expert in enumerate(routed.flatten().tolist()):
                if expert >= 0:
                    by_expert[expert].append(row)
            for expert, rows in enumerate(by_expert):
                expected_experts.extend([expert] * ((len(rows) + tile - 1) // tile))
                expected_rows.extend(rows + [routed.numel()] * (-len(rows) % tile))
            assert total.item() == len(expected_rows)
            assert sorted_ids[: len(expected_rows)].tolist() == expected_rows
            assert expert_ids[: len(expected_experts)].tolist() == expected_experts


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 16, 32, 64])
def test_softcap_preserves_native_fp32_vocabulary_logits(hopper, tokens):
    from vllm.models.inkling2.nvidia.model import Inkling2LogitsProcessor

    from vllm_rlt.models.inkling.hopper_logits import bind_logits_softcap

    processor = object.__new__(Inkling2LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.head_dtype = torch.float32
    processor.org_vocab_size = 200058
    processor.soft_cap = 30.0
    processor.scale = 1.0
    processor.logits_as_input = False
    processor._apply_head = lambda head, hidden, bias: hidden
    head = SimpleNamespace(tp_size=1)
    logits = torch.randn((tokens, 201024), device="cuda", generator=hopper) * 24
    logits[0, :6] = logits.new_tensor([0.0, -0.0, float("inf"), -float("inf"), 30.0, -30.0])
    native = processor.forward
    bind_logits_softcap(processor)
    assert processor.forward.__func__ is not native.__func__
    for skip_gather in (False, True):
        expected = native(head, logits, skip_gather=skip_gather)
        actual = processor(head, logits, skip_gather=skip_gather)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_humming_alignment_and_residency_match_the_gemm_at_tile_boundaries():
    import json

    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    from vllm_rlt.models.inkling.hopper_tuning import tune_humming_experts

    def policy(m, k):
        return {
            "block_shape": (m, 256, k),
            "warp_shape": (m, 64, k),
            "mma_type": "wgmma",
            "use_stream_k": False,
            "use_f16_accum": False,
            "num_ctas_per_sm": 3,
            "num_sms": 78,
        }

    h = object.__new__(HummingExperts)
    h.num_experts = 128
    h.tunings = {
        "w13": [(0, 4096, policy(40, 64)), (4096, 16384, policy(64, 64))],
        "w2": [(0, 4096, policy(40, 32)), (4096, 16384, policy(64, 64))],
    }
    h.configs = dict.fromkeys(h.tunings, SimpleNamespace(shape_n=2304))
    h.tuning_strs = {name: json.dumps(ranges) for name, ranges in h.tunings.items()}
    tune_humming_experts(SimpleNamespace(humming=h, ep_size=1), h20=False)

    for name, expected in (("w13", [40, 40, 40, 64]), ("w2", [40, 64, 64, 64])):
        serialized = json.loads(h.tuning_strs[name])
        resident = [
            next(c for lo, hi, c in serialized if lo < rows <= hi)["num_ctas_per_sm"]
            for rows in (17, 18)
        ]
        assert resident == [2, 3]
        for rows, width in zip((4096, 4097, 8192, 8193), expected, strict=True):
            gemm = next(config for lo, hi, config in serialized if lo < rows <= hi)
            assert h._block_m(name, rows) == gemm["block_shape"][0] == width


@pytest.mark.parametrize(
    "setting", ["no_backend", "ep", "stream_src", "stream_dst", "fp16_src", "fp16_dst"]
)
def test_humming_retains_stock_m_tile_outside_validated_settings(setting):
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    from vllm_rlt.models.inkling.hopper_tuning import tune_humming_experts

    if setting == "no_backend":
        assert not tune_humming_experts(object(), h20=True)
        return

    def config(m, src):
        return dict(
            block_shape=(m, 256, 64),
            warp_shape=(m, 64, 64),
            mma_type="wgmma",
            use_stream_k=setting == ("stream_src" if src else "stream_dst"),
            use_f16_accum=setting == ("fp16_src" if src else "fp16_dst"),
            num_ctas_per_sm=2,
            num_sms=78,
        )

    h = object.__new__(HummingExperts)
    orig = config(64, False)
    h.num_experts = 128
    h.tunings = {"w13": [(0, 4096, config(40, True)), (4096, 16384, orig)]}
    h.tuning_strs = {}
    tune_humming_experts(SimpleNamespace(humming=h, ep_size=2 if setting == "ep" else 1), h20=False)
    at_boundary = next(cfg for lo, hi, cfg in h.tunings["w13"] if lo < 8192 <= hi)
    assert at_boundary is orig


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [1, 7, 32, 64])
def test_decode_router_preserves_ties_weights_padding_and_singleton_tiles(hopper, tokens):
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

    from vllm_rlt.models.inkling.hopper_moe import _route_decode, align_decode

    weight = torch.randn((128, 2304), device="cuda", dtype=torch.bfloat16, generator=hopper)
    x = torch.randn((tokens, 2304), device="cuda", dtype=torch.bfloat16, generator=hopper)
    x[0].zero_()
    gate = SimpleNamespace(weight=weight, bias=torch.zeros(128, device="cuda"), route_scale=1.25)
    bounds = torch.tensor([0, 128], device="cuda", dtype=torch.int32)
    for padding in (None, torch.arange(tokens, device="cuda") % 3 == 0):
        expected = select_experts(x, weight, gate.bias, 8, gate.route_scale, bounds, padding)
        ids, weights, mapping, alignment = _route_decode(x, gate, padding, 16)
        for got, want in zip((ids, weights, mapping), expected, strict=True):
            assert torch.equal(got.view(torch.int32), want.view(torch.int32))
        if tokens == 1:
            sorted_ids, experts, count = alignment
            want_sorted, want_experts, want_count = align_decode(expected[0], 16, 128)
            live = want_count.item()
            assert count.item() == live
            assert torch.equal(sorted_ids[:live], want_sorted[:live])
            assert torch.equal(experts[: live // 16], want_experts[: live // 16])
        else:
            assert alignment is None


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [8, 128, 129, 512])
def test_weighted_swiglu_preserves_interleaving_caps_and_bf16_rounding(hopper, tokens):
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import swiglu

    from vllm_rlt.models.inkling.hopper_moe import _activate

    rows = tokens * 8
    gate_up = torch.randn((rows, 2304), device="cuda", generator=hopper).mul_(12).bfloat16()
    weights = torch.rand(rows, device="cuda", generator=hopper)
    mapping = torch.arange(rows, device="cuda", dtype=torch.int32)
    mapping[::9] = -1
    caps = SimpleNamespace(gate_cap=4.0, up_cap=25.0)
    expected = swiglu(gate_up, weights, mapping, caps.gate_cap, caps.up_cap)
    actual = _activate(gate_up, weights, mapping, caps)
    valid = mapping >= 0
    assert torch.equal(actual[valid].view(torch.int16), expected[valid].view(torch.int16))


def test_hopper_moe_delegates_special_calls_and_checks_the_router_abi(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.moe import Inkling2MoE

    from vllm_rlt.models.inkling import hopper_moe

    moe = object.__new__(Inkling2MoE)
    torch.nn.Module.__init__(moe)
    moe.gate = SimpleNamespace(
        topk=8, weight=torch.empty(128, 2304, dtype=torch.bfloat16), bias=torch.empty(128)
    )
    capture = SimpleNamespace(capture_fn=None)
    moe.routing_captures = [capture]
    moe.experts = SimpleNamespace(
        humming=SimpleNamespace(_block_m=lambda side, n: 8 if side == "w13" else 16), topk=8
    )
    marker = object()

    def native(x, reduce=True, push=None, lora=None, pass_idx=0):
        return x, reduce, push, lora, pass_idx

    moe.forward = native
    kernel = SimpleNamespace(arg_names=[])
    monkeypatch.setattr(hopper_moe, "_k_group_kernel", kernel)
    hopper_moe.bind_hopper_moe(moe)
    assert moe.forward is native
    kernel.arg_names = ["X", "W", "Y", "M", "N", "K", "BM", "BN", "SPLIT"]
    hopper_moe.bind_hopper_moe(moe)
    assert moe.forward is not native
    x = SimpleNamespace(is_cuda=True, ndim=2, shape=(32, 2304), dtype=torch.bfloat16)
    for reduce, push, lora in ((False, None, None), (True, marker, None), (True, None, marker)):
        assert moe(x, reduce, push, lora) == (x, reduce, push, lora, 0)
    assert moe(x) == (x, True, None, None, 0)  # The two projections require different tiles.
    moe.experts.humming._block_m = lambda side, n: 16
    capture.capture_fn = marker
    assert moe(x) == (x, True, None, None, 0)
    capture.capture_fn = None
    x.dtype = torch.float32
    assert moe(x) == (x, True, None, None, 0)
