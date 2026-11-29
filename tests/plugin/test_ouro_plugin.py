from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop import LoopOp, LoopSpan
from vllm_rlt.worker.loop_state import LoopExecution, loop_execution


def test_prefill_and_gate_keep_each_requests_rows(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import model as ouro

    ctx = SimpleNamespace(slot_mapping={"cache": torch.arange(4)})
    monkeypatch.setattr(ouro, "get_forward_context", lambda: ctx)
    fills = []
    monkeypatch.setattr(
        ouro,
        "backfill_kv",
        lambda cache, k, v: fills.append((cache, ctx.slot_mapping["cache"].tolist())),
    )
    model = object.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=3)
    model._exit_kv = None
    model.model = SimpleNamespace(
        embed_input_ids=lambda ids: ids.float().unsqueeze(-1),
        early_exit_gate=lambda h: h,
        layers=[SimpleNamespace(pass_caches=["d1", "d2"])],
    )
    model._run_pass = lambda pos, h, depth, *, capture_kv, prefill_sizes: (
        h + depth,
        [(h, h)] if capture_kv else [],
    )
    spans = (
        LoopSpan("prompt", 0, 2, 0, prefill=True),
        LoopSpan("exit", 5, 1, 0, exit_threshold=0.35),
        LoopSpan("continue", 7, 1, 0, exit_threshold=0.2, min_loops=2),
    )
    states = {}

    def submit(spans, ids):
        step = LoopExecution(LoopOp.CORE, spans, states, {})
        step.ordered = spans
        token = loop_execution.set(step)
        try:
            result = model(torch.tensor(ids), torch.arange(len(ids)))
        finally:
            loop_execution.reset(token)
        return result.flatten().tolist(), step.exit_depths

    assert submit(spans, [4, 5, 1, 0]) == ([4, 5, 1, 0], {"exit": 0})
    assert fills == [("d1", [-1, -1, 2, -1]), ("d2", [-1, -1, 2, -1])]
    assert ctx.slot_mapping["cache"].tolist() == [0, 1, 2, 3]
    # A different row order and membership on the next depth must restore by ID.
    ctx.slot_mapping = {"cache": torch.arange(3)}
    continued = (replace(spans[2], depth=1), replace(spans[0], depth=1))
    assert submit(continued, [8, 8, 8]) == ([1, 5, 6], {"continue": 1})
    assert fills[-1] == ("d2", [0, -1, -1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("device_gate", [False, True])
def test_sampling_one_exit_preserves_continuing_rows(monkeypatch, device, device_gate):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.input_batch import post_update
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_model_runner import LoopModelRunner

    runner = object.__new__(LoopModelRunner)
    runner.model = SimpleNamespace(rlt_core_samples=True)
    runner._prepared_batch = None
    spans = (
        LoopSpan("continuing", 0, 4, 2, prefill=True),
        LoopSpan("exit", 7, 1, 2, exit_threshold=0.35),
    )
    ids = torch.tensor([[13], [14]], dtype=torch.int64, device=device)
    counts = torch.ones(2, dtype=torch.int32, device=device)
    rejected = torch.zeros_like(counts)
    offsets = torch.tensor([0, 4, 5], dtype=torch.int32, device=device)
    slots = torch.tensor([1, 0], dtype=torch.int32, device=device)
    computed = torch.tensor([7, 0], dtype=torch.int32, device=device)
    last = torch.zeros(2, dtype=torch.int64, device=device)
    history = torch.zeros((2, 12), dtype=torch.int32, device=device)
    lengths = torch.tensor([8, 4], dtype=torch.int32, device=device)
    monkeypatch.setattr(GPUModelRunner, "sample", lambda *_: (object(), counts, rejected))

    def post(self, idx, tokens, num, rej, query, draft):
        if device == "cuda":
            post_update(idx, computed, last, None, tokens, num, rej, query, history, lengths)
        return idx.tolist()

    monkeypatch.setattr(GPUModelRunner, "postprocess_sampled", post)
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.ordered = spans
    if device_gate:
        step.model_payload = SimpleNamespace(sample_mask=torch.tensor([False, True], device=device))
    else:
        step.exit_depths["exit"] = 2
    handle = loop_execution.set(step)
    try:
        _, sampled, rej = runner.sample(None, None, None)
        assert sampled.tolist() == [0, 1]
        assert runner.postprocess_sampled(slots, ids, sampled, rej, offsets) == [-1, 0]
    finally:
        loop_execution.reset(handle)
    if device == "cuda":
        assert computed.tolist() == [8, 0]
        assert lengths.tolist() == [9, 4]
        assert last.tolist() == [14, 0]
        assert history[0, 8].item() == 14
        assert not history[1].any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_batched_prefill_uses_each_prompts_dense_projection_shape(device):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro.layer import _OuroLayer

    weight = torch.randn(128, 256, dtype=torch.bfloat16, device=device)
    hidden = torch.randn(25, 256, dtype=torch.bfloat16, device=device)
    seen = []

    def project(rows):
        seen.append(rows.shape[0])
        return torch.nn.functional.linear(rows, weight), None

    actual = _OuroLayer._linear(project, hidden, (17, 8))
    reference = torch.cat(
        [torch.nn.functional.linear(rows, weight) for rows in hidden.split((17, 8))]
    )
    assert seen == [17, 8]
    assert torch.equal(actual, reference)


def test_batched_gate_up_keeps_each_down_projection_at_its_original_width():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro.layer import _OuroLayer
    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    layer = object.__new__(_OuroLayer)
    torch.nn.Module.__init__(layer)
    calls = []

    def projection(name):
        def apply(x):
            calls.append((name, len(x)))
            return x, None

        return apply

    layer.self_attn = SimpleNamespace(o_proj=projection("out"))
    layer.input_layernorm_2 = layer.post_attention_layernorm = torch.nn.Identity()
    layer.post_attention_layernorm_2 = torch.nn.Identity()
    layer.mlp = SimpleNamespace(
        gate_up_proj=projection("up"), act_fn=torch.nn.Identity(), down_proj=projection("down")
    )
    layer._project = lambda pos, x, sizes: (x, x, x)
    layer._cache = lambda depth: lambda q, k, v: q
    model = object.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model._batch_prompt_projections = True
    model.model = SimpleNamespace(layers=[layer], norm=torch.nn.Identity())
    hidden = torch.arange(263).unsqueeze(1)
    result, _ = model._run_pass(None, hidden, 0, capture_kv=False, prefill_sizes=(7, 128, 128))
    assert torch.equal(result, 4 * hidden)
    assert calls == [
        ("out", 7),
        ("out", 256),
        ("up", 7),
        ("up", 256),
        ("down", 7),
        ("down", 128),
        ("down", 128),
    ]


def test_ouro_metadata_reuse_tracks_prepared_inputs_and_tables(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.ouro.metadata import _OuroModelState
    from vllm_rlt.worker.loop_state import PreparedBatch

    model_state = object.__new__(_OuroModelState)
    model_state.batched_attention = False
    batch, tables, slots = object(), (object(),), object()
    step = LoopExecution(LoopOp.CORE, (), {}, {})
    step.prepared_batch = PreparedBatch(
        (), SimpleNamespace(cg_mode=CUDAGraphMode.FULL), batch, attention=(tables, slots)
    )
    modes = []

    def build(self, inputs, mode, *args):
        modes.append(mode)
        return {}

    monkeypatch.setattr(DefaultModelState, "prepare_attn", build)
    token = loop_execution.set(step)
    try:

        def prepare(current_tables):
            return model_state.prepare_attn(
                batch, CUDAGraphMode.NONE, current_tables, slots, [], None
            )

        metadata = prepare(tables)
        assert prepare(tables) is metadata
        assert prepare((object(),)) is not metadata
        assert modes == [CUDAGraphMode.FULL, CUDAGraphMode.NONE]
    finally:
        loop_execution.reset(token)


@pytest.mark.gpu
def test_ouro_recurrent_state_survives_another_graph_replay():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import model as ouro

    model = object.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=2)
    model.model = SimpleNamespace(embed_input_ids=lambda ids: ids.float().unsqueeze(-1))
    model._run_pass = lambda pos, x, depth, **kwargs: (x + pos[:, None] + depth, [])

    class Graphs:
        def __init__(self):
            self.entries = {}

        def run(self, variant, step, fn, hidden, pos, **kwargs):
            if variant not in self.entries:
                x, positions = hidden.clone(), pos.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = fn(x, positions)
                self.entries[variant] = graph, x, positions, output
            graph, x, positions, output = self.entries[variant]
            x.copy_(hidden)
            positions.copy_(pos)
            graph.replay()
            return output

    graphs, states = Graphs(), {}
    positions = torch.zeros(4, device="cuda", dtype=torch.long)

    def submit(names, depth, ids):
        spans = tuple(LoopSpan(name, 8, 1, depth, last_core=depth == 1) for name in names)
        step = LoopExecution(LoopOp.CORE, spans, states, {}, graphs)
        step.ordered = spans
        token = loop_execution.set(step)
        try:
            return (
                model(torch.tensor(ids, device="cuda"), positions)[: len(names)].flatten().tolist()
            )
        finally:
            loop_execution.reset(token)

    assert submit(("a", "b", "c"), 0, [3, 4, 5, 0]) == [3, 4, 5]
    assert submit(("d", "e"), 0, [8, 9, 0, 0]) == [8, 9]
    assert submit(("e", "b", "a"), 1, [0, 0, 0, 0]) == [10, 5, 4]


def test_ouro_decode_reuses_split_kv_workspace_at_larger_sizes():
    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

    from vllm_rlt.models.ouro.metadata import _OuroModelState

    state = object.__new__(_OuroModelState)
    state.max_num_reqs = 32
    state._split_workspace = {}
    originals = (torch.empty(8, 2, 16, 4), torch.empty(8, 2, 16), torch.empty(8, 2, 16))

    def prepare(rows, query):
        md = object.__new__(TritonAttentionMetadata)
        md.seq_lens, md.max_query_len, md.seq_threshold_3D = torch.ones(rows), query, 8
        md.softmax_segm_output, md.softmax_segm_max, md.softmax_segm_expsum = originals
        state._preserve_decode_reduction({"layer": md, "layer.pass1": md})
        return md

    normal = prepare(4, 1)
    assert normal.softmax_segm_output is originals[0]
    wide = prepare(24, 1)
    assert wide.seq_threshold_3D == 24 and wide.softmax_segm_output.shape == (32, 2, 16, 4)
    assert prepare(32, 1).softmax_segm_output is wide.softmax_segm_output
    assert prepare(24, 128).seq_threshold_3D == 8
    state.decode_kv = object()
    state.release_profile_capture()
    assert state.decode_kv is None and not state._split_workspace
    assert prepare(24, 1).softmax_segm_output is not wide.softmax_segm_output


@pytest.mark.gpu
@pytest.mark.parametrize("interleaved", [False, True])
def test_ouro_backfill_copies_only_exiting_slots_across_layers(interleaved):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro.kv import _OuroExitKV

    owners = []
    for i in range(8):
        tensor = torch.randn(3, 4, 4, 32, dtype=torch.bfloat16, device="cuda")
        cache = tensor.transpose(1, 2) if interleaved else tensor
        owners.append(SimpleNamespace(layer_name=str(i), kv_cache=cache))
    copier = _OuroExitKV(owners, layers=2)
    slots = torch.tensor([5, 2, 10, -1], device="cuda")
    mappings = dict.fromkeys([o.layer_name for o in owners], slots)
    expected = [o.kv_cache.clone() for o in owners]
    # Depth 1 is current, depths 2 and 3 get its rows 0 and 2. Padding is inert.
    for target in (2, 3):
        for layer in range(2):
            for block, token in ((1, 1), (2, 2)):
                expected[2 * target + layer][block, :, token] = expected[2 + layer][block, :, token]
    assert copier.copy(1, mappings, {0, 2, 3}, 4)
    assert all(torch.equal(o.kv_cache, ref) for o, ref in zip(owners, expected, strict=True))
    # Rebinding one depth must refresh the pointer table before the next exit.
    owners[-1].kv_cache = torch.zeros_like(owners[-1].kv_cache)
    assert copier.copy(2, mappings, {1}, 4)
    assert torch.equal(owners[-1].kv_cache[0, :, 2], owners[5].kv_cache[0, :, 2])
    mappings["7"] = slots.flip(0)
    assert not copier.copy(1, mappings, {0}, 4)


def test_piecewise_only_prefill_and_decode_share_a_small_graph():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    model = object.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(embed_input_ids=lambda ids: ids.float().unsqueeze(-1))
    signatures = []

    def run(variant, step, fn, x, pos, **kwargs):
        signatures.append(variant)
        return fn(x, pos)

    def recurrent(pos, x, depth, *, capture_kv, prefill_sizes):
        assert capture_kv
        return x, [(x, x)]

    model._run_pass = recurrent
    graphs = SimpleNamespace(mode=CUDAGraphMode.PIECEWISE, decode_sizes=(1, 2), run=run)
    for spans in (
        (LoopSpan("prompt", 0, 2, 0, prefill=True),),
        (LoopSpan("a", 7, 1, 0), LoopSpan("b", 11, 1, 0)),
    ):
        step = LoopExecution(LoopOp.CORE, spans, {}, {}, graphs)
        step.ordered = spans
        token = loop_execution.set(step)
        try:
            model(torch.arange(2), torch.arange(2))
        finally:
            loop_execution.reset(token)
    assert signatures[0] == signatures[1]


@pytest.mark.parametrize("interleaved", [False, True])
def test_mixed_depth_pages_address_native_cache_views(interleaved):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro.kv import _OuroDecodeKV

    # Both cache layouts are used by MRv2. Give each depth and physical page
    # distinguishable data and compare the routed reads and writes to native views.
    layers = []
    for _ in range(2):
        layout = (3, 4) if interleaved else (4, 3)
        backing = torch.randn(*layout, 2, 4, 8, dtype=torch.bfloat16)
        caches = backing.unbind(1 if interleaved else 0)
        owners = [SimpleNamespace(kv_cache=cache) for cache in caches]
        layers.append(
            SimpleNamespace(self_attn=SimpleNamespace(attn=owners[0]), pass_caches=owners[1:])
        )
    route = _OuroDecodeKV.bind(layers)
    depths = torch.tensor([3, 0, 2, 1])
    table = torch.tensor([[1, 2], [2, 1], [0, 1], [1, 0]], dtype=torch.int32)
    slots = torch.tensor([5, 9, 3, -1])
    pages, routed_slots = route.route_pages(table, slots, depths)
    for layer, view in zip(layers, route.views, strict=True):
        owners = (layer.self_attn.attn, *layer.pass_caches)
        for row, depth in enumerate(depths):
            native = owners[depth].kv_cache
            assert torch.equal(view[pages[row].long()], native[table[row].long()])
            if slots[row] >= 0:
                page, offset = divmod(routed_slots[row].item(), 4)
                view[page, :, offset].fill_(17)
                page, offset = divmod(slots[row].item(), 4)
                assert torch.all(native[page, :, offset] == 17)
            else:
                assert routed_slots[row] == -1


def test_mixed_depth_gate_starts_new_rows_with_unit_remaining_mass():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro.model import _OuroState
    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    model = object.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(early_exit_gate=lambda hidden: hidden)
    spans = tuple(LoopSpan(str(i), 8, 1, d, exit_threshold=0.6) for i, d in enumerate((2, 0, 1)))
    hidden = torch.zeros(3, 1)
    prior = [
        _OuroState(hidden[:1], torch.tensor([0.5])),
        None,
        _OuroState(hidden[2:], torch.tensor([0.9])),
    ]
    remaining, exited = model._gate_exits(spans, hidden, [1] * 3, prior)
    assert exited == {0}
    assert torch.equal(torch.cat(list(remaining.values())), torch.tensor([0.25, 0.5, 0.45]))

    step = LoopExecution(LoopOp.CORE, spans, {s.request_id: {8: object()} for s in spans}, {})
    step.ordered = spans
    _, exited = model._gate_exits(spans, hidden, [1] * 3, prior, step)
    assert not exited
    assert step.model_payload.sample_mask.tolist() == [True, False, False]
    step.model_payload.resolve_samples(
        step, SimpleNamespace(req_ids=["2", "0", "1"], sampled_token_ids=[[], [42], []])
    )
    assert step.exit_depths == {"0": 2}
    assert [bool(step.state[str(i)]) for i in range(3)] == [False, True, True]


def test_singleton_token_graph_preserves_gate_rounding_and_skips_later_passes(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro import model as ouro

    model = object.__new__(ouro.LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(total_ut_steps=4)
    model.model = SimpleNamespace(
        embed_input_ids=lambda x: x.float().view(1, 1),
        early_exit_gate=torch.zeros_like,
        layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name="kv")))],
    )
    passes = []

    def run_pass(pos, x, d, *, capture_kv):
        passes.append(d)
        return x + 1, ()

    model._run_pass = run_pass
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    slots = torch.tensor([9])
    monkeypatch.setattr(
        ouro, "get_forward_context", lambda: SimpleNamespace(slot_mapping={"kv": slots})
    )
    fills = []
    route = SimpleNamespace(
        if_else=None, stage_exit_slots=lambda s, d: fills.append((s.tolist(), d))
    )
    captures = []

    def replay(variant, step, fn, *args, **kw):
        captures.append(fn(*args))
        return captures[-1]

    graphs = SimpleNamespace(run=replay)
    state = {}
    span = LoopSpan("r", 9, 1, 0, exit_threshold=0.75000001, min_loops=2)
    for d in (0, 1):
        step = LoopExecution(
            LoopOp.CORE,
            (replace(span, depth=d),),
            state,
            {},
            graphs,
        )
        step.ordered, step.model_payload = step.spans, route
        token = loop_execution.set(step)
        try:
            value = model(torch.tensor([5]), torch.tensor([9]))
        finally:
            loop_execution.reset(token)
        assert value.item() == 6 + d
        if d == 0:
            assert not step.exit_depths and state["r"][9].remaining.item() == 0.5
            captures[0][0].zero_()
            captures[0][1].zero_()
        else:
            assert step.exit_depths == {"r": 1} and not state["r"]
    assert fills == [([9], 1)]
    assert passes == [0, 1] and len(captures) == 1


def test_singleton_token_graph_respects_request_caps_and_slot_reuse(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.ouro.metadata import _OuroModelState
    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    monkeypatch.setattr(DefaultModelState, "add_request", lambda *_: None)
    monkeypatch.setattr(DefaultModelState, "remove_request", lambda *_: None)
    state = object.__new__(_OuroModelState)
    state.model = SimpleNamespace(config=SimpleNamespace(total_ut_steps=4))
    state.decode_kv = SimpleNamespace(if_else=object())
    state.batched_attention, state.full_gate_requests = True, set()
    runner = SimpleNamespace(
        model_state=state,
        req_states=SimpleNamespace(req_id_to_index={"r": 0}),
        _loop_graphs=SimpleNamespace(padded_decode_size=lambda n: n, compact_full_sizes=(1,)),
    )
    for minimum, maximum, eligible in ((1, None, True), (1, 2, False), (4, 4, False), (1, 4, True)):
        options = {"rlt_exit_threshold": 0.35, "rlt_min_loops": minimum, "rlt_max_loops": maximum}
        request = SimpleNamespace(req_id="r", sampling_params=SimpleNamespace(extra_args=options))
        state.add_request(0, request)
        span = LoopSpan("r", 9, 1, 0, exit_threshold=0.35, min_loops=minimum)
        plan = SimpleNamespace(spans=(span,), scheduled_new_reqs=[])
        (group,) = LoopOuroForCausalLM.execution_groups(runner, plan)
        assert (group.payload is state.decode_kv) == eligible
        plan.scheduled_new_reqs = [request]
        assert LoopOuroForCausalLM.execution_groups(runner, plan)[0].payload is None
        state.remove_request("r")
        assert not state.full_gate_requests


def test_ragged_prefill_capture_preserves_projection_splits_and_whole_prompt_buckets():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro.metadata import _OuroModelState
    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    model = object.__new__(LoopOuroForCausalLM)
    torch.nn.Module.__init__(model)
    model._prefill_layouts = {126: (2, 124)}
    grid = (1, 4, 40, 126, 127, 128, 256, 512, 1024)
    assert model.rlt_prefill_graph_rows(126, grid, 32) == (2, 124)
    assert model.rlt_prefill_graph_rows(512, grid, 32) == (128,) * 4

    state = object.__new__(_OuroModelState)
    state.decode_kv = None
    runner = SimpleNamespace(get_model=lambda: model)
    graphs = SimpleNamespace(
        config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=2048))
    )
    for dummy, expected in (((126,), (126,)), ((63, 63), (2, 124))):
        rows = tuple(LoopSpan(str(i), 0, n, 0, prefill=True) for i, n in enumerate(dummy))
        steps = list(state.capture_recipes(runner, graphs, rows, 4, {}))
        assert [step.ordered[0].depth for step in steps] == [0, 1, 2, 3]
        assert all(tuple(r.token_count for r in step.ordered) == expected for step in steps)


def test_unit_query_prompt_tail_has_its_own_attention_group():
    pytest.importorskip("vllm")
    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    state = SimpleNamespace(batched_attention=True, decode_kv=None)
    runner = SimpleNamespace(model_state=state, _loop_graphs=None)
    spans = (
        LoopSpan("tail", 512, 1, 1, prefill=True),
        LoopSpan("long", 0, 128, 1, prefill=True),
        LoopSpan("also-long", 0, 64, 1, prefill=True),
        LoopSpan("decode", 90, 1, 1),
    )
    groups = LoopOuroForCausalLM.execution_groups(runner, SimpleNamespace(spans=spans))
    assert [g.spans for g in groups] == [spans[:1], spans[1:3], spans[3:]]


@pytest.mark.parametrize("mismatch", [None, "backend", "cpu", "arch", "rank", "dtype", "cache"])
def test_ouro_batching_follows_loaded_attention_and_device(monkeypatch, mismatch):
    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.ouro.metadata import _OuroModelState
    from vllm_rlt.models.ouro_plugin import LoopOuroForCausalLM

    monkeypatch.setattr(DefaultModelState, "__init__", lambda *_: None)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _: (8, 0) if mismatch == "arch" else (9, 0)
    )
    impl = object.__new__(TritonAttentionImpl)
    owners = [
        SimpleNamespace(impl=impl, kv_cache_torch_dtype=torch.bfloat16),
        SimpleNamespace(
            impl=object() if mismatch == "backend" else impl,
            kv_cache_torch_dtype=torch.float16 if mismatch == "cache" else torch.bfloat16,
        ),
    ]
    model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(_cache=owners.__getitem__)]),
        config=SimpleNamespace(total_ut_steps=2),
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(world_size_across_dp=2 if mismatch == "rank" else 1),
        model_config=SimpleNamespace(
            dtype=torch.float16 if mismatch == "dtype" else torch.bfloat16
        ),
    )
    state = _OuroModelState(
        config, model, None, torch.device("cpu" if mismatch == "cpu" else "cuda")
    )
    graphs = SimpleNamespace(padded_decode_size=lambda n: n, compact_full_sizes=(3,))
    runner = SimpleNamespace(model_state=state, _loop_graphs=graphs)
    spans = tuple(LoopSpan(str(i), 8, 1, depth) for i, depth in enumerate((0, 1, 0)))
    plan = SimpleNamespace(spans=spans)
    groups = LoopOuroForCausalLM.execution_groups(runner, plan)
    if mismatch is not None:
        assert [g.spans for g in groups] == [(s,) for s in spans]
        assert not model.rlt_graph_warmup and model._exit_kv is None
    else:
        assert model.rlt_graph_warmup and model._exit_kv.owners == tuple(owners)
        assert [g.spans for g in groups] == [(spans[0], spans[2]), (spans[1],)]
        state.decode_kv = object()
        (mixed,) = LoopOuroForCausalLM.execution_groups(runner, plan)
        assert mixed.merged and mixed.spans == spans and mixed.payload is state.decode_kv
