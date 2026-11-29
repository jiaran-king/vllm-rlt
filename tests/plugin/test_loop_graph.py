from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop import LoopLayout, LoopOp, LoopSpan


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


def test_full_op_graphs_refresh_shared_metadata_once(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import graph_staging

    @dataclass
    class Metadata:
        seq_lens: torch.Tensor

    monkeypatch.setattr(graph_staging, "_metadata_fields", lambda md: {"seq_lens": md.seq_lens})
    dummy = Metadata(torch.zeros(2, dtype=torch.int32))
    buffers = graph_staging._FullGraphMetadata({"a": dummy, "b": dummy})
    live = Metadata(torch.tensor([11, 22], dtype=torch.int32))
    source = {"a": live, "b": live}

    first = buffers.stage(source)
    assert first["a"] is first["b"]
    assert first["a"].seq_lens.tolist() == [11, 22]
    target = first["a"].seq_lens

    live.seq_lens.add_(1)
    # The same prepared batch does not enqueue another refresh for the next op.
    assert buffers.stage(source) is first
    assert target.tolist() == [11, 22]

    assert buffers.stage(dict(source))["a"].seq_lens is target
    assert target.tolist() == [12, 23]


def test_full_graph_checks_borrowed_metadata_before_staging_temporaries(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import graph_staging

    @dataclass
    class Metadata:
        seq_lens: torch.Tensor
        temporary: torch.Tensor

    monkeypatch.setattr(
        graph_staging,
        "_metadata_fields",
        lambda md: {"seq_lens": md.seq_lens, "temporary": md.temporary},
    )
    owner = torch.zeros(4, dtype=torch.int32)
    dummy = Metadata(owner[:2], torch.zeros(2))
    buffers = graph_staging._FullGraphMetadata(
        {"a": dummy, "b": dummy}, {owner.untyped_storage().data_ptr()}
    )
    live = Metadata(owner[:2], torch.ones(2))
    staged = buffers.stage({"a": live, "b": live})["a"]
    assert staged.seq_lens is dummy.seq_lens
    assert staged.temporary is not live.temporary
    assert staged.temporary.tolist() == [1.0, 1.0]

    wrong = Metadata(owner[1:3], torch.full((2,), 9.0))
    assert buffers.stage({"a": wrong, "b": wrong}) is None
    assert buffers.stage({"a": live, "b": wrong}) is None
    assert staged.temporary.tolist() == [1.0, 1.0]
    assert buffers.stage({"a": live, "b": live})["a"] is staged


def test_piecewise_graph_keeps_fixed_conv_addresses_and_live_attention():
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata

    from vllm_rlt.models.inkling.graphs import _PiecewiseGraphMetadata

    def conv(blocks):
        return InklingSconvMetadata(
            block_table=torch.tensor(blocks),
            slot_mapping=torch.tensor([1, 2, 3, 4]),
            seq_idx=torch.tensor([0, 0, 0, len(blocks) - 1]),
            query_start=torch.tensor([0, 0, 0, 3]),
        )

    single = conv([[1, 2]])
    bindings = _PiecewiseGraphMetadata({"conv": single, "alias": single}, max_reqs=3)
    fixed = bindings.stage({"conv": single, "alias": single})["conv"]

    mixed = conv([[5, 6], [7, 8]])
    attention = object()
    metadata = {"conv": mixed, "alias": mixed, "attention": attention}
    result = bindings.stage(metadata)
    assert result["conv"] is fixed and result["alias"] is fixed
    assert result["attention"] is attention
    assert bindings.stage(metadata) is result
    assert fixed.block_table.tolist() == [[5, 6], [7, 8], [0, 0]]
    assert fixed.seq_idx.tolist() == [0, 0, 0, 1]
    invalid = conv([[1], [2]])
    assert bindings.stage({"conv": invalid, "alias": invalid}) is None


def test_piecewise_graph_borrows_mrv2_table_rows_with_stable_addresses():
    pytest.importorskip("vllm")
    from dataclasses import replace

    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata

    from vllm_rlt.models.inkling.graphs import _PiecewiseGraphMetadata

    table = torch.arange(6).reshape(3, 2)
    offsets = torch.tensor([0, 0, 0, 3])
    slots = torch.arange(4)
    sequence = torch.zeros(4, dtype=torch.int32)
    captured = InklingSconvMetadata(table[:1], slots, sequence, offsets)
    storage = frozenset(
        tensor.untyped_storage().data_ptr() for tensor in (table, slots, sequence, offsets)
    )
    bindings = _PiecewiseGraphMetadata({"conv": captured}, max_reqs=3, persistent_storage=storage)

    live = replace(captured, block_table=table[:2])
    runtime = {"conv": live, "attn": object()}
    assert bindings.stage(runtime) is runtime
    assert bindings.stage({"conv": replace(live, block_table=table[1:])}) is None
    assert bindings.stage({"conv": replace(live, slot_mapping=slots.clone())}) is None


def test_graph_input_staging_copies_only_live_stack_blocks():
    pytest.importorskip("vllm")
    from vllm_rlt.worker.graph_staging import _GraphEntry

    entry = object.__new__(_GraphEntry)
    entry.stack_input_blocks = 2
    entry.borrowed_positions = False
    entry.inputs = torch.full((4, 2), -1), torch.zeros(1), None

    entry.stage_inputs((torch.arange(8).reshape(4, 2), torch.ones(1), None))

    assert entry.inputs[0].tolist() == [[0, 1], [2, 3], [-1, -1], [-1, -1]]
    assert entry.inputs[1].tolist() == [1.0]


def test_full_graph_rejects_changed_positions_or_padding_address(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import graph_staging

    monkeypatch.setattr(graph_staging, "CUDAGraphWrapper", lambda function, *args: function)
    owner = SimpleNamespace(positions=torch.arange(4), is_padding=torch.zeros(4, dtype=torch.bool))
    positions = owner.positions[:2]
    padding = owner.is_padding[:2]
    inputs = (torch.zeros(2, 2), None, None, positions, torch.zeros(2))
    entry = graph_staging._GraphEntry(
        None,
        graph_staging.CUDAGraphMode.FULL,
        lambda *args: None,
        inputs,
        None,
        None,
        stack_input_blocks=1,
        positions_index=3,
        padding=padding,
        persistent_inputs=owner,
    )
    assert entry.inputs[3] is positions and entry.padding is padding
    assert entry.matches_borrowed_inputs(inputs, owner.is_padding[:2])
    assert not entry.matches_borrowed_inputs(inputs, padding.clone())
    changed = (*inputs[:3], owner.positions[1:3], inputs[4])
    assert not entry.matches_borrowed_inputs(changed, padding)


def test_mixed_batch_reuses_mrv2_inputs_and_metadata_until_batch_changes(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling.metadata import LoopInklingModelState
    from vllm_rlt.models.inkling.state import _InklingBatchState, _InklingState
    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import LoopExecution, loop_execution

    calls = []

    def make_inputs(self, output, state, descriptor, num_loras):
        calls.append("inputs")
        return SimpleNamespace(req_ids=state.req_ids)

    def prepare_attn(self, batch):
        calls.append("block tables")
        return object(), object()

    def build_metadata(self, *args):
        calls.append("builder")
        return {}

    monkeypatch.setattr(GPUModelRunner, "prepare_inputs", make_inputs)
    monkeypatch.setattr(GPUModelRunner, "prepare_attn", prepare_attn)
    monkeypatch.setattr(DefaultModelState, "prepare_attn", build_metadata)
    runner = object.__new__(LoopModelRunner)
    runner._prepared_batch = None
    runner._loop_graphs = None
    runner._wavefront_prefill = runner._decode_pipeline = False
    runner.model = object()
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = runner.fast_prefill = None
    runner.dcp_size = 1
    runner.input_buffers = object()
    runner.block_tables = SimpleNamespace(slot_mappings=object())
    runner.req_states = SimpleNamespace(num_computed_tokens_np=[8, 0])
    batch = SimpleNamespace(
        req_ids=["decode", "prefill"],
        idx_mapping_np=[0, 1],
        num_scheduled_tokens=[1, 7],
        is_prefilling_np=[False, True],
        has_prefill=True,
        num_draft_tokens_np=None,
    )
    model_state = object.__new__(LoopInklingModelState)
    descriptor = SimpleNamespace(cg_mode=CUDAGraphMode.NONE)
    state_store = {}
    old_spans = (LoopSpan("decode", 8, 1, 0), LoopSpan("prefill", 0, 7, 0, prefill=True))

    def prepare(op, prefill_count):
        step = LoopExecution(
            op,
            (LoopSpan("decode", 8, 1, 0), LoopSpan("prefill", 0, prefill_count, 0, prefill=True)),
            state_store,
            {},
        )
        token = loop_execution.set(step)
        try:
            inputs = runner.prepare_inputs(None, batch, descriptor, 0)
            blocks, slots = runner.prepare_attn(inputs)
            return inputs, model_state.prepare_attn(
                inputs, descriptor.cg_mode, blocks, slots, [], None
            )
        finally:
            loop_execution.reset(token)

    first_inputs, first_metadata = prepare(LoopOp.PRELUDE, 7)
    stack = torch.arange(10).view(1, 10, 1)
    packed = _InklingBatchState(
        _InklingState(stack, stack[0], stack, None, 0, 0), old_spans, state_store
    )
    runner._prepared_batch.packed_state = packed
    next_inputs, next_metadata = prepare(LoopOp.CORE, 7)
    assert next_inputs is first_inputs and next_metadata is first_metadata
    assert runner._prepared_batch.packed_state is packed and not state_store
    assert calls == ["inputs", "block tables", "builder"]

    batch.num_scheduled_tokens[1] = 6
    changed_inputs, changed_metadata = prepare(LoopOp.CORE, 6)
    assert changed_inputs is not first_inputs and changed_metadata is not first_metadata
    assert runner._prepared_batch.packed_state is None
    stack.fill_(-1)
    assert state_store["decode"][8].stack.flatten().tolist() == [0]
    assert state_store["prefill"][0].stack.flatten().tolist() == list(range(1, 8))
    assert calls == ["inputs", "block tables", "builder"] * 2

    spans = (old_spans[0], LoopSpan("prefill", 0, 6, 2, prefill=True))
    assert runner._input_rows(LoopExecution(LoopOp.CORE, spans, {}, {}), batch, 0) is None
    assert runner._input_rows(LoopExecution(LoopOp.CODA, spans, {}, {}), batch, 0) is not None


@pytest.mark.parametrize(("rows", "expected"), ((1, 1), (3, 4), (15, 16), (16, 16), (17, None)))
def test_decode_padding_chooses_smallest_captured_bucket(rows, expected):
    pytest.importorskip("vllm")
    from vllm_rlt.worker.loop_graph import LoopCudaGraphs

    graphs = object.__new__(LoopCudaGraphs)
    graphs.full_decode_sizes = (1, 2, 4, 8, 16)

    assert graphs.padded_decode_size(rows) == expected


def test_graph_input_layout_ignores_only_singleton_strides():
    pytest.importorskip("vllm")
    from vllm_rlt.worker.graph_staging import _graph_input_layout

    captured = torch.empty(1, 1, 16)
    row = torch.empty(1, 4, 16)[:, 1:2].clone()
    assert row.stride() != captured.stride()
    assert _graph_input_layout(row) == _graph_input_layout(captured)
    assert _graph_input_layout(torch.empty(1, 1, 32)[:, :, ::2]) != _graph_input_layout(captured)


@pytest.mark.parametrize("variable", (True, False))
def test_warmup_uses_one_core_per_depth_for_every_exit(monkeypatch, variable):
    targets = (3,)
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.loop_graph import LoopCudaGraphs

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 4, 8, 16],
            prefill_cudagraph_capture_token_sizes=[1, 64, 128, 256],
            max_cudagraph_capture_size=128,
            max_decode_cudagraph_capture_tokens=6,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=128),
        model_config=SimpleNamespace(max_model_len=100),
    )
    graphs = LoopCudaGraphs(config, CUDAGraphMode.FULL_AND_PIECEWISE)
    shapes = []

    def warm_shape(runner, requests, tokens, prefill, loop_targets):
        shapes.append((requests, tokens, prefill, loop_targets))
        entries = max(loop_targets) + 1 + len(loop_targets)
        if not prefill and tokens == 4:
            entries -= 1  # An incomplete bucket must not be used for FULL padding.
        mode = CUDAGraphMode.PIECEWISE if prefill else CUDAGraphMode.FULL
        for index in range(entries):
            graphs.entries[mode, (index,), tokens] = object()

    monkeypatch.setattr(graphs, "_warm_shape", warm_shape)
    graphs.warmup(SimpleNamespace(model_state=object()), LoopLayout(3, True, True, variable))

    assert shapes == [(n, n, False, targets) for n in (6, 4, 2, 1)] + [
        (2, 128, True, (3,)),
        (1, 64, True, (3,)),
        (1, 1, True, (3,)),
    ]
    assert graphs.full_decode_sizes == (1, 2, 6)
    assert graphs.padded_decode_size(3) == 6
    assert graphs.piecewise_sizes == (1, 64, 128)
    assert graphs.padded_piecewise_size(63) == 64
    assert graphs.padded_piecewise_size(65) == 128
    assert graphs.padded_piecewise_size(129) is None


def test_piecewise_capture_matches_native_dummy_rows(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.models.inkling.graphs import InklingGraphState
    from vllm_rlt.worker import loop_graph
    from vllm_rlt.worker.loop_state import loop_execution

    def capture_inputs(requests, tokens, *args, max_query_len, **kwargs):
        assert (requests, tokens, max_query_len) == (2, 11, 6)
        return SimpleNamespace(attn_metadata=None, slot_mappings=None)

    def model(**kwargs):
        step = loop_execution.get()
        assert [span.token_count for span in step.ordered] == [5, 6]
        assert step.context_limit == 32
        calls.append(step.op)

    monkeypatch.setattr(loop_graph, "prepare_inputs_to_capture", capture_inputs)
    monkeypatch.setattr(loop_graph, "set_forward_context", lambda *args, **kwargs: nullcontext())
    inputs = SimpleNamespace(
        input_ids=torch.zeros(11),
        positions=torch.zeros(11),
        is_padding=torch.zeros(11, dtype=torch.bool),
    )
    runner = SimpleNamespace(
        get_model=lambda: model,
        input_buffers=inputs,
        vllm_config=None,
        model_state=InklingGraphState(),
        _early_uva_release=False,
        block_tables=None,
        attn_groups=None,
        kv_cache_config=None,
        pcp_manager=None,
    )
    graphs = object.__new__(loop_graph.LoopCudaGraphs)
    graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graphs.config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    calls = []

    graphs._warm_shape(runner, 2, 11, True, (2,))

    assert calls == [LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA]


def test_piecewise_pads_only_the_physical_token_count(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_graph import LoopCudaGraphs
    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import LoopExecution, loop_execution

    runner = object.__new__(LoopModelRunner)
    runner._prepared_batch = None
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    runner._loop_graphs = object.__new__(LoopCudaGraphs)
    runner._loop_graphs.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    runner.input_buffers = runner.req_states = object()
    runner.block_tables = SimpleNamespace(slot_mappings=object())
    runner._loop_graphs.piecewise_sizes = (8, 16, 32)
    monkeypatch.setattr(
        runner, "_input_rows", lambda *args: (("a", 0, 8, 1, False), ("b", 1, 0, 14, True))
    )

    def prepare_upstream(self, output, batch, descriptor, loras):
        assert descriptor == BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 16, None)
        return SimpleNamespace(
            req_ids=["a", "b"],
            num_tokens=batch.num_tokens,
            input_ids=torch.ones(16),
            positions=torch.ones(16),
        )

    monkeypatch.setattr(GPUModelRunner, "prepare_inputs", prepare_upstream)
    spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 0, 14, 0, prefill=True))
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    token = loop_execution.set(step)
    try:
        batch = SimpleNamespace(num_tokens=15, has_prefill=True)
        desc = BatchExecutionDescriptor(CUDAGraphMode.NONE, 15, 2)
        inputs = runner.prepare_inputs(None, batch, desc, 0)
    finally:
        loop_execution.reset(token)

    assert step.ordered == spans and step.padded_tokens == 16
    assert inputs.num_tokens == 15
    assert inputs.input_ids.tolist() == inputs.positions.tolist() == [1] * 15 + [0]


@pytest.mark.parametrize(
    ("has_prefill", "merge", "compact", "merge_prefill"),
    (
        (False, False, False, False),
        (True, True, False, False),
        (False, True, False, False),
        (False, True, True, False),
        (True, True, True, False),
        (True, True, False, True),
    ),
)
def test_mixed_core_uses_variant_groups_with_one_logical_receipt(
    monkeypatch, has_prefill, merge, compact, merge_prefill
):
    pytest.importorskip("vllm")
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import loop_execution

    runner = object.__new__(LoopModelRunner)
    from vllm_rlt.models.inkling.adapter import LoopInklingForConditionalGeneration

    runner.model = SimpleNamespace(
        rlt_loop_ops=True, execution_groups=LoopInklingForConditionalGeneration.execution_groups
    )
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1)
    runner.vllm_config = SimpleNamespace(lora_config=None, kv_transfer_config=None)
    runner._prepared_batch = runner._loop_completion = None
    runner._loop_states = {}
    runner._draft_states = {}
    runner._wavefront_prefill = runner._decode_pipeline = runner._trace_steps = False
    runner._mixed_core = runner._packed_prefill = True
    runner._compact_mixed_core = compact
    runner._merge_decode_core = merge
    runner._merge_prefill_core = merge_prefill
    runner._decode_state_slots = False
    runner.pcp_manager = runner.ubatch_runner = runner.speculator = None
    runner.fast_prefill = None
    runner.dcp_size = 1
    runner._loop_graphs = None  # Partition even in eager mode.
    submissions = []
    merged = []

    def submit(output):
        assert loop_execution.get().spans == output.spans
        assert loop_execution.get().compact_core is compact
        merged.append(loop_execution.get().merged_core)
        submissions.append(output)

    monkeypatch.setattr(runner, "_submit_forward", submit)
    spans = (
        LoopSpan("a", 25, 1, 0, last_core=True),
        LoopSpan("b", 17, 1, 0),
        LoopSpan("c", 19, 1, 1, last_core=True),
        LoopSpan("d", 41, 1, 0, last_core=True),
    )
    if has_prefill:
        spans += (LoopSpan("e", 0, 14, 0, prefill=True),)
    output = LoopSchedulerOutput.for_step(LoopOp.CORE, spans)
    output.new_block_ids_to_zero = [11]
    output.preempted_req_ids = {"preempted"}
    runner._decode_cohorts = {}
    runner.execute_model(output)

    groups = [tuple(step.num_scheduled_tokens) for step in submissions]
    if compact:
        assert groups == [tuple(span.request_id for span in spans)]
        assert not any(merged)
    elif merge_prefill or (merge and not has_prefill):
        merged_ids = ("a", "b", "d", "e") if has_prefill else ("a", "b", "d")
        assert groups == [merged_ids, ("c",)]
        assert merged == [True, False]
    else:
        assert groups == [("a", "d"), ("b", "e") if has_prefill else ("b",), ("c",)]
        assert not any(merged)
    assert [s.preempted_req_ids for s in submissions] == [{"preempted"}] + [None] * (
        len(groups) - 1
    )
    assert [step.new_block_ids_to_zero for step in submissions] == (
        [[11]] + [None] * (len(groups) - 1)
    )
    expected_req_ids = [span.request_id for span in spans]
    assert runner.sample_tokens(None).req_ids == expected_req_ids


def test_decode_state_slots_gather_by_mrv2_order_and_preserve_live_positions():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.state import _InklingDecodeStatePool, _InklingState

    source = torch.tensor([10, 20]).reshape(1, 2, 1).expand(3, 2, 1)
    first = _InklingState(source, source[0], source[:1], None, 1, 2)
    pool = _InklingDecodeStatePool(4)
    store = {}
    spans = (LoopSpan("a", 8, 1, 0), LoopSpan("b", 11, 1, 0))
    pool.store(first, spans, store, (2, 0), torch.tensor([2, 0]))

    slab = store["a"][8].state
    assert slab.select_rows(torch.tensor([0, 2])).stack[0, :, 0].tolist() == [20, 10]

    next_state = _InklingState(
        first.stack[:, :1] + 5, first.prelude[:1], first.inputs[:, :1], None, 1, 2
    )
    pool.store(next_state, (LoopSpan("a", 9, 1, 0),), store, (2,), torch.tensor([2]))
    assert store["a"][8].stack[:, 0, 0].tolist() == [10, 10, 10]
    assert slab.stack[:, 2, 0].tolist() == [15, 15, 15]


@pytest.mark.parametrize("prefill_count", (1, 4))
def test_merged_core_stages_both_routes_in_one_transfer(monkeypatch, prefill_count):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling import adapter as inkling_adapter
    from vllm_rlt.models.inkling import state as inkling_state

    transfers = []

    def transfer(indices, *, device, dtype):
        transfers.append((indices, device, dtype))
        return torch.tensor(indices, dtype=dtype)

    monkeypatch.setattr(inkling_state, "async_tensor_h2d", transfer)
    step = SimpleNamespace(
        ordered=(
            LoopSpan("a", 5, 1, 0, last_core=True),
            LoopSpan("b", 7, prefill_count, 0, prefill=prefill_count > 1),
            LoopSpan("c", 9, 1, 0, last_core=True),
        )
    )
    continuing, terminal = inkling_adapter.LoopInklingForConditionalGeneration._prepare_core_routes(
        step, "cuda"
    )
    continuing_rows = list(range(1, prefill_count + 1))
    terminal_rows = [0, prefill_count + 1]
    assert transfers == [(continuing_rows + terminal_rows, "cuda", torch.long)]
    assert continuing[0] == [1] and continuing[1].tolist() == continuing_rows
    assert terminal[0] == [0, 2] and terminal[1].tolist() == terminal_rows


@pytest.mark.parametrize(
    ("first_op", "early"),
    [(None, False), (LoopOp.PRELUDE, True), (LoopOp.CORE, True), (LoopOp.CODA, False)],
)
def test_forward_retires_the_oldest_uva_consumer_before_slot_reuse(monkeypatch, first_op, early):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling.metadata import LoopInklingModelState
    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import LoopExecution, loop_execution

    calls = []
    event_ids = iter(range(2))
    stream = object()

    class Event:
        def __init__(self, *, blocking):
            assert blocking
            self.event_id = next(event_ids)

        def record(self, actual_stream):
            assert actual_stream is stream
            calls.append(("record", self.event_id))

        def synchronize(self):
            calls.append(("wait", self.event_id))

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(GPUModelRunner, "main_stream", property(lambda self: stream))
    model_state = object.__new__(LoopInklingModelState)

    def prepare_inputs(self, *args):
        calls.append(("prepare", 0))
        return {}

    def execute_model(self, plan, **kwargs):
        if plan == 0:
            model_state.prepare_inputs(None, None)
        calls.append(("submit", plan))

    monkeypatch.setattr(DefaultModelState, "prepare_inputs", prepare_inputs)
    monkeypatch.setattr(GPUModelRunner, "execute_model", execute_model)
    runner = object.__new__(LoopModelRunner)
    runner.model = object()
    runner.ubatch_runner = None
    runner._early_uva_release = True
    runner._uva_capacity = 2
    runner._uva_pending = deque()
    runner._uva_current = None

    step = LoopExecution(first_op, (), {}, {}) if first_op is not None else None
    context = loop_execution.set(step)
    try:
        runner._submit_forward(0)
    finally:
        loop_execution.reset(context)
    prefix = (
        [("prepare", 0), ("record", 0), ("submit", 0)] if early else [("prepare", 0), ("submit", 0)]
    )
    assert calls == prefix

    runner._submit_forward(1)
    runner._submit_forward(2)

    assert calls == prefix + ([] if early else [("record", 0)]) + [
        ("submit", 1),
        ("record", 1),
        ("wait", 0),
        ("submit", 2),
    ]


@pytest.mark.parametrize(
    ("rows", "physical_tokens", "reuse"),
    (((0, 1), 8, True), ((1, 0), 8, False), ((0,), 8, False), ((0, 1), 5, False)),
)
def test_routed_state_reuse_requires_the_complete_frame_in_order(rows, physical_tokens, reuse):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.adapter import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling.state import _InklingState

    stack = torch.arange(16).reshape(2, 8, 1)
    frame = _InklingState(stack, stack[0], stack[:1], None, 0, 0)
    spans = (LoopSpan("prefill", 32, 3, 1, prefill=True), LoopSpan("decode", 8, 2, 1))
    states = {}
    frame.store_rows(spans, states, copy=False, keep_frame=True)
    step = SimpleNamespace(
        ordered=tuple(spans[index] for index in rows),
        state=states,
        draft_state={},
        prepared_batch=None,
        padded_tokens=physical_tokens,
    )

    model = object.__new__(LoopInklingForConditionalGeneration)
    actual = model._take_state(step)
    assert (actual is frame) is reuse
    if not reuse:
        row_tokens = ([0, 1, 2], [3, 4])
        expected = [token for row in rows for token in row_tokens[row]]
        expected += [0] * (physical_tokens - len(expected))
        assert actual.prelude.flatten().tolist() == expected
        assert actual.stack[0].flatten().tolist() == expected


def test_prepared_decode_slots_reuse_native_block_tables(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import PreparedBatch

    def unexpected_slot_computation(*args):
        pytest.fail("the fused input path already prepared the slot mappings")

    monkeypatch.setattr(GPUModelRunner, "prepare_attn", unexpected_slot_computation)
    tables = (torch.zeros((4, 2), dtype=torch.int32),)
    slots = torch.tensor([[5, 8, 9, -1, -1, -1]])
    computed = torch.tensor([2, 8, 4])
    batch = SimpleNamespace(
        idx_mapping=torch.tensor([0, 2, 1]),
        num_reqs_after_padding=4,
        num_tokens_after_padding=4,
    )
    calls = []

    def gather(indices, *, num_reqs_padded, num_computed_tokens):
        assert indices is batch.idx_mapping
        assert num_reqs_padded == 4
        assert num_computed_tokens is computed
        calls.append(indices)
        return tables

    runner = object.__new__(LoopModelRunner)
    runner.block_tables = SimpleNamespace(gather_block_tables=gather, slot_mappings=slots)
    runner.req_states = SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu=computed))
    runner._prepared_batch = PreparedBatch((), None, batch, decode_slots_prepared=True)

    attention = runner.prepare_attn(batch)
    assert attention[0] is tables
    assert attention[1].data_ptr() == slots.data_ptr()
    assert attention[1].tolist() == [[5, 8, 9, -1]]
    assert runner.prepare_attn(batch) is attention
    assert len(calls) == 1


def test_inkling_metadata_disables_only_its_unused_flash_attention_schedule(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadataBuilder
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling.metadata import LoopInklingModelState

    relative = object.__new__(Inkling2AttentionMetadataBuilder)
    relative.aot_schedule = True
    other = SimpleNamespace(aot_schedule=True)
    groups = [[SimpleNamespace(layer_names=("q",), metadata_builders=[relative, other])]]
    seen = []

    def prepare(self, *args):
        seen.append((args[6], relative.aot_schedule, other.aot_schedule))
        return {}

    monkeypatch.setattr(DefaultModelState, "prepare_attn", prepare)
    model_state = object.__new__(LoopInklingModelState)
    for for_capture in (True, False):
        model_state.prepare_attn(None, None, None, None, groups, None, for_capture=for_capture)

    assert seen == [(True, False, True), (False, False, True)]


def test_sconv_shares_query_layout_and_preserves_group_kv_metadata():
    pytest.importorskip("vllm")
    from vllm.models.inkling.nvidia.sconv_swa_attn import (
        InklingSconvMetadata,
        InklingSconvMetadataBuilder,
    )

    from vllm_rlt.models.inkling.metadata import (
        _sconv_sequence_metadata,
        _share_sconv_sequence_metadata,
    )

    calls = []

    def native_build(common_prefix_len, common, fast_build):
        calls.append(common)
        return InklingSconvMetadata(
            block_table=common.block_table_tensor,
            slot_mapping=common.slot_mapping,
            seq_idx=torch.zeros_like(common.slot_mapping),
            query_start=torch.ones_like(common.slot_mapping),
        )

    def make_builder():
        builder = object.__new__(InklingSconvMetadataBuilder)
        builder.build = native_build
        _share_sconv_sequence_metadata(builder)
        return builder

    def make_batch(query_offsets, block):
        return SimpleNamespace(
            query_start_loc=query_offsets,
            num_reqs=2,
            slot_mapping=torch.arange(6) + block,
            block_table_tensor=torch.tensor([[block]]),
        )

    first, second = make_builder(), make_builder()
    offsets = torch.tensor([0, 2, 6])
    first_group, next_group = make_batch(offsets, 2), make_batch(offsets, 3)
    other_layout = make_batch(torch.tensor([0, 3, 6]), 4)

    handle = _sconv_sequence_metadata.set({})
    try:
        native = first.build(0, first_group)
        shared = second.build(0, next_group)
        separate = second.build(0, other_layout)
    finally:
        _sconv_sequence_metadata.reset(handle)

    assert calls == [first_group, other_layout]
    assert shared.seq_idx is native.seq_idx
    assert shared.query_start is native.query_start
    assert shared.slot_mapping is next_group.slot_mapping
    assert shared.block_table is next_group.block_table_tensor
    assert separate.seq_idx is not shared.seq_idx
    assert second.build(0, next_group).seq_idx is not shared.seq_idx


def test_large_prefill_grid_preserves_limits_and_counts_compact_separately(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config import CUDAGraphMode

    from vllm_rlt.worker.loop_graph import LoopCudaGraphs

    monkeypatch.setattr(torch.cuda, "Stream", object)
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            decode_cudagraph_capture_request_sizes=[1, 2, 8],
            prefill_cudagraph_capture_token_sizes=[2, 8, 128, 192, 256, 512, 768, 1024, 2048],
            max_decode_cudagraph_capture_tokens=8,
            max_cudagraph_capture_size=1024,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=1024),
        model_config=SimpleNamespace(max_model_len=1024),
    )
    graph = LoopCudaGraphs(config, CUDAGraphMode.FULL_AND_PIECEWISE)

    def capture(runner, requests, tokens, prefill, targets):
        mode = CUDAGraphMode.PIECEWISE if prefill else CUDAGraphMode.FULL
        for op in range(4 if prefill and tokens == 192 else 5):
            graph.entries[mode, (op,), tokens] = object()
        if not prefill and tokens in graph.compact_sizes:
            graph.entries[CUDAGraphMode.PIECEWISE, ("compact_core", 1), tokens] = object()

    monkeypatch.setattr(graph, "_warm_shape", capture)
    from vllm_rlt.models.inkling.graphs import InklingGraphState

    graph.warmup(
        SimpleNamespace(_compact_mixed_core=True, model_state=InklingGraphState()),
        LoopLayout(3, True, True, True),
    )
    assert graph.padded_piecewise_size(129) == 256
    assert graph.padded_piecewise_size(769) == 1024
    assert graph.padded_piecewise_size(1025) is None
    assert graph.padded_compact_size(3) == 8
    assert graph.padded_compact_size(9) is None
    assert not graph.can_run_compact(512)


def test_compact_metadata_rebases_whole_groups_and_excludes_padding(monkeypatch):
    pytest.importorskip("vllm")
    import numpy as np

    from vllm_rlt.models.inkling import metadata as inkling_metadata
    from vllm_rlt.worker.loop_state import LoopExecution

    def conv_map(offsets, nreq, ntok, seq_idx, starts, physical):
        assert ntok == physical
        counts = offsets.diff()
        seq_idx.copy_(torch.repeat_interleave(torch.arange(nreq), counts))
        starts.copy_(torch.repeat_interleave(offsets[:-1], counts))
        built.append(ntok)

    monkeypatch.setattr(inkling_metadata, "sconv_seq_metadata", conv_map)
    built = []
    state = object.__new__(inkling_metadata.LoopInklingModelState)
    state._compact_layers = [
        [(0, ("q0", "q0_alias"), False), (1, ("conv0",), True)],
        [(2, ("q1",), False), (3, ("conv1",), True)],
    ]
    state._compact_arange = torch.arange(20, dtype=torch.int32)
    state._compact_query_start = torch.empty_like(state._compact_arange)
    state._compact_seq_idx = torch.empty_like(state._compact_arange)
    state._compact_offsets = torch.empty_like(state._compact_arange)
    # Two different groups of the same depth must keep distinct offsets alive.
    counts = np.array([1, 1, 2, 1, 3], dtype=np.int32)
    lens = torch.tensor([8, 11, 12, 13, 15], dtype=torch.int32)
    offsets = np.array([0, 1, 2, 4, 5, 8], dtype=np.int32)
    batch = SimpleNamespace(
        query_start_loc_np=offsets,
        query_start_loc=torch.from_numpy(offsets),
        seq_lens=lens,
        seq_lens_cpu_upper_bound=lens,
        num_scheduled_tokens=counts,
    )
    spans = tuple(
        LoopSpan(str(idx), 0, int(n), int(idx != 0), last_core=idx >= 3)
        for idx, n in enumerate(counts)
    )
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.ordered = spans
    tables = torch.arange(4 * 5 * 2).view(4, 5, 2)
    slots = torch.arange(4 * 12).view(4, 12)
    assert state._prepare_compact_core(step, batch, tables, slots, None, None) == {}
    a, b, c = step.model_payload.core_group_metadata
    assert a["q0"] is a["q0_alias"]
    assert a["conv0"].seq_idx.data_ptr() == state._compact_arange.data_ptr()
    assert built == [3, 4]
    for md, start, end, req, query, seq in (
        (b, 1, 4, 1, [0, 1, 3], [0, 1, 1]),
        (c, 4, 8, 3, [0, 1, 4], [0, 1, 1, 1]),
    ):
        attn, conv = md["q1"], md["conv1"]
        assert attn.query_start_loc.tolist() == query
        assert (attn.num_decode_reqs, attn.num_prefill_reqs, attn.num_decode_tokens) == (1, 1, 1)
        assert attn.query_lens_cpu.tolist() == [1, end - start - 1]
        assert attn.seq_lens.data_ptr() == lens[req:].data_ptr()
        assert torch.equal(conv.slot_mapping, slots[3, start:end])
        assert torch.equal(attn.block_table, tables[2, req : req + 2])
        assert conv.query_start.tolist() == conv.seq_idx.tolist() == seq
    assert a["q0"].num_actual_tokens == 1


def test_compact_replay_uses_live_depth_slices_and_owns_terminal_outputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling import compact_decode as inkling_compact_decode
    from vllm_rlt.models.inkling import piecewise as inkling_piecewise
    from vllm_rlt.models.inkling import state as inkling_state
    from vllm_rlt.worker.loop_state import LoopExecution

    bucket = 8
    replays = []
    shared_output = torch.empty(1, bucket, 1)
    graphs = SimpleNamespace(can_run_compact=lambda tokens: tokens == bucket)

    monkeypatch.setattr(inkling_compact_decode, "_compact_conv_bindings", lambda *args: None)

    def run(variant, step, compute, stack, inputs, bank, positions, tau, tags, bindings, **kwargs):
        mask = tags.bitwise_and(1).bool()
        assert variant == ("compact_core", 1)
        groups = inkling_piecewise._compact_groups.get()
        observed = [(depth, rows.start, rows.stop, md) for depth, rows, md in groups]
        replays.append((observed, mask.tolist()))
        assert torch.count_nonzero(stack[:, observed[-1][2] :]) == 0
        shared_output.copy_(inputs + 5)
        stack[2:4].copy_(bank + 2)
        return shared_output

    graphs.run = run
    adapter = SimpleNamespace(model=SimpleNamespace(loop_core=range(0, 2), block_size=1))
    continued = []

    def cont(state):
        continued.append(state.stack.shape[1])
        state.num_blocks = 1
        state.bank = state.stack[2:4].clone()
        state.inputs = state.prelude.unsqueeze(0).float()

    adapter._continue_core = cont
    saved = []
    for depths, terminal in (([0, 1, 2], [True, False, True]), ([1, 2], [False, True])):
        spans = tuple(
            LoopSpan(str(j), 0, 2, depth, last_core=terminal[j]) for j, depth in enumerate(depths)
        )
        store = {}
        for j, span in enumerate(spans):
            stack = torch.full((4, 2, 1), j + 1, dtype=torch.bfloat16)
            store[span.request_id] = {
                0: inkling_state._InklingState(
                    stack,
                    stack[0].clone(),
                    stack[:1],
                    stack[2:].clone() if span.depth else None,
                    1,
                    1,
                )
            }
        step = LoopExecution(LoopOp.CORE, spans, store, {}, graphs)
        step.ordered = spans
        step.compact_core = True
        step.model_payload = inkling_state.InklingExecution(
            core_group_metadata=tuple({"depth": d} for d in depths)
        )
        inkling_compact_decode.execute_compact_core(adapter, step, torch.arange(bucket), None)
        assert [r[:3] for r in replays[-1][0]] == [
            (d, 2 * j, 2 * j + 2) for j, d in enumerate(depths)
        ]
        assert replays[-1][1] == [bool(d) for d in depths for _ in range(2)] + [False] * (
            8 - 2 * len(depths)
        )
        for j, span in enumerate(spans):
            result = store[str(j)][0]
            if span.last_core:
                assert result.bank is None
                saved.append((result.inputs, result.inputs.clone()))
            else:
                assert result.bank is not None and result.num_blocks == 1
    shared_output.fill_(-100)
    assert len(replays) == 2 and continued == [2, 2]
    assert all(torch.equal(tensor, expected) for tensor, expected in saved)


@pytest.mark.gpu
def test_compact_conv_replays_new_depths_and_preserves_unowned_cache():
    import numpy as np
    from vllm.models.inkling2.nvidia.ops.sconv import short_conv

    from vllm_rlt.models.inkling import piecewise as inkling_piecewise

    device = torch.device("cuda")
    tokens, channels = 8, 64
    generator = torch.Generator(device=device).manual_seed(94)

    def values(shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16, generator=generator)

    weight = values((channels, 4))
    x = values((tokens, channels))
    pos = torch.zeros(tokens, device=device, dtype=torch.int64)
    owners = tuple(
        SimpleNamespace(
            prefix=str(i), kv_cache=values((5, 1, 8, channels)), stream_ranges=[(0, channels)]
        )
        for i in range(3)
    )
    layer = SimpleNamespace(conv_states=owners)
    model = SimpleNamespace(layers=[layer], loop_core=range(1))
    conv = SimpleNamespace(conv_weight=weight, stream=0)
    tags = torch.empty(tokens, dtype=torch.int32, device=device)
    bindings = torch.empty((1, 6, 12), dtype=torch.int64, device=device)

    def prepare(layout):
        start = 0
        routes = np.full(tokens, -2, dtype=np.int32)
        positions = torch.zeros_like(pos)
        groups = []
        for index, (depth, count, block) in enumerate(layout):
            rows = slice(start, start + count)
            local = torch.arange(count, device=device)
            # Each group has its own request, table view and prior cache history.
            positions[rows] = local + 2
            md = SimpleNamespace(
                block_table=torch.tensor([[block, 0, 0]], dtype=torch.int32, device=device)[:, :2],
                seq_idx=torch.zeros_like(local, dtype=torch.int32),
                query_start=torch.zeros_like(local, dtype=torch.int32),
                slot_mapping=block * 8 + local + 2,
            )
            groups.append((depth, rows, {str(depth): md}))
            routes[rows] = 2 * index + (depth != 0)
            start += count
        tags.copy_(torch.from_numpy(routes))
        pos.copy_(positions)
        bindings.copy_(inkling_piecewise._compact_conv_bindings(model, groups, device))
        return groups

    groups = prepare([(0, 2, 1), (1, 3, 2)])
    inkling_piecewise._compact_conv(conv, owners[0], x, pos, tags, bindings[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = inkling_piecewise._compact_conv(conv, owners[0], x, pos, tags, bindings[0])
    for layout in ([(1, 4, 2), (2, 1, 3)], [(0, 2, 4), (0, 1, 1), (2, 4, 0)]):
        groups = prepare(layout)
        reference = [owner.kv_cache.clone() for owner in owners]
        expected = torch.zeros_like(x)
        for depth, rows, metadata in groups:
            md = metadata[str(depth)]
            short_conv(
                x[rows],
                weight,
                reference[depth],
                pos[rows],
                md.block_table,
                md.seq_idx,
                md.slot_mapping,
                md.query_start,
                0,
                channels,
                out=expected[rows],
            )
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        for owner, cache in zip(owners, reference, strict=True):
            torch.testing.assert_close(owner.kv_cache, cache, rtol=0, atol=0)


def test_repacking_detaches_borrowed_handoff_and_message_bank():
    pytest.importorskip("vllm")
    from vllm_rlt.models.inkling.adapter import LoopInklingForConditionalGeneration
    from vllm_rlt.models.inkling.state import _InklingBatchState, _InklingState

    stack = torch.arange(8).reshape(4, 2, 1).float()
    handoff = torch.tensor([[[13.0], [17.0]]])
    state = _InklingState(stack, stack[0].clone(), handoff, None, 1, 3, uses_graph_stack=True)
    adapter = SimpleNamespace(model=SimpleNamespace(loop_core=range(6, 18), block_size=6))
    LoopInklingForConditionalGeneration._continue_core(adapter, state, handoff, borrow_bank=True)
    assert state.bank.data_ptr() == stack[2:].data_ptr()
    spans = (LoopSpan("a", 1, 1, 1), LoopSpan("b", 2, 1, 1))
    saved = {}
    _InklingBatchState(state, spans, saved, move_rows=True).unpack()
    stack.fill_(0)
    handoff.fill_(0)
    assert saved["b"][2].inputs.item() == 17
    assert saved["a"][1].bank.flatten().tolist() == [4, 6]


@pytest.mark.parametrize("full", (True, False))
def test_ordinary_metadata_uses_capture_buffers_and_correct_padded_counts(monkeypatch, full):
    pytest.importorskip("vllm")
    import numpy as np
    from vllm.config import CUDAGraphMode

    from vllm_rlt.models.inkling import metadata as inkling_metadata
    from vllm_rlt.worker.loop_state import LoopExecution, PreparedBatch, loop_execution

    mode = CUDAGraphMode.FULL if full else CUDAGraphMode.PIECEWISE
    conv = object.__new__(inkling_metadata.InklingSconvMetadataBuilder)
    conv.seq_idx_buffer = torch.empty(6, dtype=torch.int32)
    conv.query_start_buffer = torch.empty_like(conv.seq_idx_buffer)
    attn = object.__new__(inkling_metadata.Inkling2AttentionMetadataBuilder)
    groups = [
        [SimpleNamespace(layer_names=("local", "alias"), metadata_builders=[attn])],
        [SimpleNamespace(layer_names=("conv",), metadata_builders=[conv])],
    ]
    tables = tuple(torch.arange(8).reshape(4, 2) + i for i in (0, 4))
    slots = torch.arange(12).view(2, 6)
    counts = np.array([1, 1] if full else [1, 3], dtype=np.int32)
    ntok = int(counts.sum())
    offsets = np.array([0, 1, ntok, ntok, ntok], dtype=np.int32)
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=4 if full else 2,
        num_tokens=ntok,
        num_tokens_after_padding=6,
        max_query_len=None,
        num_scheduled_tokens=counts,
        fast_prefill=None,
        query_start_loc=torch.from_numpy(offsets),
        query_start_loc_np=offsets,
        seq_lens=torch.tensor([6, 11, 0, 0]),
        seq_lens_cpu_upper_bound=torch.tensor([7, 12, 0, 0]),
    )
    desc = SimpleNamespace(cg_mode=mode)
    step = LoopExecution(LoopOp.PRELUDE, (), {}, {})
    step.prepared_batch = PreparedBatch((), desc, batch, (tables, slots))
    model_state = object.__new__(inkling_metadata.LoopInklingModelState)
    model_state.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(world_size=1))
    model_state.mm_prefix_ranges = None
    maps = []
    monkeypatch.setattr(inkling_metadata, "sconv_seq_metadata", lambda *args: maps.append(args))
    context = loop_execution.set(step)
    try:
        md = model_state.prepare_attn(batch, mode, tables, slots, groups, None)
        assert model_state.prepare_attn(batch, mode, tables, slots, groups, None) is md
    finally:
        loop_execution.reset(context)
    assert len(maps) == 1
    assert maps[0][1:3] == (4 if full else 2, ntok)
    assert maps[0][-1] == 6
    assert md["conv"].seq_idx.data_ptr() == conv.seq_idx_buffer.data_ptr()
    assert md["local"] is md["alias"]
    relative = md["local"]
    assert relative.max_seq_len == 12
    assert relative.num_actual_tokens == (6 if full else 4)
    assert relative.num_decode_tokens == (6 if full else 1)
    assert relative.num_prefill_reqs == (0 if full else 1)


def test_compact_reuses_physical_batch_after_unpacking_live_rows(monkeypatch):
    pytest.importorskip("vllm")
    import numpy as np
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import LoopExecution, PreparedBatch, loop_execution

    class RequestBatch(SimpleNamespace):
        def _replace(self, **kwargs):
            return RequestBatch(**(vars(self) | kwargs))

    counts = np.ones(2, dtype=np.int32)
    batch = RequestBatch(
        req_ids=["b", "a"],
        num_tokens=2,
        num_scheduled_tokens=counts,
        idx_mapping_np=np.array([1, 0]),
        prefill_len_np=counts,
        num_computed_prefill_tokens_np=counts,
        is_prefilling_np=counts == 0,
        prefill_runs_as_decode_np=None,
    )
    spans = (LoopSpan("b", 2, 1, 1), LoopSpan("a", 3, 1, 0))
    step = LoopExecution(LoopOp.CORE, spans, {}, {})
    step.compact_core = True
    from vllm_rlt.models.inkling.graphs import InklingGraphState

    runner = object.__new__(LoopModelRunner)
    runner.model_state = InklingGraphState()
    runner.input_buffers = runner.req_states = object()
    runner.block_tables = SimpleNamespace(slot_mappings=object())
    runner._loop_graphs = SimpleNamespace(padded_compact_size=lambda n: 4)
    descriptor = BatchExecutionDescriptor(CUDAGraphMode.PIECEWISE, 4, None)
    rows = (("a", 0, 3, 1, False), ("b", 1, 2, 1, False))

    def input_rows(step, sorted_batch, _):
        assert sorted_batch.req_ids == ["a", "b"]
        return rows

    monkeypatch.setattr(runner, "_input_rows", input_rows)
    unpacked = []
    inputs = SimpleNamespace(req_ids=["a", "b"])
    runner._prepared_batch = PreparedBatch(
        rows, descriptor, inputs, packed_state=SimpleNamespace(unpack=lambda: unpacked.append(True))
    )
    context = loop_execution.set(step)
    try:
        assert runner.prepare_inputs(None, batch, descriptor, 0) is inputs
    finally:
        loop_execution.reset(context)
    assert unpacked == [True] and step.prepared_batch is None
    assert step.ordered == spans[::-1] and step.padded_tokens == 4


def test_uniform_views_refresh_live_lengths_and_rebind_changed_tables():
    pytest.importorskip("vllm")
    import numpy as np

    from vllm_rlt.models.inkling import metadata as inkling_metadata

    state = object.__new__(inkling_metadata.LoopInklingModelState)
    state._compact_layers = [[(0, ("a", "b"), False), (1, ("conv",), True)]]
    state._compact_arange = torch.arange(9, dtype=torch.int32)
    inputs = SimpleNamespace(max_num_reqs=8, seq_lens=torch.zeros(8, dtype=torch.int32))

    def tables(base):
        return SimpleNamespace(
            input_block_table_ptrs=object(),
            input_block_tables=torch.arange(48).view(2, 8, 3) + base,
            slot_mappings=torch.arange(16).view(2, 8) + base,
        )

    old = tables(0)
    state.bind_uniform_buffers(object(), inputs, old)
    lengths = np.arange(8, dtype=np.int32)

    def get():
        return state._uniform_metadata(0, 2, 3, 3, 3, 3, lengths)

    first = get()
    assert first["a"] is first["b"] and first["a"].max_seq_len == 4
    lengths += 100
    assert get() is first and first["a"].seq_lens_cpu.tolist() == [102, 103, 104]
    assert first["a"].max_seq_len == 104
    assert first["conv"].seq_idx.tolist() == [0, 1, 2]
    assert first["conv"].slot_mapping.tolist() == [10, 11, 12]
    state.bind_uniform_buffers(object(), inputs, tables(500))
    second = get()
    assert second is not first
    assert second["conv"].slot_mapping.tolist() == [510, 511, 512]


@pytest.mark.gpu
def test_compact_mix_matches_native_fused_reduction():
    from vllm.models.inkling2.nvidia.ops.conv_mix import conv_mix

    from vllm_rlt.models.inkling.piecewise import _CompactMix

    tokens, hidden = 73, 2304
    generator = torch.Generator(device="cuda").manual_seed(512)

    def rand(shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    positions = torch.arange(tokens, device="cuda", dtype=torch.int64)
    table = torch.arange(10, device="cuda", dtype=torch.int32).view(1, -1)
    zeros = torch.zeros(tokens, device="cuda", dtype=torch.int32)
    x, weight = rand((tokens, hidden)), rand((hidden, 4))
    cache = rand((10, 1, 8, hidden))
    stack = rand((2, tokens, hidden))
    conv_out = torch.empty_like(x)
    mix = _CompactMix(x, positions)
    for queries, use_norm, last in ((1, False, None), (3, True, rand(x.shape))):
        query = rand((queries, hidden), torch.float32)
        norm = SimpleNamespace(weight=rand(query.shape), eps=1.0e-6) if use_norm else None
        expected = conv_mix(
            x,
            weight,
            cache,
            positions,
            table,
            zeros,
            positions,
            zeros,
            0,
            hidden,
            conv_out,
            None,
            None,
            stack,
            last,
            query,
            None if norm is None else norm.weight,
            0.0 if norm is None else norm.eps,
        )
        actual = mix(conv_out, stack, last, query, norm)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_compact_decode_gather_reuses_views_and_clears_dirty_rows(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import loop_model_runner as runner_module

    calls = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))

            return launch

    from vllm_rlt.worker import input_batches

    monkeypatch.setattr(input_batches, "_gather_block_tables_kernel", Kernel())
    runner = object.__new__(runner_module.LoopModelRunner)
    counts = torch.ones((2, 8), dtype=torch.int32)
    tables = SimpleNamespace(
        input_block_table_ptrs=object(),
        block_table_ptrs=object(),
        input_block_tables=(counts, counts.clone()),
        block_table_strides=object(),
        num_kv_cache_groups=2,
        num_blocks=SimpleNamespace(gpu=counts),
        _num_dirty_rows=7,
        sliding_window_reach=object(),
        block_sizes_tensor=object(),
        has_sliding_window_groups=True,
        slot_mappings=torch.arange(16).view(2, 8),
    )
    runner.block_tables = tables
    runner.req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([31, 32]))
    )
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=4,
        num_tokens_after_padding=4,
        idx_mapping=torch.tensor([1, 0]),
    )
    a = runner._gather_compact_decode_tables(batch)
    assert runner._gather_compact_decode_tables(batch) is a
    assert [call[0] for call in calls] == [(2, 7), (2, 4)]
    assert calls[0][1][7] is runner.req_states.num_computed_tokens.gpu
    assert calls[0][2]["MASK_SLIDING_WINDOW"] and tables._num_dirty_rows == 2
    assert a[1].shape == (2, 4)
    old_slots = tables.slot_mappings
    tables.slot_mappings = torch.zeros_like(old_slots)
    _, new_slots = runner._gather_compact_decode_tables(batch)
    new_slots.fill_(27)
    assert (tables.slot_mappings[:, :4] == 27).all() and not (old_slots == 27).any()
    new_table = torch.zeros_like(counts)
    tables.input_block_table_ptrs = object()
    tables.input_block_tables = (new_table, counts.clone())
    new_tables, _ = runner._gather_compact_decode_tables(batch)
    new_tables[0].fill_(51)
    assert (new_table[:4] == 51).all() and not (counts == 51).any()


def test_singleton_capture_does_not_bind_compact_kv():
    pytest.importorskip("vllm")
    from vllm.config import CUDAGraphMode

    from vllm_rlt.models.inkling.graphs import InklingGraphState

    state = InklingGraphState()
    runner = SimpleNamespace(_compact_mixed_core=True)
    graphs = SimpleNamespace(decode_sizes=(1,), mode=CUDAGraphMode.FULL_AND_PIECEWISE)
    state.prepare_capture(runner, graphs)
    assert state.compact_kv is None


def test_dirty_table_abi_mismatch_delegates_to_native(monkeypatch):
    pytest.importorskip("vllm")
    from vllm_rlt.worker import input_batches
    from vllm_rlt.worker.loop_model_runner import LoopModelRunner

    native = object()
    calls = []

    def gather(indices, *, num_reqs_padded, num_computed_tokens):
        calls.append((indices, num_reqs_padded, num_computed_tokens))
        return native

    runner = object.__new__(LoopModelRunner)
    runner.block_tables = SimpleNamespace(
        gather_block_tables=gather, slot_mappings=torch.zeros(2, 8)
    )
    runner.req_states = SimpleNamespace(num_computed_tokens=SimpleNamespace(gpu="computed"))
    monkeypatch.setattr(input_batches, "_GATHER_ABI", False)
    batch = SimpleNamespace(
        num_reqs_after_padding=4, num_tokens_after_padding=4, idx_mapping="rows"
    )
    tables, slots = runner._gather_compact_decode_tables(batch)
    assert calls == [("rows", 4, "computed")] and tables is native and slots.shape == (2, 4)
