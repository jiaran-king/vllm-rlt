from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_rlt.core.loop import LoopOp, LoopSpan


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("known_max", [True, False])
def test_returning_decode_cohort_refreshes_tokens_slots_and_metadata(
    monkeypatch, device, known_max
):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    from vllm_rlt.models.inkling import metadata as inkling_metadata
    from vllm_rlt.worker import input_batches
    from vllm_rlt.worker import loop_model_runner as runner_module
    from vllm_rlt.worker.loop_state import LoopExecution, loop_execution

    @dataclass
    class Batch:
        req_ids: list
        idx_mapping: torch.Tensor
        idx_mapping_np: np.ndarray
        num_reqs: int
        num_tokens: int
        num_reqs_after_padding: int
        num_tokens_after_padding: int
        num_computed_tokens_np: np.ndarray
        seq_lens_cpu_upper_bound: torch.Tensor
        query_start_loc: torch.Tensor
        max_seq_len_np: int | None
        fast_prefill: None = None

    width = 8
    tensor = torch.zeros(width, dtype=torch.int32, device=device)
    buffers = SimpleNamespace(
        max_num_reqs=width,
        input_ids=tensor.clone(),
        positions=tensor.clone(),
        seq_lens=tensor,
        query_start_loc=torch.zeros(width + 1, dtype=torch.int32, device=device),
        is_padding=tensor,
    )
    computed = np.zeros(width, dtype=np.int32)
    reqs = SimpleNamespace(
        num_computed_tokens_np=computed,
        num_computed_tokens=SimpleNamespace(gpu=tensor.clone()),
        prefill_len=SimpleNamespace(gpu=tensor),
        all_token_ids=SimpleNamespace(gpu=tensor),
        last_sampled_tokens=tensor,
        next_prefill_tokens=tensor[:1],
    )
    builds, refreshes, gathers = [], [], []
    block_tables = (tensor[:, None], tensor[:, None])

    def gather(indices, *, num_reqs_padded, num_computed_tokens):
        gathers.append(indices.tolist())
        return block_tables

    tables = SimpleNamespace(
        cp_size=1,
        num_kv_cache_groups=2,
        input_block_table_ptrs=object(),
        input_block_tables=block_tables,
        slot_mappings=torch.zeros(2, width, dtype=torch.long, device=device),
        gather_block_tables=gather,
        block_table_ptrs=tensor,
        block_table_strides=tensor,
        block_sizes_tensor=tensor,
        slot_mapping_enabled=tensor,
    )

    def write_input_geometry(indices):
        n = len(indices)
        buffers.query_start_loc.copy_(torch.arange(width + 1).clamp(max=n))
        buffers.seq_lens.zero_()
        buffers.seq_lens[:n] = reqs.num_computed_tokens.gpu[indices] + 1

    def build(output, state, descriptor, *, prepare_decode_slots):
        assert prepare_decode_slots and descriptor.num_reqs == descriptor.num_tokens == width
        ids = state.idx_mapping_np
        indices = torch.as_tensor(ids, device=device)
        n = len(ids)
        builds.append(state.req_ids)
        write_input_geometry(indices)
        return Batch(
            state.req_ids,
            indices,
            ids,
            n,
            n,
            width,
            width,
            computed[ids],
            buffers.seq_lens.cpu().clone(),
            buffers.query_start_loc,
            state.max_seq_len_np,
        )

    builder = SimpleNamespace(
        buffers=buffers,
        requests=reqs,
        block_tables=tables,
        prepare=build,
        logit_counts=torch.arange(width + 1, device=device),
        logit_rows=tensor,
    )

    class InputKernel:
        def __getitem__(self, grid):
            def refresh(indices, offsets, computed_on_device, *args):
                refreshes.append((indices.tolist(), computed_on_device[indices].tolist()))
                write_input_geometry(indices)

            return refresh

    from vllm_rlt.worker import ordinary_inputs

    monkeypatch.setattr(ordinary_inputs, "_prepare_rows", InputKernel())
    if device == "cpu":
        # The pinned SConv primitive is CUDA-only. Exercise its persistent
        # output-buffer contract on CPU and the real implementation on H20.
        def sconv(offsets, requests, actual, seq_idx, query_start, padded):
            positions = torch.arange(actual, dtype=offsets.dtype)
            rows = torch.searchsorted(offsets[1 : requests + 1], positions, right=True)
            seq_idx[:padded].zero_()
            query_start[:padded].zero_()
            seq_idx[:actual] = rows
            query_start[:actual] = offsets[rows]

        monkeypatch.setattr(inkling_metadata, "sconv_seq_metadata", sconv)

    groups = object()
    model_state = object.__new__(inkling_metadata.LoopInklingModelState)
    model_state._bound_attn_groups = groups
    model_state._ordinary_bindings = [(0, ("attn",), False), (1, ("conv",), True)]
    model_state._ordinary_conv = SimpleNamespace(
        seq_idx_buffer=tensor.clone(), query_start_buffer=tensor.clone()
    )
    model_state._uniform_sconv_shape = model_state.mm_prefix_ranges = None
    model_state.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(world_size=1))
    model_state.num_new_sampled_tokens_per_step = 1
    runner = object.__new__(runner_module.LoopModelRunner)
    runner._loop_graphs = SimpleNamespace(
        mode=CUDAGraphMode.FULL_AND_PIECEWISE, padded_decode_size=lambda n: width
    )
    runner._early_uva_release = True
    runner._ordinary_inputs = builder
    runner._decode_cohorts = {}
    runner._cohort_limit = 8
    runner.parallel_config = model_state.vllm_config.parallel_config
    runner.parallel_config.tensor_parallel_size = 1
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.model_state = model_state
    runner.input_buffers, runner.req_states, runner.block_tables = buffers, reqs, tables
    runner._prepared_batch = runner.pcp_manager = runner.ubatch_runner = runner.speculator = (
        runner.fast_prefill
    ) = None
    runner.model = object()
    runner._wavefront_prefill = runner._decode_pipeline = False
    runner.dcp_size = 1

    def prepare(cohort, slots, base):
        n = len(slots)
        ids = [f"{cohort}-{i}" for i in range(n)]
        computed[slots] = np.arange(base - 1, base - 1 + n)
        reqs.num_computed_tokens.gpu.copy_(torch.from_numpy(computed))
        state = SimpleNamespace(
            req_ids=ids,
            idx_mapping_np=np.array(slots),
            num_tokens=n,
            num_scheduled_tokens=np.ones(n, dtype=np.int32),
            is_prefilling_np=np.zeros(n, dtype=bool),
            prefill_len_np=np.ones(n),
            num_draft_tokens_np=None,
            has_prefill=False,
            max_seq_len_np=None if base == 300 and not known_max else base + n - 1,
        )
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, n, n)
        spans = tuple(
            LoopSpan(r, int(computed[i]), 1, 0) for r, i in reversed(list(zip(ids, slots)))
        )
        step = LoopExecution(LoopOp.CORE, spans, {}, {})
        ctx = loop_execution.set(step)
        try:
            batch = runner.prepare_inputs(None, state, desc, 0)
            assert batch.max_seq_len_np == state.max_seq_len_np
            blocks, mapping = runner.prepare_attn(batch)
            metadata = model_state.prepare_attn(batch, desc.cg_mode, blocks, mapping, groups, None)
            assert [s.request_id for s in step.ordered] == ids
            conv, attn = metadata["conv"], metadata["attn"]
            return batch, (
                conv.seq_idx.tolist(),
                conv.query_start.tolist(),
                attn.seq_lens_cpu.tolist(),
                attn.max_seq_len,
            )
        finally:
            loop_execution.reset(ctx)

    five = [2, 0, 4, 3, 1]
    six = [*five, 5]
    steps = [("a", five, 100), ("b", six, 200), ("a", five, 300), ("c", six, 400), ("d", five, 500)]
    expected, observed, batches = [], [], []
    for cohort, slots, base in steps:
        n = len(slots)
        rows = list(range(n)) + [0] * (width - n)
        lengths = list(range(base, base + n)) + [0] * (width - n)
        expected.append((rows, rows, lengths, base + n - 1))
        batch, values = prepare(cohort, slots, base)
        observed.append(values)
        batches.append(batch)
    assert batches[2].idx_mapping is batches[0].idx_mapping
    assert batches[0].num_computed_tokens_np.tolist() == list(range(99, 104))
    assert batches[2].seq_lens_cpu_upper_bound.tolist() == expected[2][2]
    assert refreshes == [(five, list(range(299, 304)))]
    assert gathers == [five, six, five, six, five]
    assert [ids[0] for ids in builds] == ["a-0", "b-0", "c-0", "d-0"]
    # Keep both regressions visible even when an earlier transition fails.
    errors = [
        (i + 1, field, got, want)
        for i, (actual, reference) in enumerate(zip(observed, expected, strict=True))
        for field, got, want in zip(
            ("seq_idx", "query_start", "seq_lens_cpu", "max_seq_len"),
            actual,
            reference,
            strict=True,
        )
        if got != want
    ]
    assert errors == []

    # MRv2 may also recycle a slot under the same request ID.
    moved, _ = prepare("a", [7, *five[1:]], 600)
    assert moved.idx_mapping is not batches[0].idx_mapping and len(builds) == 5

    # Repeat exactly the adjacent batch as each MRv2 owner changes. Neither
    # the prepared batch nor a returning cohort may bypass the new builder.
    from copy import copy

    def make_builder(new_buffers, new_reqs, new_tables):
        def write(*args, **kwargs):
            new_tables.slot_mappings.fill_(mark)
            new_buffers.input_ids.fill_(mark)
            return build(*args, **kwargs)

        return SimpleNamespace(
            buffers=new_buffers, requests=new_reqs, block_tables=new_tables, prepare=write
        )

    monkeypatch.setattr(input_batches, "OrdinaryInputBuilder", make_builder)
    for mark, owner in enumerate(("slots", "tables", "buffers", "requests"), start=1):
        old_buffers, old_slots = runner.input_buffers, runner.block_tables.slot_mappings
        before = old_slots.clone()
        if owner == "slots":
            runner.block_tables.slot_mappings = torch.zeros_like(old_slots)
        elif owner == "tables":
            runner.block_tables = copy(runner.block_tables)
            runner.block_tables.slot_mappings = torch.zeros_like(old_slots)
        elif owner == "buffers":
            runner.input_buffers = copy(old_buffers)
            runner.input_buffers.input_ids = torch.zeros_like(old_buffers.input_ids)
        else:
            runner.req_states = copy(runner.req_states)
        full = (CUDAGraphMode.FULL, ("compact_full", 3, 1), width)
        ordinary = (CUDAGraphMode.FULL, ("core", 0), width)
        runner._loop_graphs.entries = {full: object(), ordinary: object()}
        runner._loop_graphs.compact_full_sizes = (width,)
        model_state.compact_kv = object()
        prev = moved
        moved, _ = prepare("a", [7, *five[1:]], 600)
        assert moved is not prev and len(runner._decode_cohorts) == 1
        assert runner._ordinary_inputs.requests is runner.req_states
        assert (runner.block_tables.slot_mappings == mark).all()
        assert (runner.input_buffers.input_ids == mark).all()
        if owner in ("slots", "tables"):
            assert torch.equal(old_slots, before)
        if owner == "buffers":
            assert not (old_buffers.input_ids == mark).any()
        if owner != "requests":
            assert model_state.compact_kv is None and not runner._loop_graphs.compact_full_sizes
            assert list(runner._loop_graphs.entries) == [ordinary]
