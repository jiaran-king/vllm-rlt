from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_rlt.core.loop import LoopOp, LoopSpan


def test_returning_decode_cohort_refreshes_tokens_slots_and_metadata(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
    from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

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

    tensor = torch.zeros(8, dtype=torch.int32)
    buffers = SimpleNamespace(
        max_num_reqs=8,
        input_ids=tensor.clone(),
        positions=tensor.clone(),
        seq_lens=tensor,
        query_start_loc=tensor,
        is_padding=tensor,
    )
    computed = np.array([10, 40, 20, 32], dtype=np.int32)
    reqs = SimpleNamespace(
        num_computed_tokens_np=computed,
        num_computed_tokens=SimpleNamespace(gpu=torch.from_numpy(computed)),
        prefill_len=SimpleNamespace(gpu=tensor),
        all_token_ids=SimpleNamespace(gpu=tensor),
        last_sampled_tokens=tensor,
        next_prefill_tokens=tensor[:1],
    )
    gathers, builds, kernel_inputs, conv_updates = [], [], [], []

    def gather(indices, *, num_reqs_padded, num_computed_tokens):
        gathers.append(indices.tolist())
        return (tensor[:num_reqs_padded],)

    tables = SimpleNamespace(
        cp_size=1,
        num_kv_cache_groups=1,
        slot_mappings=tensor[None, :],
        gather_block_tables=gather,
        block_table_ptrs=tensor,
        block_table_strides=tensor,
        block_sizes_tensor=tensor,
        slot_mapping_enabled=tensor,
    )

    def build(output, state, descriptor, *, prepare_decode_slots):
        assert prepare_decode_slots
        ids = state.idx_mapping_np
        n = len(ids)
        builds.append(ids.tolist())
        return Batch(
            state.req_ids,
            torch.from_numpy(ids),
            ids,
            n,
            n,
            descriptor.num_reqs,
            descriptor.num_tokens,
            computed[ids],
            torch.zeros(descriptor.num_reqs),
            torch.arange(descriptor.num_reqs + 1),
        )

    builder = SimpleNamespace(
        buffers=buffers,
        requests=reqs,
        block_tables=tables,
        prepare=build,
        logit_counts=torch.arange(9),
        logit_rows=tensor,
    )

    class Kernel:
        def __getitem__(self, grid):
            def refresh(indices, offsets, computed_on_device, *args):
                kernel_inputs.append((indices.tolist(), computed_on_device[indices].tolist()))

            return refresh

    monkeypatch.setattr(runner_module, "_prepare_rows", Kernel())
    monkeypatch.setattr(
        runner_module, "sconv_seq_metadata", lambda *args: conv_updates.append(args[1:3])
    )
    runner = object.__new__(runner_module.LoopModelRunner)
    runner._loop_graphs = SimpleNamespace(
        mode=CUDAGraphMode.FULL_AND_PIECEWISE, padded_decode_size=lambda n: 4 if n == 3 else n
    )
    runner._early_uva_release = True
    runner._ordinary_inputs = builder
    runner._decode_cohorts = {}
    runner._cohort_limit = 4
    runner.parallel_config = SimpleNamespace(tensor_parallel_size=1, world_size=1)
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.model_state = SimpleNamespace(num_new_sampled_tokens_per_step=1)
    runner.req_states, runner.block_tables = reqs, tables
    runner._prepared_batch = runner.pcp_manager = runner.ubatch_runner = runner.speculator = (
        runner.fast_prefill
    ) = None
    runner.model = object()
    runner._wavefront_prefill = runner._decode_pipeline = False
    runner.dcp_size = 1

    def prepare(ids, slots):
        n = len(ids)
        state = SimpleNamespace(
            req_ids=ids,
            idx_mapping_np=np.array(slots),
            num_tokens=n,
            num_scheduled_tokens=np.ones(n, dtype=np.int32),
            is_prefilling_np=np.zeros(n, dtype=bool),
            prefill_len_np=np.ones(n),
            num_draft_tokens_np=None,
            has_prefill=False,
        )
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, n, n)
        spans = tuple(
            LoopSpan(r, int(computed[i]), 1, 0) for r, i in reversed(list(zip(ids, slots)))
        )
        step = LoopExecution(LoopOp.CORE, spans, {}, {})
        ctx = loop_execution.set(step)
        try:
            batch = runner.prepare_inputs(None, state, desc, 0)
            runner.prepare_attn(batch)
            assert [s.request_id for s in step.ordered] == ids
            return step.prepared_batch
        finally:
            loop_execution.reset(ctx)

    original = prepare(["a", "b", "c"], [2, 0, 1])
    attention = Inkling2AttentionMetadata(
        4, 1, tensor, 40, tensor, tensor, tensor, seq_lens_cpu=np.zeros(4)
    )
    conv = InklingSconvMetadata(tensor, tensor, tensor[:4], tensor[:4])
    original.metadata = {"attn": attention, "conv1": conv, "conv2": conv}
    prepare(["c", "a"], [1, 2])
    computed += 5
    restored = prepare(["a", "b", "c"], [2, 0, 1])
    assert restored is not original and restored.metadata is original.metadata
    assert kernel_inputs == [([2, 0, 1], [25, 15, 45])]
    assert conv_updates == [(3, 3)]
    assert restored.inputs.seq_lens_cpu_upper_bound.tolist() == [26, 16, 46, 0]
    assert attention.seq_lens_cpu.tolist() == [26, 16, 46, 0] and attention.max_seq_len == 46
    assert original.inputs.num_computed_tokens_np.tolist() == [20, 10, 40]
    assert gathers == [[2, 0, 1], [1, 2], [2, 0, 1]]
    # MRv2 may recycle a slot under the same request ID. Rebuild the GPU mapping.
    assert prepare(["a", "b", "c"], [3, 0, 1]).metadata is None
    assert builds == [[2, 0, 1], [1, 2], [3, 0, 1]]
