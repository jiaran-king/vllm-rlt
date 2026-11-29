from types import SimpleNamespace

import pytest

from vllm_rlt.core.loop import LoopOp
from vllm_rlt.parallel import DummyLoopStep, choose_op, dummy_for_idle_rank


def test_choose_op_sums_rank_rows_and_retains_fixed_tie_break():
    assert choose_op([]) is None
    assert choose_op([(LoopOp.CORE, 0)]) is None
    assert choose_op([(LoopOp.CORE, 2), (LoopOp.CODA, 3), (LoopOp.CORE, 2)]) is LoopOp.CORE
    assert choose_op([(LoopOp.CODA, 3), (LoopOp.PRELUDE, 3)]) is LoopOp.PRELUDE


def test_idle_rank_uses_agreed_op_and_padded_rows():
    chosen = choose_op([(LoopOp.CORE, 32), (LoopOp.CODA, 4)])
    dummy = dummy_for_idle_rank(chosen, ready_rows=0, padded_rows=32)
    assert dummy == DummyLoopStep(LoopOp.CORE, 32)
    assert dummy_for_idle_rank(chosen, ready_rows=4, padded_rows=32) is None
    assert dummy_for_idle_rank(None, ready_rows=0, padded_rows=0) is None


@pytest.mark.parametrize(("dp", "pp"), [(2, 1), (1, 2)])
def test_rejected_worker_preserves_requested_graph_mode(dp, pp):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.loop_worker import LoopWorker

    mode = CUDAGraphMode.FULL_AND_PIECEWISE
    graph = SimpleNamespace(cudagraph_mode=mode)
    worker = object.__new__(LoopWorker)
    worker.vllm_config = SimpleNamespace(
        compilation_config=graph,
        parallel_config=SimpleNamespace(data_parallel_size=dp, pipeline_parallel_size=pp),
    )
    with pytest.raises(ValueError, match="DP=1 and PP=1"):
        worker._make_model_runner()
    assert graph.cudagraph_mode is mode


@pytest.mark.parametrize(
    ("mode", "prompts"), [("FULL_AND_PIECEWISE", (128, 256)), ("FULL_DECODE_ONLY", ())]
)
def test_scheduler_sees_loop_graph_mode_after_uniproc_worker_init(monkeypatch, mode, prompts):
    pytest.importorskip("vllm")
    from vllm.config.compilation import CompilationConfig, CUDAGraphMode

    from vllm_rlt.config import LoopRuntimeConfig
    from vllm_rlt.core.boundary_policy import BoundaryPolicy
    from vllm_rlt.worker import loop_model_runner
    from vllm_rlt.worker.loop_worker import LoopWorker

    requested = CUDAGraphMode[mode]
    compilation = CompilationConfig(
        cudagraph_mode=requested,
        prefill_cudagraph_capture_token_sizes=[128, 256],
        decode_cudagraph_capture_request_sizes=[1, 4],
        max_cudagraph_capture_size=256,
    )
    config = SimpleNamespace(
        compilation_config=compilation,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=1024),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256),
    )
    worker = object.__new__(LoopWorker)
    worker.vllm_config, worker.device = config, object()
    monkeypatch.setattr(
        loop_model_runner, "LoopModelRunner", lambda _config, _device, graph_mode: graph_mode
    )
    assert worker._make_model_runner() is requested
    assert compilation.cudagraph_mode is CUDAGraphMode.NONE
    scheduler = SimpleNamespace(
        layout=SimpleNamespace(num_loops=3), finish_decode_token=True, coalesce_boundaries=False
    )
    policy = BoundaryPolicy(scheduler, config, LoopRuntimeConfig(boundary_policy="lockstep"))
    assert policy.prompt_sizes == prompts and policy.decode_sizes == (1, 4)
