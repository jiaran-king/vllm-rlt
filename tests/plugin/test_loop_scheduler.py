from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.core.loop import LoopOp


@pytest.fixture
def scheduler_factory():
    pytest.importorskip("vllm")
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    from vllm_rlt.core.async_scheduler import LoopAsyncScheduler
    from vllm_rlt.core.loop_scheduler import LoopScheduler

    def make(
        async_scheduling=False,
        *,
        prefix=False,
        share_cache=False,
        wavefront=False,
        ouro=False,
        speculate=False,
        pipeline=False,
        prefill_lookahead=False,
        batch_decode_coda=False,
        long_prefill_token_threshold=0,
        finish_decode_token=False,
        coalesce=False,
        compact=False,
        num_blocks=64,
        max_model_len=64,
        max_num_seqs=4,
        token_budget=16,
        decode_state_slots=False,
        core_layers=12,
        capture_sizes=(),
        graph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        include_finished_set=False,
        silu_and_mul=False,
        log_stats=False,
        max_loras=None,
        mixed_kv=False,
    ):
        text = SimpleNamespace(
            model_type="inkling2_model",
            num_loop_passes=3,
            num_hidden_layers=24,
            loop_config={"is_varloop": True, "core_start": 6, "core_end": 6 + core_layers},
            loop_share_cache=share_cache,
        )
        if ouro:
            text = SimpleNamespace(model_type="ouro", total_ut_steps=4)
        config = SimpleNamespace(
            compilation_config=SimpleNamespace(
                cudagraph_mode=graph_mode,
                prefill_cudagraph_capture_token_sizes=capture_sizes,
                decode_cudagraph_capture_request_sizes=(1, 2, 4),
                max_cudagraph_capture_size=max(capture_sizes, default=0),
                max_decode_cudagraph_capture_tokens=4,
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
                use_ubatching=False,
            ),
            speculative_config=None,
            kv_transfer_config=None,
            lora_config=SimpleNamespace(max_loras=max_loras) if max_loras else None,
            scheduler_config=SimpleNamespace(
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=token_budget,
                async_scheduling=async_scheduling,
                long_prefill_token_threshold=long_prefill_token_threshold,
            ),
            model_config=SimpleNamespace(hf_text_config=text, max_model_len=max_model_len),
            cache_config=SimpleNamespace(
                enable_prefix_caching=prefix, kv_sharing_fast_prefill=False
            ),
            additional_config={
                "rlt_wavefront_prefill": wavefront,
                "rlt_silu_and_mul": silu_and_mul,
                "rlt_prefill_chunk_size": 4,
                "rlt_self_speculation": speculate,
                "rlt_decode_pipeline": pipeline,
                "rlt_async_prefill_lookahead": prefill_lookahead,
                "rlt_batch_decode_coda": batch_decode_coda,
                "rlt_finish_decode_token": finish_decode_token,
                "rlt_coalesce_boundaries": coalesce,
                "rlt_decode_state_slots": decode_state_slots,
                "rlt_mixed_core": compact,
                "rlt_compact_mixed_core": compact,
            },
        )
        spec = AttentionSpec(
            block_size=4,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16 if mixed_kv else torch.float16,
        )
        groups = [KVCacheGroup.from_layers({"test": FullAttentionManager.layer_config(spec)})]
        if mixed_kv:
            fp8 = AttentionSpec(
                block_size=4, num_kv_heads=2, head_size=64, dtype=torch.float8_e4m3fn
            )
            groups.append(KVCacheGroup.from_layers({"fp8": FullAttentionManager.layer_config(fp8)}))
        scheduler_cls = LoopAsyncScheduler if async_scheduling else LoopScheduler
        return scheduler_cls(
            config,
            KVCacheConfig(num_blocks, [], groups),
            None,
            4,
            4,
            include_finished_set=include_finished_set,
            log_stats=log_stats,
        )

    return make


def request(
    request_id,
    loops=None,
    *,
    prompt=None,
    block_hasher=None,
    threshold=None,
    min_loops=None,
    max_loops=None,
    max_tokens=3,
    stop_token_ids=None,
    lora_request=None,
):
    from vllm import SamplingParams

    from vllm_rlt.core.request import LoopRequest

    extra_args = {}
    if loops is not None:
        extra_args["rlt_target_loops"] = loops
    if threshold is not None:
        extra_args["rlt_exit_threshold"] = threshold
    if min_loops is not None:
        extra_args["rlt_min_loops"] = min_loops
    if max_loops is not None:
        extra_args["rlt_max_loops"] = max_loops
    return LoopRequest(
        request_id=request_id,
        prompt_token_ids=prompt or [1, 2, 3],
        sampling_params=SamplingParams(
            temperature=0,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
            extra_args=extra_args or None,
        ),
        pooling_params=None,
        block_hasher=block_hasher,
        lora_request=lora_request,
    )


def complete(scheduler, plan, token=42):
    from vllm.v1.outputs import ModelRunnerOutput

    return scheduler.update_from_output(
        plan,
        ModelRunnerOutput(
            req_ids=[span.request_id for span in plan.spans],
            sampled_token_ids=[[token] if span.sample else [] for span in plan.spans],
        ),
    )


def test_decode_token_receipt_uses_committed_depth_and_request_limit(scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(ouro=True)
    for cap in (2, 4):
        req = request("reused", max_tokens=2, threshold=0.35, max_loops=cap)
        scheduler.add_request(req)
        for _ in range(4):
            prompt = scheduler.schedule()
            assert prompt.spans[0].prefill and not prompt.finish_decode_batch
            complete(scheduler, prompt)
        plan = scheduler.schedule()
        assert plan.finish_decode_batch is (cap == 4)
        work = scheduler._states["reused"].spans[plan.spans[0].token_start]
        depth = 2 if cap == 4 else 0
        scheduler.update_from_output(
            plan,
            LoopModelRunnerOutput(
                req_ids=["reused"],
                sampled_token_ids=[[43]],
                exit_depths=(depth,),
            ),
        )
        assert work.completed_depth == depth and req.is_finished()


@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "min-four"])
def test_shallow_decode_receipt_cannot_commit_or_publish(scheduler_factory, adaptive):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    from vllm_rlt.core.output import LoopModelRunnerOutput

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(ouro=True, prefix=True)
    prompt = [1, 2, 3, 4]
    policy = dict(threshold=0.35, min_loops=4, max_loops=4) if adaptive else dict(loops=4)
    donor = request("donor", prompt=prompt, block_hasher=hasher, max_tokens=5, **policy)
    reader = request("reader", prompt=prompt + [42] * 5, block_hasher=hasher)
    scheduler.add_request(donor)
    while donor.num_computed_tokens < 7:
        plan = scheduler.schedule()
        if plan.finish_decode_batch:
            scheduler.update_from_output(
                plan,
                LoopModelRunnerOutput(
                    req_ids=["donor"], sampled_token_ids=[[42]], exit_depths=(3,)
                ),
            )
        else:
            complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.finish_decode_batch and plan.spans[0].token_end == 8

    def submit(depth):
        return scheduler.update_from_output(
            plan,
            LoopModelRunnerOutput(
                req_ids=["donor"], sampled_token_ids=[[42]], exit_depths=(depth,)
            ),
        )

    with pytest.raises(RuntimeError, match="invalid exit depth 1 for request donor"):
        submit(0)
    assert (donor.num_computed_tokens, donor.num_output_tokens) == (7, 4)
    assert scheduler.kv.get_computed_blocks(reader)[1] == 4
    assert submit(3)[0].outputs[0].new_token_ids == [42]
    assert scheduler.kv.get_computed_blocks(reader)[1] == 8


@pytest.mark.parametrize("ouro", [True, False], ids=["ouro", "inkling"])
def test_lora_limit_defers_only_distinct_adapters(scheduler_factory, ouro):
    from vllm.lora.request import LoRARequest

    scheduler = scheduler_factory(ouro=ouro, max_loras=1)
    a = LoRARequest("a", 1, "/adapters/a")
    b = LoRARequest("b", 2, "/adapters/b")
    rows = [
        request(name, lora_request=adapter, max_tokens=2)
        for name, adapter in (("first", a), ("deferred", b), ("same", a), ("base", None))
    ]
    for row in rows:
        scheduler.add_request(row)
    first = scheduler.schedule()
    assert [req.req_id for req in first.scheduled_new_reqs] == ["first", "same", "base"]
    complete(scheduler, first)
    adapters = {row.request_id: row.lora_request for row in rows}
    for _ in range(24):
        if all(row.is_finished() for row in rows):
            break
        plan = scheduler.schedule()
        assert plan.spans
        assert len({adapters[r] for r in plan.num_scheduled_tokens} - {None}) <= 1
        complete(scheduler, plan)
    assert [list(row.output_token_ids) for row in rows] == [[42, 42]] * len(rows)


@pytest.mark.parametrize("mixed", [False, True], ids=["same-dtype", "mixed-dtype"])
def test_scheduler_zeroes_new_kv_blocks_only_on_the_allocating_plan(scheduler_factory, mixed):
    scheduler = scheduler_factory(ouro=True, mixed_kv=mixed)
    scheduler.add_request(request("prompt"))
    first = scheduler.schedule()
    block_ids = [i for group in first.scheduled_new_reqs[0].block_ids for i in group]
    assert first.new_block_ids_to_zero == (block_ids if mixed else None)
    assert scheduler.kv.take_new_block_ids() == []
    complete(scheduler, first)
    next_pass = scheduler.schedule()
    assert next_pass.new_block_ids_to_zero is None


def test_request_depth_applies_after_prompt_and_kv_slots_survive_core_steps(scheduler_factory):
    scheduler = scheduler_factory()
    requested = request("a", loops=1)
    scheduler.add_request(requested)

    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.spans[0].prefill
    assert plan.scheduled_new_reqs[0].req_id == "a"
    blocks = scheduler.kv.get_block_ids("a")
    complete(scheduler, plan)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert scheduler.kv.get_block_ids("a") == blocks
        assert not complete(scheduler, plan)
        assert requested.num_computed_tokens == 0

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].sample
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 3
    complete(scheduler, scheduler.schedule())
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE and plan.spans[0].last_core
    assert not plan.spans[0].prefill


def test_a_core_batch_can_include_multiple_depths(scheduler_factory):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a"))
    complete(scheduler, scheduler.schedule())
    complete(scheduler, scheduler.schedule())
    pending = scheduler.schedule()
    assert pending.op is LoopOp.CORE and pending.spans[0].depth == 1
    scheduler.add_request(request("b"))
    assert (plan := scheduler.schedule()).op is LoopOp.PRELUDE
    complete(scheduler, pending)
    complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.CORE
    assert {(span.request_id, span.depth) for span in plan.spans} == {("a", 2), ("b", 0)}


def test_long_prefill_threshold_leaves_batch_capacity_for_other_requests(scheduler_factory):
    scheduler = scheduler_factory(long_prefill_token_threshold=6)
    scheduler.add_request(request("a", prompt=[1] * 20))
    scheduler.add_request(request("b", prompt=[2] * 20))
    scheduler.add_request(request("c", prompt=[3] * 20))

    plan = scheduler.schedule()

    assert plan.op is LoopOp.PRELUDE
    assert plan.num_scheduled_tokens == {"a": 6, "b": 6, "c": 4}
    assert all(span.prefill for span in plan.spans)


@pytest.mark.parametrize("async_scheduling", (False, True))
@pytest.mark.parametrize("longer_depth", (2, 3))
def test_decode_coda_can_share_one_already_ready_terminal_core_plan(
    scheduler_factory, async_scheduling, longer_depth
):
    scheduler = scheduler_factory(async_scheduling, batch_decode_coda=True)
    scheduler.add_request(request("a", loops=1))
    scheduler.add_request(request("b", loops=longer_depth))

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        plan = scheduler.schedule()
        assert plan.op is op and len(plan.spans) == 2
        complete(scheduler, plan)

    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE and all(not span.prefill for span in prelude.spans)
    complete(scheduler, prelude)
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE
    assert [span.last_core for span in core.spans] == [True, False]
    complete(scheduler, core)

    if longer_depth == 2:
        terminal_core = scheduler.schedule()
        assert terminal_core.op is LoopOp.CORE
        assert [(span.request_id, span.last_core) for span in terminal_core.spans] == [("b", True)]
        complete(scheduler, terminal_core)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    assert {span.request_id for span in coda.spans} == ({"a", "b"} if longer_depth == 2 else {"a"})
    assert all(span.sample for span in coda.spans)
    complete(scheduler, coda)


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_ready_decode_core_finishes_the_same_token_before_coda(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(async_scheduling, finish_decode_token=True)
    scheduler.add_request(request("a", loops=1))
    scheduler.add_request(request("b", loops=3))

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        plan = scheduler.schedule()
        assert plan.op is op and len(plan.spans) == 2
        complete(scheduler, plan)

    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and len(plan.spans) == 2
    complete(scheduler, plan)

    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert [(span.request_id, span.depth) for span in plan.spans] == (
            [("a", 0), ("b", 0)] if depth == 0 else [("b", depth)]
        )
        complete(scheduler, plan)

    plan = scheduler.schedule()
    assert plan.op is LoopOp.CODA
    assert {span.request_id for span in plan.spans} == {"a", "b"}
    assert all(span.sample for span in plan.spans)


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_prefill_and_decode_can_catch_up_before_a_shared_core(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(async_scheduling, finish_decode_token=True)
    for request_id in ("ahead", "catch_up"):
        scheduler.add_request(request(request_id, loops=3))
    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        plan = scheduler.schedule()
        assert plan.op is op
        complete(scheduler, plan)

    scheduler.add_request(request("prompt"))
    for request_id, depth in (("ahead", 2), ("catch_up", 1), ("prompt", 1)):
        state = scheduler._states[request_id]
        work = scheduler.reservation.reserve(scheduler, state, 8, [])
        work.next_op = LoopOp.CORE
        work.next_depth = depth
        work.completed_depth = depth - 1

    catching_up = scheduler.schedule()
    assert catching_up.op is LoopOp.CORE
    assert {(span.request_id, span.depth, span.prefill) for span in catching_up.spans} == {
        ("catch_up", 1, False),
        ("prompt", 1, True),
    }
    complete(scheduler, catching_up)

    shared = scheduler.schedule()
    assert shared.op is LoopOp.CORE
    assert {span.request_id for span in shared.spans} == {"ahead", "catch_up", "prompt"}
    assert all(span.depth == 2 and span.last_core for span in shared.spans)


@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_running_requests_advance_before_new_prefill(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(async_scheduling)
    scheduler.add_request(request("a", prompt=list(range(24))))
    scheduler.add_request(request("b", prompt=list(range(12))))
    scheduler.add_request(request("c", prompt=list(range(24))))

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE, LoopOp.CODA):
        plan = scheduler.schedule()
        assert plan.op is op
        assert [(s.request_id, s.token_start, s.token_count) for s in plan.spans] == [("a", 0, 16)]
        assert not complete(scheduler, plan)

    second_chunk = scheduler.schedule()
    assert second_chunk.op is LoopOp.PRELUDE
    assert [(s.request_id, s.token_start, s.token_count) for s in second_chunk.spans] == [
        ("a", 16, 8),
        ("b", 0, 8),
    ]
    complete(scheduler, second_chunk)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())

    mixed = scheduler.schedule()
    assert mixed.op is LoopOp.PRELUDE
    assert [(s.request_id, s.prefill, s.token_count) for s in mixed.spans] == [
        ("a", False, 1),
        ("b", True, 4),
        ("c", True, 11),
    ]


def test_waiting_prefill_cannot_preempt_running_request(scheduler_factory, monkeypatch):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a"))
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    pending_coda = scheduler.schedule()
    assert pending_coda.op is LoopOp.CODA

    scheduler.add_request(request("b"))
    pending_prelude = scheduler.schedule()
    assert pending_prelude.op is LoopOp.PRELUDE
    complete(scheduler, pending_coda)
    complete(scheduler, pending_prelude)
    b_blocks = scheduler.kv.get_block_ids("b")

    allocate_slots = scheduler.kv.allocate_slots

    def allocate_unless_waiting(req, *args, **kwargs):
        if req.request_id == "c":
            return None
        return allocate_slots(req, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv, "allocate_slots", allocate_unless_waiting)
    scheduler.add_request(request("c"))
    decode = scheduler.schedule()
    assert decode.op is LoopOp.PRELUDE
    assert [span.request_id for span in decode.spans] == ["a"]
    assert scheduler.get_request_counts() == (2, 1)
    assert scheduler.kv.get_block_ids("b") == b_blocks
    assert not decode.finished_req_ids


def test_reserved_prefill_coda_gets_budget_after_being_skipped(scheduler_factory):
    scheduler = scheduler_factory()
    scheduler.add_request(request("a", loops=1))
    for _ in range(6):
        complete(scheduler, scheduler.schedule())
    a_core = scheduler.schedule()
    assert a_core.op is LoopOp.CORE and a_core.spans[0].last_core

    scheduler.add_request(request("b", prompt=list(range(24))))
    for _ in range(3):
        complete(scheduler, scheduler.schedule())
    b_core = scheduler.schedule()
    assert b_core.op is LoopOp.CORE and b_core.spans[0].last_core
    complete(scheduler, a_core)
    complete(scheduler, b_core)

    decode = scheduler.schedule()
    assert decode.op is LoopOp.CODA
    assert [(span.request_id, span.sample, span.token_count) for span in decode.spans] == [
        ("a", True, 1)
    ]
    complete(scheduler, decode)
    prefill = scheduler.schedule()
    assert prefill.op is LoopOp.CODA
    assert [(span.request_id, span.sample, span.token_count) for span in prefill.spans] == [
        ("b", False, 16)
    ]


def test_async_cancel_waits_for_every_inflight_core_step(scheduler_factory):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(async_scheduling=True)
    scheduler.add_request(request("a"))
    prelude = scheduler.schedule()
    core = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE and core.op is LoopOp.CORE
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert scheduler.has_request("a")
    assert not complete(scheduler, prelude)
    assert scheduler.has_request("a")
    assert not complete(scheduler, core)
    assert not scheduler.has_request("a")
    assert scheduler.schedule().finished_req_ids == {"a"}


def test_async_prior_result_does_not_enqueue_coda_twice(scheduler_factory):
    scheduler = scheduler_factory(async_scheduling=True)
    scheduler.add_request(request("a"))
    complete(scheduler, scheduler.schedule())
    complete(scheduler, scheduler.schedule())
    previous = scheduler.schedule()
    last = scheduler.schedule()
    assert last.spans[0].last_core
    complete(scheduler, previous)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    complete(scheduler, last)
    assert scheduler.schedule().op is None
    assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]


@pytest.mark.parametrize("outcome", ["continue", "stop", "abort", "length"])
def test_async_decode_uses_coda_device_token_before_cpu_output(scheduler_factory, outcome):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(async_scheduling=True)
    requested = request(
        "a",
        loops=1,
        max_tokens=2 if outcome == "length" else 3,
        stop_token_ids=[43] if outcome == "stop" else None,
    )
    scheduler.add_request(requested)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    assert list(requested.output_token_ids) == [42]
    complete(scheduler, scheduler.schedule())  # Decode Prelude.
    complete(scheduler, scheduler.schedule())  # One request-level CORE.

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.spans[0].token_start == 3
    assert requested.num_output_placeholders == 1
    prelude = scheduler.schedule()
    if outcome == "length":
        assert prelude.op is None
        assert complete(scheduler, coda)[0].outputs[0].new_token_ids == [42]
        assert not scheduler.has_request("a")
        return

    assert prelude.op is LoopOp.PRELUDE
    assert prelude.spans[0].token_start == 4 and prelude.spans[0].input_token is None
    assert prelude.scheduled_cached_reqs.num_computed_tokens == [4]
    assert prelude.scheduled_cached_reqs.new_block_ids[0][0]
    assert prelude.scheduled_cached_reqs.new_token_ids == []
    assert requested.num_computed_tokens == 3 and list(requested.output_token_ids) == [42]
    assert scheduler.schedule().op is None  # CORE must wait for Coda confirmation.
    if outcome == "abort":
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    outputs = complete(scheduler, coda, token=43)
    assert scheduler.has_request("a")  # The submitted Prelude still owns its KV.
    if outcome == "abort":
        assert not outputs
    else:
        assert outputs[0].outputs[0].new_token_ids == [43]
        assert requested.num_computed_tokens == 4 and requested.num_output_placeholders == 0
    assert not complete(scheduler, prelude)

    if outcome == "continue":
        core = scheduler.schedule()
        assert core.op is LoopOp.CORE and core.spans[0].last_core
        assert core.spans[0].token_start == 4
    else:
        assert not scheduler.has_request("a")
        assert scheduler.schedule().finished_req_ids == {"a"}


def test_prefix_hit_requires_the_final_op(scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    prompt = list(range(8))
    scheduler = scheduler_factory(prefix=True)
    scheduler.add_request(request("a", prompt=prompt, block_hasher=hasher))
    other = request("b", prompt=prompt, block_hasher=hasher)
    for _ in range(4):
        plan = scheduler.schedule()
        assert plan.op is not LoopOp.CODA
        complete(scheduler, plan)
        assert scheduler.kv.get_computed_blocks(other)[1] == 0

    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    complete(scheduler, coda)
    assert scheduler.kv.get_computed_blocks(other)[1] == 4


@pytest.mark.parametrize(
    ("ouro", "share_cache", "loops", "threshold", "expected_hit"),
    [
        (False, False, 3, None, 8),
        (False, True, 3, None, 0),
        (False, False, 1, None, 4),
        (True, False, 4, None, 8),
        (True, False, None, 0.35, 4),
    ],
)
def test_next_turn_reuses_only_full_depth_committed_decode(
    scheduler_factory, ouro, share_cache, loops, threshold, expected_hit
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(prefix=True, ouro=ouro, share_cache=share_cache, log_stats=True)
    prompt = [1, 2, 3, 4]
    donor = request(
        "first", loops, prompt=prompt, max_tokens=5, threshold=threshold, block_hasher=hasher
    )
    second = request("next", prompt=prompt + [42] * 5 + [9], block_hasher=hasher)
    scheduler.add_request(donor)
    while not donor.is_finished():
        plan = scheduler.schedule()
        if plan.spans[0].token_end == 8:
            assert scheduler.kv.get_computed_blocks(second)[1] == (0 if share_cache else 4)
        complete(scheduler, plan)
    assert scheduler.kv.get_computed_blocks(second)[1] == expected_hit
    scheduler.add_request(second)
    receipts = []
    admissions = []
    while not second.is_finished():
        plan = scheduler.schedule()
        if plan.scheduled_new_reqs:
            assert plan.spans[0].token_start == expected_hit
        output = complete(scheduler, plan).get(0)
        if output is not None:
            if output.scheduler_stats is not None:
                stats = output.scheduler_stats.prefix_cache_stats
                if stats.requests:
                    admissions.append(stats)
            receipts.extend(row.prefill_stats for row in output.outputs)
    assert [(s.requests, s.queries, s.hits) for s in admissions] == (
        [] if share_cache else [(1, 10, expected_hit)]
    )
    first, *rest = receipts
    assert (first.num_prompt_tokens, first.num_local_cached_tokens, first.num_computed_tokens) == (
        10,
        expected_hit,
        10 - expected_hit,
    )
    assert first.num_cache_creation_tokens == (0 if share_cache else 8 - expected_hit)
    assert rest == [None, None]


@pytest.mark.parametrize(
    ("loops", "threshold", "receipts", "expected_hit"),
    [(4, None, (3, 3, 3, 3), 8), (None, 0.35, (0, 2, 1, 3), 4)],
    ids=["fixed-four", "adaptive"],
)
def test_ouro_single_receipt_publishes_only_reusable_prefixes(
    scheduler_factory, loops, threshold, receipts, expected_hit
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    from vllm_rlt.core.output import LoopModelRunnerOutput

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(ouro=True, prefix=True, log_stats=True)
    prompt = [1, 2, 3, 4]
    donor = request(
        "donor", loops, threshold=threshold, prompt=prompt, max_tokens=5, block_hasher=hasher
    )
    reader = request("reader", prompt=prompt + [42] * 5 + [9], max_tokens=1, block_hasher=hasher)
    scheduler.add_request(donor)
    for _ in range(4):
        plan = scheduler.schedule()
        assert plan.spans[0].prefill and not plan.finish_decode_batch
        assert scheduler.kv.get_computed_blocks(reader)[1] == 0
        complete(scheduler, plan)

    for position, receipt in enumerate(receipts, start=len(prompt)):
        plan = scheduler.schedule()
        (span,) = plan.spans
        assert plan.finish_decode_batch and span.depth == 0 and span.token_start == position
        # Reservation, including at the second block boundary, cannot publish live KV.
        assert scheduler.kv.get_computed_blocks(reader)[1] == len(prompt)
        result = scheduler.update_from_output(
            plan,
            LoopModelRunnerOutput(
                req_ids=["donor"], sampled_token_ids=[[42]], exit_depths=(receipt,)
            ),
        )[0]
        if result.scheduler_stats is not None:
            assert result.scheduler_stats.prefix_cache_stats.requests == 0
        assert donor.num_computed_tokens == position + 1

    # The last adaptive receipt ran four passes, but earlier positions in its block exited.
    assert donor.is_finished() and scheduler.kv.get_computed_blocks(reader)[1] == expected_hit
    scheduler.add_request(reader)
    plan = scheduler.schedule()
    assert plan.spans[0].token_start == expected_hit
    stats = complete(scheduler, plan)[0].scheduler_stats.prefix_cache_stats
    assert (stats.requests, stats.queries, stats.hits) == (1, 10, expected_hit)
    while not reader.is_finished():
        result = complete(scheduler, scheduler.schedule()).get(0)
        if result is not None and result.scheduler_stats is not None:
            assert result.scheduler_stats.prefix_cache_stats.requests == 0
    (row,) = result.outputs
    assert row.prefill_stats.num_local_cached_tokens == expected_hit
    assert row.prefill_stats.num_computed_tokens == 10 - expected_hit


def test_request_and_kv_gauges_clear_when_the_last_request_finishes(scheduler_factory):
    scheduler = scheduler_factory(prefix=True, log_stats=True)
    row = request("measured", max_tokens=2)
    scheduler.add_request(row)
    snapshots = []
    while not row.is_finished():
        result = complete(scheduler, scheduler.schedule()).get(0)
        if result is not None and result.scheduler_stats is not None:
            snapshots.append(result.scheduler_stats)
    assert snapshots[0].num_running_reqs == 1 and snapshots[0].kv_cache_usage > 0
    assert (snapshots[-1].num_running_reqs, snapshots[-1].kv_cache_usage) == (0, 0.0)
    assert [stats.prefix_cache_stats.requests for stats in snapshots] == [1, 0]


def test_sparse_hybrid_cache_retains_discovered_shared_prefix(scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(prefix=True)
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.float16)
    groups = [
        KVCacheGroup.from_layers({"full": FullAttentionManager.layer_config(spec)}),
        KVCacheGroup.from_layers(
            {"conv": SlidingWindowManager.layer_config(spec, sliding_window=3)}
        ),
    ]
    scheduler.kv = KVCacheManager(
        KVCacheConfig(64, [], groups, prefix_cache_retention_interval=0), 64, 4, 4
    )
    common = list(range(8))
    hits = []
    for turn in range(3):
        req = request(str(turn), prompt=common + [20 + turn] * 8, max_tokens=1, block_hasher=hasher)
        scheduler.add_request(req)
        plan = scheduler.schedule()
        hits.append(plan.spans[0].token_start)
        complete(scheduler, plan)
        while not req.is_finished():
            complete(scheduler, scheduler.schedule())
    # First sibling discovers a junction in full attention. Its SConv tail must
    # be retained when CODA completes so the next sibling can actually use it.
    assert hits == [0, 0, 8]


@pytest.mark.parametrize("abort", [False, True], ids=["continue", "abort"])
def test_async_prefill_stages_next_chunk_without_committing_pending_kv(
    scheduler_factory, monkeypatch, abort
):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.request import RequestStatus

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    prompt = list(range(24))
    scheduler = scheduler_factory(async_scheduling=True, prefix=True, prefill_lookahead=True)
    requested = request("a", prompt=prompt, block_hasher=hasher)
    probe = request("prefix_probe", prompt=prompt, block_hasher=hasher)
    scheduler.add_request(requested)

    for op in (LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CORE, LoopOp.CORE):
        plan = scheduler.schedule()
        assert plan.op is op
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and not coda.spans[0].sample

    def unexpected_preemption(*args):
        pytest.fail("a prefill lookahead must not preempt another request")

    with monkeypatch.context() as patch:
        patch.setattr(scheduler.kv, "allocate_slots", lambda *args, **kwargs: None)
        patch.setattr(scheduler, "_preempt_for", unexpected_preemption)
        assert scheduler.schedule().op is None

    prelude = scheduler.schedule()
    assert prelude.op is LoopOp.PRELUDE
    assert [(s.token_start, s.token_count, s.sample) for s in prelude.spans] == [(16, 8, False)]
    assert prelude.scheduled_cached_reqs.num_computed_tokens == [16]
    assert prelude.scheduled_cached_reqs.new_block_ids[0][0]
    assert requested.num_computed_tokens == 0
    assert scheduler.kv.get_computed_blocks(probe)[1] == 0
    assert scheduler.schedule().op is None  # The next CORE waits for CODA's receipt.

    allocated = scheduler.kv.get_block_ids("a")
    if abort:
        scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert not complete(scheduler, coda)
    assert scheduler.has_request("a")  # The submitted Prelude still owns KV.
    if abort:
        assert scheduler.kv.get_block_ids("a") == allocated
        assert scheduler.kv.get_computed_blocks(probe)[1] == 0
        assert not complete(scheduler, prelude)
        assert not scheduler.has_request("a")
        assert not any(scheduler.kv.get_block_ids("a"))
        assert scheduler.schedule().finished_req_ids == {"a"}
        return

    assert requested.num_computed_tokens == 16
    assert scheduler.kv.get_computed_blocks(probe)[1] == 16
    assert not complete(scheduler, prelude)
    for depth in range(3):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        complete(scheduler, plan)
    final = scheduler.schedule()
    assert final.op is LoopOp.CODA and final.spans[0].sample
    assert scheduler.schedule().op is None  # The final prompt chunk needs the sampled token.
    assert complete(scheduler, final)[0].outputs[0].new_token_ids == [42]
    assert requested.num_computed_tokens == 24


def test_wavefront_reads_only_completed_previous_depths(scheduler_factory):
    scheduler = scheduler_factory(wavefront=True)
    requested = request("wave", prompt=list(range(12)))
    scheduler.add_request(requested)
    written = set()
    mixed_work = False
    while not requested.num_output_tokens:
        plan = scheduler.schedule()
        assert plan.spans
        if plan.op is LoopOp.CORE:
            for span in plan.spans:
                if span.token_start:
                    assert (span.token_start - 4, span.depth) in written
            mixed_work |= len({span.depth for span in plan.spans}) > 1
            written.update((span.token_start, span.depth) for span in plan.spans)
        complete(scheduler, plan)
    assert mixed_work
    assert written == {(position, depth) for position in (0, 4, 8) for depth in range(3)}
    assert requested.num_computed_tokens == 12


def test_adaptive_decode_does_not_issue_a_deeper_step_before_exit(scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, ouro=True)
    requested = request("a", threshold=0.5)
    scheduler.add_request(requested)
    for depth in range(4):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert plan.spans[0].depth == depth and not plan.spans[0].check_exit
        complete(scheduler, plan)
    plan = scheduler.schedule()
    assert plan.spans[0].check_exit
    assert scheduler.schedule().op is None
    result = LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[43]], exit_depths=(0,))
    assert scheduler.update_from_output(plan, result)[0].outputs[0].new_token_ids == [43]
    assert requested.num_computed_tokens == 4
    allocated = scheduler.kv.get_block_ids("a")
    assert not scheduler.reset_prefix_cache(reset_running_requests=True)
    assert scheduler.kv.get_block_ids("a") == allocated
    assert scheduler.schedule().spans[0].depth == 0


@pytest.mark.parametrize("candidate", [42, 99], ids=["accept", "reject"])
def test_shallow_draft_is_tentative_until_target_coda(scheduler_factory, candidate):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, speculate=True)
    requested = request("a")
    scheduler.add_request(requested)
    for _ in range(6):
        complete(scheduler, scheduler.schedule())
    shallow = scheduler.schedule()
    assert shallow.op is LoopOp.CORE and shallow.spans[0].propose_draft
    assert scheduler.schedule().op is None
    complete(scheduler, shallow)
    draft = scheduler.schedule()
    assert draft.op is LoopOp.CODA and draft.spans[0].draft_coda
    assert not draft.spans[0].sample
    result = LoopModelRunnerOutput(
        req_ids=["a"], sampled_token_ids=[[]], draft_tokens={"a": candidate}
    )
    assert not scheduler.update_from_output(draft, result)
    assert list(requested.output_token_ids) == [42]
    assert requested.num_computed_tokens == 3
    for depth in (1, 2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and plan.spans[0].depth == depth
        assert not complete(scheduler, plan)
    target = scheduler.schedule()
    assert target.op is LoopOp.CODA and target.spans[0].sample
    assert complete(scheduler, target)[0].outputs[0].new_token_ids == [42]
    assert list(requested.output_token_ids) == [42, 42]


@pytest.mark.parametrize("grouped", [False, True], ids=["native-coda", "worker-group"])
def test_final_op_preserves_generation_logprobs(scheduler_factory, grouped):
    import numpy as np
    from vllm.v1.outputs import LogprobsLists, ModelRunnerOutput

    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory()
    req = request("a")
    req.sampling_params.logprobs = 0
    scheduler.add_request(req)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    coda = scheduler.schedule()
    scores = LogprobsLists(np.array([[42]]), np.array([[-0.5]]), np.array([1]))
    kwargs = dict(req_ids=["a"], sampled_token_ids=[[42]])
    if grouped:
        output = LoopModelRunnerOutput(**kwargs, logprobs_by_request={"a": scores})
    else:
        output = ModelRunnerOutput(**kwargs, logprobs=scores)
    result = scheduler.update_from_output(coda, output)[0].outputs[0]
    assert result.new_token_ids == [42]
    assert result.new_logprobs is not None
    assert result.new_logprobs.logprobs.tolist() == [[-0.5]]


@pytest.mark.parametrize("candidate", [42, 99], ids=["retain", "rollback"])
def test_pipeline_runs_next_token_before_validation(scheduler_factory, candidate):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling=True, speculate=True, pipeline=True)
    req = request("a")
    scheduler.add_request(req)
    for _ in range(7):
        complete(scheduler, scheduler.schedule())
    draft = scheduler.schedule()
    assert draft.op is LoopOp.CODA and draft.spans[0].draft_coda
    scheduler.update_from_output(
        draft,
        LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]], draft_tokens={"a": candidate}),
    )
    next_prelude = scheduler.schedule()
    assert next_prelude.op is LoopOp.PRELUDE
    assert next_prelude.spans[0].input_token == candidate
    complete(scheduler, next_prelude)
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE
    assert [(span.token_start, span.depth) for span in core.spans] == [(3, 1), (4, 0)]
    complete(scheduler, core)
    while (target := scheduler.schedule()).op is LoopOp.CORE:
        complete(scheduler, target)
    assert target.op is LoopOp.CODA
    assert [span.token_start for span in target.spans] == [3]
    output = complete(scheduler, target)[0].outputs[0]
    assert output.new_token_ids == [42]
    assert req.num_computed_tokens == 4
    following = scheduler.schedule()
    if candidate == 42:
        assert not following.discarded_states
        assert following.op in (LoopOp.CORE, LoopOp.CODA)
    else:
        assert following.discarded_states == {"a": (4,)}
        assert following.op is LoopOp.PRELUDE and following.spans[0].input_token is None


@pytest.mark.parametrize("async_scheduling", (False, True))
@pytest.mark.parametrize("compact", (False, True))
def test_coalesced_boundaries_lap_and_bound_waits(scheduler_factory, async_scheduling, compact):
    from collections import Counter

    scheduler = scheduler_factory(async_scheduling, coalesce=True, compact=compact)
    # The compact policy needs enough unused CORE work to pay for splitting.
    depths = (1, 1, 2, 3) if compact else (1, 2, 3, 3)
    reqs = [request(str(i), depth, max_tokens=24) for i, depth in enumerate(depths)]
    for req in reqs:
        scheduler.add_request(req)
    boundary_wait = Counter()
    finishes, sizes, mixed = {}, [], False
    for tick in range(200):
        ready = {
            req_id: next(iter(st.spans.values()), None) for req_id, st in scheduler._states.items()
        }
        plan = scheduler.schedule()
        assert plan.op is not None
        if plan.op is LoopOp.CORE:
            mixed |= len({span.depth for span in plan.spans}) > 1
        if plan.op is LoopOp.CODA:
            sizes.append(len(plan.spans))
        for req in reqs:
            work = ready.get(req.request_id)
            if (
                work
                and work.next_op is LoopOp.CODA
                and req.request_id not in plan.num_scheduled_tokens
            ):
                boundary_wait[req.request_id] += 1
                assert boundary_wait[req.request_id] <= 2 * scheduler.layout.num_loops + 2
            else:
                boundary_wait[req.request_id] = 0
        complete(scheduler, plan)
        for req in reqs:
            if req.is_finished():
                finishes.setdefault(req.request_id, tick)
        if len(finishes) == 4:
            break
    assert len(finishes) == 4 and all(req.num_output_tokens == 24 for req in reqs)
    if compact:
        assert 3 in sizes
    else:
        assert 2 in sizes and sizes.count(4) > sizes.count(2)
    assert max(finishes[str(i)] for i, d in enumerate(depths) if d < 3) < min(
        finishes[str(i)] for i, d in enumerate(depths) if d == 3
    )
    assert mixed == compact


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_coalescing_single_request_never_waits(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(async_scheduling, coalesce=True)
    req = request("single", 1)
    scheduler.add_request(req)
    ops = []
    while not req.is_finished():
        plan = scheduler.schedule()
        assert plan.spans
        ops.append(plan.op)
        complete(scheduler, plan)
    assert ops == (
        [LoopOp.PRELUDE]
        + [LoopOp.CORE] * 3
        + [LoopOp.CODA]
        + [LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA] * 2
    )


def test_compact_boundaries_keep_a_deep_cohort_together_through_its_last_token(scheduler_factory):
    scheduler = scheduler_factory(coalesce=True, compact=True)
    requests = [request(str(i), depth, max_tokens=8) for i, depth in enumerate((1, 2, 3, 3))]
    for req in requests:
        scheduler.add_request(req)
    codas = 0
    for _ in range(40):
        plan = scheduler.schedule()
        if plan.op is LoopOp.CODA:
            assert {span.request_id for span in plan.spans} == {req.request_id for req in requests}
            codas += 1
        complete(scheduler, plan)
    assert codas == 8 and all(req.is_finished() for req in requests)


@pytest.mark.parametrize("compact", (False, True))
def test_coalesced_decode_admits_and_finishes_chunked_prefill(scheduler_factory, compact):
    scheduler = scheduler_factory(coalesce=True, compact=compact, long_prefill_token_threshold=6)
    decodes = [request(str(i), d, max_tokens=12) for i, d in enumerate((1, 2, 3))]
    for req in decodes:
        scheduler.add_request(req)
    for _ in range(6):
        complete(scheduler, scheduler.schedule())
    prompt = request("late", 1, prompt=[4] * 18, max_tokens=1)
    scheduler.add_request(prompt)
    mixed = False
    chunks = []
    for _ in range(30):
        plan = scheduler.schedule()
        if plan.op is LoopOp.PRELUDE and "late" in plan.num_scheduled_tokens:
            chunks.append(plan.num_scheduled_tokens["late"])
            mixed |= any(not span.prefill for span in plan.spans)
        if plan.op is LoopOp.CORE and any(span.prefill for span in plan.spans):
            assert len({span.depth for span in plan.spans}) == 1
        complete(scheduler, plan)
        if prompt.is_finished():
            break
    assert prompt.is_finished() and mixed and chunks == [6, 6, 6]
    assert all(not req.is_finished() for req in decodes)


@pytest.mark.parametrize("async_scheduling", (False, True))
@pytest.mark.parametrize("coalesce", (False, True))
def test_arriving_prompt_joins_after_the_current_chunks_core_passes(
    scheduler_factory, async_scheduling, coalesce
):
    scheduler = scheduler_factory(
        async_scheduling, finish_decode_token=not coalesce, coalesce=coalesce, compact=coalesce
    )
    decode = request("decode", 1, max_tokens=8)
    scheduler.add_request(decode)
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    prompt = request("chunked", prompt=list(range(20)), max_tokens=1)
    scheduler.add_request(prompt)
    prelude = scheduler.schedule()
    assert prelude.num_scheduled_tokens == {"decode": 1, "chunked": 15}
    complete(scheduler, prelude)
    first = scheduler.schedule()
    assert first.op is LoopOp.CORE and first.num_scheduled_tokens == prelude.num_scheduled_tokens
    complete(scheduler, first)

    late = request("late", prompt=list(range(7)), max_tokens=1)
    scheduler.add_request(late)
    for depth in (1, 2):
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE
        assert [(s.request_id, s.depth) for s in plan.spans] == [("chunked", depth)]
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA and coda.num_scheduled_tokens == prelude.num_scheduled_tokens
    complete(scheduler, coda)
    refill = scheduler.schedule()
    assert refill.op is LoopOp.PRELUDE
    assert refill.num_scheduled_tokens == {"decode": 1, "chunked": 5, "late": 7}
    complete(scheduler, refill)
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    assert prompt.is_finished() and late.is_finished() and not decode.is_finished()


@pytest.mark.parametrize("coalesce", (False, True))
@pytest.mark.parametrize(("sizes", "separate"), [((1, 2, 4, 8, 16), True), ((2, 8, 10), False)])
def test_staggered_prompts_charge_only_extra_padded_rows(
    scheduler_factory, coalesce, sizes, separate
):
    scheduler = scheduler_factory(
        True,
        finish_decode_token=not coalesce,
        coalesce=coalesce,
        compact=coalesce,
        capture_sizes=sizes,
    )
    for i in range(2):
        scheduler.add_request(request(str(i), 3, max_tokens=8))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    scheduler.add_request(request("first", prompt=[4] * 8, max_tokens=1))
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE
    assert plan.num_scheduled_tokens == ({"first": 8} if separate else {"first": 8, "0": 1, "1": 1})
    complete(scheduler, plan)
    scheduler.add_request(request("second", prompt=[4] * 8, max_tokens=1))
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    refill = scheduler.schedule()
    assert refill.op is LoopOp.PRELUDE
    assert refill.num_scheduled_tokens == {"0": 1, "1": 1, "second": 8}


def test_decodes_keep_running_when_a_separate_prompt_cannot_get_pages(
    scheduler_factory, monkeypatch
):
    scheduler = scheduler_factory(True, finish_decode_token=True, capture_sizes=(1, 2, 4, 8, 16))
    scheduler.add_request(request("decode", 1, max_tokens=8))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    scheduler.add_request(request("prompt", prompt=[4] * 8, max_tokens=1))
    allocate = scheduler.kv.allocate_slots

    def no_prompt_pages(req, *args, **kwargs):
        return None if req.request_id == "prompt" else allocate(req, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv, "allocate_slots", no_prompt_pages)
    plan = scheduler.schedule()
    assert plan.op is LoopOp.PRELUDE and plan.num_scheduled_tokens == {"decode": 1}


def test_step_ids_survive_copied_plans_and_empty_polls(scheduler_factory):
    from dataclasses import replace

    scheduler = scheduler_factory(async_scheduling=True)
    scheduler.add_request(request("a"))
    plans = [scheduler.schedule() for _ in range(5)]
    empty = scheduler.schedule()
    assert empty.op is None
    assert [plan.step_id for plan in [*plans, empty]] == list(range(1, 7))
    assert set(scheduler._in_flight) == {plan.step_id for plan in plans}
    for plan in plans:
        complete(scheduler, replace(plan))
    assert not scheduler._in_flight and scheduler._states["a"].request.num_computed_tokens == 3


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_preemption_rebuilds_saved_positions_at_their_original_depth(
    scheduler_factory, async_scheduling, depth
):
    scheduler = scheduler_factory(async_scheduling, prefill_lookahead=True)
    req = request("replay", depth, max_tokens=5)
    scheduler.add_request(req)
    while req.num_output_tokens < 4:
        complete(scheduler, scheduler.schedule(), token=100 + req.num_output_tokens)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    passes, emitted = [], []
    for _ in range(30):
        plan = scheduler.schedule()
        (span,) = plan.spans
        if plan.scheduled_new_reqs:
            assert plan.scheduled_new_reqs[0].prefill_token_ids == [1, 2, 3, 100, 101, 102, 103]
        if plan.op is LoopOp.CORE:
            passes.append((span.token_start, span.token_count, span.prefill, span.depth))
        for group in complete(scheduler, plan, token=104).values():
            emitted.extend(token for row in group.outputs for token in row.new_token_ids)
        if req.is_finished():
            break
    assert passes == [(0, 3, True, i) for i in range(3)] + [
        (pos, 1, False, i) for pos in range(3, 7) for i in range(depth)
    ]
    assert emitted == [104] and list(req.output_token_ids) == [100, 101, 102, 103, 104]


def test_zero_threshold_replays_saved_ouro_positions_without_sampling(scheduler_factory):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(ouro=True)
    req = request("zero", threshold=0.0, max_tokens=5)
    scheduler.add_request(req)

    def execute(plan):
        (span,) = plan.spans
        exited = span.depth if span.check_exit else None
        scheduler.update_from_output(
            plan,
            LoopModelRunnerOutput(
                req_ids=[req.request_id],
                sampled_token_ids=[[42] if span.sample or exited is not None else []],
                exit_depths=(exited,),
            ),
        )

    while req.num_output_tokens < 4:
        execute(scheduler.schedule())
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    saved = []
    while not req.is_finished():
        plan = scheduler.schedule()
        (span,) = plan.spans
        if not span.prefill and span.token_start < 6:
            saved.append(
                (span.token_start, span.depth, span.last_core, span.sample, span.check_exit)
            )
        execute(plan)
    assert saved == [(pos, 0, True, False, False) for pos in (3, 4, 5)]
    assert list(req.output_token_ids) == [42] * 5


def test_shallow_replay_cannot_borrow_full_depth_kv_for_generated_ids(scheduler_factory):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    scheduler = scheduler_factory(prefix=True)
    prompt = [1, 2, 3, 4]
    donor = request("donor", prompt=prompt + [42] * 4, max_tokens=1, block_hasher=hasher)
    scheduler.add_request(donor)
    while not donor.is_finished():
        complete(scheduler, scheduler.schedule())
    shallow = request("short", 1, prompt=prompt, max_tokens=6, block_hasher=hasher)
    scheduler.add_request(shallow)
    while shallow.num_output_tokens < 5:
        complete(scheduler, scheduler.schedule())
    scheduler._preempt(scheduler._states["short"])
    assert scheduler.kv.get_computed_blocks(shallow)[1] == 8
    replay = scheduler.schedule()
    (span,) = replay.spans
    assert replay.scheduled_new_reqs[0].num_computed_tokens == 4
    assert (span.token_start, span.token_count, span.prefill) == (4, 1, False)
    complete(scheduler, replay)
    core = scheduler.schedule()
    assert core.op is LoopOp.CORE and core.spans[0].last_core and not core.spans[0].sample


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_two_pages_finish_both_fixed_depth_requests(scheduler_factory, async_scheduling):
    scheduler = scheduler_factory(
        async_scheduling,
        coalesce=True,
        num_blocks=3,
        max_num_seqs=2,
        max_model_len=8,
        token_budget=8,
    )
    requests = [request(str(d), d, prompt=[1, 2, 3, 4], max_tokens=3) for d in (1, 2)]
    for req in requests:
        scheduler.add_request(req)
    for _ in range(40):
        plan = scheduler.schedule()
        assert plan.spans
        complete(scheduler, plan)
        if not scheduler.get_num_unfinished_requests():
            break
    assert [r.num_output_tokens for r in requests] == [3, 3]
    assert [r.num_preemptions for r in requests] == [0, 1]
    assert scheduler.kv.block_pool.get_num_free_blocks() == 2


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_two_pages_abort_one_unreplayable_gate_history(scheduler_factory, async_scheduling):
    from vllm.v1.engine import FinishReason

    from vllm_rlt.core.output import LoopModelRunnerOutput

    scheduler = scheduler_factory(async_scheduling, ouro=True, num_blocks=3)
    requests = [request(str(d), threshold=0.5, max_tokens=4) for d in (1, 2)]
    for req in requests:
        scheduler.add_request(req)
    errors = []
    for _ in range(36):
        plan = scheduler.schedule()
        exits = tuple(
            s.depth if s.check_exit and s.depth + 1 == int(s.request_id) else None
            for s in plan.spans
        )
        result = LoopModelRunnerOutput(
            req_ids=list(plan.num_scheduled_tokens),
            sampled_token_ids=[
                [42] if s.sample or e is not None else [] for s, e in zip(plan.spans, exits)
            ],
            exit_depths=exits,
        )
        outputs = scheduler.update_from_output(plan, result)
        if not plan.spans:
            (row,) = outputs[0].outputs
            assert row.finish_reason == FinishReason.ERROR
            assert row.error.code == "kv_cache_exhausted"
            assert not row.new_token_ids and plan.finished_req_ids == {row.request_id}
            errors.append(row.request_id)
        if not scheduler.get_num_unfinished_requests():
            break
    assert len(errors) == 1
    assert sorted(r.num_output_tokens for r in requests) == [2, 4]
    assert all(r.is_finished() and r.num_preemptions == 0 for r in requests)
    assert scheduler.kv.block_pool.get_num_free_blocks() == 2


def test_denied_growth_waits_for_a_receipt_that_frees_pages(scheduler_factory):
    scheduler = scheduler_factory(True, num_blocks=3)
    for name, prompt, output in (("blocked", [1, 2, 3, 4], 3), ("finishing", [5, 6, 7], 2)):
        scheduler.add_request(request(name, 1, prompt=prompt, max_tokens=output))
    for _ in range(4):
        complete(scheduler, scheduler.schedule())
    coda = scheduler.schedule()
    complete(scheduler, coda)
    # Reserve and launch the other row's final token before trying to grow
    # the blocked row. Its pages remain owned until its CODA receipt.
    owner = scheduler._states["finishing"]
    assert scheduler.reservation.reserve(scheduler, owner, 1, []) is not None
    for _ in range(2):
        plan = scheduler.schedule()
        assert list(plan.num_scheduled_tokens) == ["finishing"]
        complete(scheduler, plan)
    coda = scheduler.schedule()
    assert coda.op is LoopOp.CODA
    poll = scheduler.schedule()
    assert not poll.spans and not poll.finished_req_ids and not complete(scheduler, poll)
    complete(scheduler, coda)
    resumed = scheduler.schedule()
    assert resumed.op is LoopOp.PRELUDE and resumed.num_scheduled_tokens == {"blocked": 1}


def test_kv_page_reuse_matches_native_allocations_and_sliding_eviction(scheduler_factory):
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup

    # Run an actual sliding-window manager; compare all block IDs, including
    # null pages, and the free-block count after every operation.
    spec = AttentionSpec(block_size=4, num_kv_heads=1, head_size=64, dtype=torch.float16)
    group = KVCacheGroup.from_layers(
        {"swa": SlidingWindowManager.layer_config(spec, sliding_window=3)}
    )

    def execute(fast):
        scheduler = scheduler_factory(async_scheduling=True)
        scheduler.kv = KVCacheManager(
            KVCacheConfig(64, [], [group]), 64, 4, 4, enable_caching=False
        )
        scheduler.reservation.page_sizes = {4} if fast else set()
        scheduler.reservation.retention = {(4, 2)}
        req = request("r", 1, max_tokens=14)
        scheduler.add_request(req)
        trace = []
        while not req.is_finished():
            plan = scheduler.schedule()
            trace.append(
                (
                    plan.op,
                    scheduler.kv.get_block_ids("r"),
                    scheduler.kv.block_pool.get_num_free_blocks(),
                )
            )
            complete(scheduler, plan)
        return trace

    assert execute(True) == execute(False)


@pytest.mark.parametrize("boundary", [LoopOp.CODA, LoopOp.PRELUDE])
def test_underfilled_boundary_flushes_at_deadline_with_productive_core(scheduler_factory, boundary):
    scheduler = scheduler_factory(coalesce=True)
    # The long-lived competitor represents successive ready CORE cohorts.
    decode = SimpleNamespace(
        prefill=False,
        produces_token=True,
        next_depth=1,
        next_op=LoopOp.CORE,
        budget_skipped_at=None,
    )
    near = SimpleNamespace(
        prefill=False,
        produces_token=True,
        draft_coda=False,
        next_depth=0,
        next_op=LoopOp.CODA,
        budget_skipped_at=None,
    )
    state = SimpleNamespace(request=SimpleNamespace(num_computed_tokens=16, num_prompt_tokens=8))
    ready = [(state, decode)] * 3
    reserve = []
    if boundary is LoopOp.CODA:
        ready.append((state, near))
    else:
        reserve.append(state)
    bound = 2 * scheduler.layout.num_loops + 2
    choices = []
    for tick in range(bound + 1):
        scheduler._schedule_step = tick
        choices.append(scheduler.boundary.coalesced_op(scheduler, ready, reserve, 4, boundary)[0])
    assert choices == [LoopOp.CORE] * bound + [boundary]


@pytest.mark.parametrize(
    ("exits", "other", "outputs_left", "core_layers", "expected"),
    [
        ((1, 1, 1), (3,), 20, 12, LoopOp.CODA),
        ((1, 1, 1), (3,), 20, 6, LoopOp.CORE),
        ((1, 1), (3, 3), 20, 12, LoopOp.CORE),
        ((1, 2), (3, 3), 20, 12, LoopOp.CORE),
        ((1, 2), (3, 3), 1, 12, LoopOp.CORE),
    ],
)
def test_partial_boundary_prices_layer_work_even_near_completion(
    scheduler_factory, exits, other, outputs_left, core_layers, expected
):
    scheduler = scheduler_factory(coalesce=True, compact=True, core_layers=core_layers)
    state = SimpleNamespace(
        request=SimpleNamespace(num_output_tokens=1, max_tokens=2 + outputs_left)
    )
    ready = []
    for i, target in enumerate(exits + other):
        op = LoopOp.CODA if i < len(exits) else LoopOp.CORE
        work = SimpleNamespace(
            prefill=False,
            next_op=op,
            next_depth=1,
            depth_limit=target,
            budget_skipped_at=None,
            draft_coda=False,
            produces_token=True,
        )
        ready.append((state, work))
    assert (
        scheduler.boundary.coalesced_op(scheduler, ready, [], len(ready), LoopOp.CORE)[0]
        is expected
    )


def test_partial_boundary_waits_one_core_to_include_short_exits(scheduler_factory):
    scheduler = scheduler_factory(coalesce=True, compact=True)
    scheduler.max_num_seqs = scheduler.max_num_scheduled_tokens = 20

    def choose(completed):
        ready = []
        state = SimpleNamespace(request=SimpleNamespace(max_tokens=128, num_output_tokens=1))
        for target in (1,) * 12 + (2,) * 5 + (3,) * 3:
            work = SimpleNamespace(
                prefill=False,
                next_op=LoopOp.CODA if target <= completed else LoopOp.CORE,
                next_depth=completed,
                depth_limit=target,
                budget_skipped_at=None,
                produces_token=True,
                draft_coda=False,
            )
            ready.append((state, work))
        return scheduler.boundary.coalesced_op(scheduler, ready, [], len(ready), LoopOp.CORE)[0]

    assert choose(1) is LoopOp.CORE
    assert choose(2) is LoopOp.CODA


def test_state_slots_price_coalescing_as_homogeneous(scheduler_factory):
    scheduler = scheduler_factory(coalesce=True, compact=True, decode_state_slots=True)
    assert not scheduler.boundary.mixed
    assert scheduler.boundary.split_interval == 2 * scheduler.layout.num_loops


def test_coalescing_rejects_conflicting_token_policies(scheduler_factory):
    with pytest.raises(ValueError, match="rlt_coalesce_boundaries"):
        scheduler_factory(coalesce=True, finish_decode_token=True)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_decode_frame_keeps_plan_deltas_independent_and_honors_pause_and_abort(
    scheduler_factory, asynchronous
):
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(asynchronous, finish_decode_token=True)
    for req_id in ("left", "right"):
        scheduler.add_request(request(req_id, 3, max_tokens=4))
    for _ in range(6):
        complete(scheduler, scheduler.schedule())
    first = scheduler.schedule()
    assert first.op is LoopOp.CORE and first.spans[0].depth == 0
    complete(scheduler, first)
    second = scheduler.schedule()
    assert second.spans[0].depth == 1 and second.step_id == first.step_id + 1
    assert second.num_scheduled_tokens == first.num_scheduled_tokens == {"left": 1, "right": 1}
    assert second.iteration_details == first.iteration_details
    assert second.scheduled_cached_reqs.num_computed_tokens == [3, 3]
    assert second.scheduled_cached_reqs.num_output_tokens == [1, 1]
    assert second.scheduled_cached_reqs.new_block_ids == [None, None]
    assert second.scheduled_cached_reqs.req_ids is not first.scheduled_cached_reqs.req_ids
    scheduler.set_pause_state(PauseState.PAUSED_ALL)
    assert not scheduler.schedule().spans
    scheduler.finish_requests("left", RequestStatus.FINISHED_ABORTED)
    complete(scheduler, second)
    scheduler.set_pause_state(PauseState.UNPAUSED)
    last = scheduler.schedule()
    assert [(s.request_id, s.depth) for s in last.spans] == [("right", 2)]
    assert last.finished_req_ids == {"left"}


@pytest.mark.parametrize("coalesce", (False, True))
def test_failed_decode_page_growth_runs_an_already_reserved_core(scheduler_factory, coalesce):
    scheduler = scheduler_factory(coalesce=coalesce)
    for req_id, depth in (("blocked", 1), ("owner", 2)):
        scheduler.add_request(request(req_id, depth, prompt=[1, 2, 3, 4], max_tokens=5))
    for _ in range(5):
        complete(scheduler, scheduler.schedule())
    owner = scheduler._states["owner"]
    work = scheduler.reservation.reserve(scheduler, owner, 1, [])
    prelude = scheduler._make_span(owner.request, work, LoopOp.PRELUDE)
    scheduler._advance(work, LoopOp.PRELUDE, prelude, exited=False)
    pool = scheduler.kv.block_pool
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        plan = scheduler.schedule()
        assert plan.op is LoopOp.CORE and [s.request_id for s in plan.spans] == ["owner"]
        assert not plan.finished_req_ids
    finally:
        pool.free_blocks(held)


def test_waiting_cancel_delivers_the_sole_client_notification(scheduler_factory):
    from vllm.v1.request import RequestStatus

    scheduler = scheduler_factory(include_finished_set=True)
    scheduler.add_request(request("waiting"))
    scheduler.finish_requests("waiting", RequestStatus.FINISHED_ABORTED)
    assert scheduler.get_num_unfinished_requests() == 0 and scheduler.has_finished_requests()
    result = complete(scheduler, scheduler.schedule())
    assert result[0].finished_requests == {"waiting"} and not result[0].outputs
    assert not scheduler.has_finished_requests()


@pytest.mark.parametrize(
    ("mode", "prompts", "decode"),
    [
        ("FULL_DECODE_ONLY", (), (1, 2, 4)),
        ("PIECEWISE", (1, 3, 128), (1, 3)),
        ("NONE", (), ()),
    ],
)
def test_prompt_admission_prices_only_available_capture_modes(
    scheduler_factory, mode, prompts, decode
):
    from vllm.config.compilation import CUDAGraphMode

    scheduler = scheduler_factory(
        finish_decode_token=True,
        graph_mode=CUDAGraphMode[mode],
        capture_sizes=(1, 3, 128, 256),
        token_budget=512,
        max_model_len=32,
    )
    assert scheduler.boundary.prompt_sizes == prompts
    assert scheduler.boundary.decode_sizes == decode


@pytest.mark.parametrize(("ordinary", "caching"), [(False, False), (True, True)])
def test_only_uncached_ordinary_reservations_inspect_private_managers(ordinary, caching):
    pytest.importorskip("vllm")
    from vllm_rlt.core.kv_reservation import KVReservation

    class Manager:
        enable_caching = caching

        @property
        def coordinator(self):
            pytest.fail("ineligible reservation read the private coordinator")

    for manager in (Manager(), SimpleNamespace(enable_caching=False)):
        reservation = KVReservation(manager, ordinary)
        assert not reservation.page_sizes and not reservation.retention


def test_compiled_ouro_activation_follows_model_layout(scheduler_factory):
    with pytest.raises(ValueError, match="requires an Ouro model"):
        scheduler_factory(silu_and_mul=True)
    assert scheduler_factory(ouro=True, silu_and_mul=True).layout.early_exit
