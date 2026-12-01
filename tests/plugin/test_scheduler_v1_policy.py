"""Stage 1 decision fixtures, with real KV reservations and scheduler receipts."""

from argparse import ArgumentParser
from collections import Counter, deque
from dataclasses import replace

import pytest

from tests.plugin.test_loop_scheduler import complete, request
from vllm_rlt.config import POLICY_ORDERS, LoopRuntimeConfig
from vllm_rlt.core.batch_builder import BatchBuilder
from vllm_rlt.core.loop import LoopOp
from vllm_rlt.core.policy import ScheduleOp as Op
from vllm_rlt.core.policy import dispatch_saving, estimate_batches, is_full, policy_order
from vllm_rlt.core.queue import QueueStats, ReadyQueueView
from vllm_rlt.entrypoints.runtime_args import add_runtime_args, apply_runtime_args

PRE, CORE, CODA = LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA
pytest_plugins = ("tests.plugin.test_loop_scheduler",)


@pytest.fixture
def make_v1(scheduler_factory):
    def make(*, tokens=64, slots=64, **kwargs):
        options = {
            "rlt_scheduler_policy": "v1",
            "rlt_mixed_core": True,
            **kwargs.pop("additional_config", {}),
        }
        return scheduler_factory(
            max_num_seqs=slots, max_num_batched_tokens=tokens, additional_config=options, **kwargs
        )

    return make


def seed(s, name, op, rows=1, *, depth=0, decode=False, prompt=None, **kwargs):
    """Prepare an entry or advance a real reserved span to the requested queue."""
    from vllm.v1.request import RequestStatus

    req = request(name, prompt=prompt or [1] * (1 if decode else rows), **kwargs)
    req.arrival_time = len(s._states)
    s.add_request(req)
    state = s._states[name]
    if decode:
        req.append_output_token_ids(11)
        req.num_computed_tokens = req.num_prompt_tokens
        req.status = RequestStatus.RUNNING
        state.known_to_worker = True
    if op is PRE:
        return state
    work = s._reserve_span(state, rows, [], allow_preemption=False)
    assert work is not None and work.count == rows
    work.next_op = op
    work.next_depth = depth
    work.completed_depth = depth if op is CODA else depth - 1
    return state


def view(s):
    return ReadyQueueView(s, s._ready_work(False, s._prefill_capacity()))


def dispatch(s, expected):
    plan = s.schedule()
    assert s.last_selected_op == expected
    return plan


@pytest.mark.parametrize("loops", (1, 2, 3))
@pytest.mark.parametrize("batch_size", (1, 4))
@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_uniform_decode_fuses_a_whole_token(make_v1, loops, batch_size, async_scheduling):
    s = make_v1(async_scheduling=async_scheduling)
    free = s.kv.block_pool.get_num_free_blocks()
    requests = [request(str(i), loops=loops, max_tokens=3) for i in range(batch_size)]
    for req in requests:
        s.add_request(req)
    for op in (PRE, CORE, CORE, CORE, CODA):
        prefill = s.schedule()
        assert prefill.op is op and not prefill.fused_token
        assert len(prefill.spans) == batch_size and all(span.prefill for span in prefill.spans)
        complete(s, prefill)

    def submit(position):
        before = s._dispatch_step
        plan = dispatch(s, Op.PRELUDE_SUBMIT)
        assert plan.op is CODA and plan.fused_token and plan.core_end_depth == loops - 1
        assert s._dispatch_step - before == loops + 2
        assert plan.num_scheduled_tokens == {req.request_id: 1 for req in requests}
        assert all(
            span.token_start == position and span.depth == 0 and span.last_core and span.sample
            for span in plan.spans
        )
        work = [s._states[req.request_id].spans[position] for req in requests]
        assert all(item.next_op is None and item.completed_depth == -1 for item in work)
        return plan, work

    first, first_work = submit(3)
    if async_scheduling:
        last, last_work = submit(4)
        assert all(item.awaiting_coda_at == 3 for item in last_work)
        assert all(req.num_output_placeholders == 2 for req in requests)
    assert not s.schedule().spans
    assert all(req.num_computed_tokens == 3 and req.num_output_tokens == 1 for req in requests)

    assert len(complete(s, first, token=43)[0].outputs) == batch_size
    assert all(item.completed_depth == loops - 1 for item in first_work)
    if not async_scheduling:
        last, last_work = submit(4)
    assert all(item.awaiting_coda_at is None for item in last_work)
    assert not s.schedule().spans
    outputs = complete(s, last, token=44)[0].outputs
    assert len(outputs) == batch_size and all(str(out.finish_reason) == "length" for out in outputs)
    assert all(item.completed_depth == loops - 1 for item in last_work)
    for req in requests:
        assert list(req.output_token_ids) == [42, 43, 44]
        assert req.num_computed_tokens == 5 and not req.num_output_placeholders
    assert not s._states and not s._in_flight and s.kv.block_pool.get_num_free_blocks() == free
    assert s.schedule().finished_req_ids == {req.request_id for req in requests}


@pytest.mark.parametrize("depths", ((1, 3) * 4, (1, 1, 2, 3) * 8), ids=("w6-c8", "mixed-c32"))
def test_mixed_depth_preludes_remain_one_unfused_cohort(make_v1, depths):
    s = make_v1()
    for index, depth in enumerate(depths):
        seed(s, str(index), PRE, decode=True, loops=depth)
    plan = s.schedule()
    assert plan.op is PRE and not plan.fused_token and plan.core_end_depth is None
    assert len(plan.spans) == len(depths) and not any(span.sample for span in plan.spans)


@pytest.mark.parametrize("stage", (PRE, CORE, CODA, "prefill"))
def test_fused_token_yields_to_other_ready_work(make_v1, stage):
    s = make_v1(tokens=1)
    first = seed(s, "first", PRE, decode=True)
    seed(s, "other", PRE if stage == "prefill" else stage, decode=stage != "prefill")
    s._dispatch_step = s.options.v1_aging_steps
    first.ready_dispatch = 0
    plan = dispatch(s, Op.AGING_SUBMIT)
    assert plan.op is PRE and plan.num_scheduled_tokens == {"first": 1}
    assert not plan.fused_token


@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_fused_token_yields_to_another_inflight_request(make_v1, async_scheduling):
    s = make_v1(async_scheduling=async_scheduling)
    seed(s, "finishing", CODA, decode=True, max_tokens=2)
    pending = s.schedule()
    seed(s, "ready", PRE, decode=True)
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert pending.op is CODA and plan.op is PRE and not plan.fused_token
    assert plan.num_scheduled_tokens == {"ready": 1}


@pytest.mark.parametrize("core_pending", (False, True))
def test_fused_token_lookahead_requires_only_coda_in_flight(make_v1, core_pending):
    s = make_v1(async_scheduling=True)
    state = seed(s, "decode", CORE, depth=2, decode=True, max_tokens=4)
    core, coda = s.schedule(), s.schedule()
    assert core.op is CORE and coda.op is CODA and state.in_flight == 2
    if not core_pending:
        complete(s, core)
    lookahead = s.schedule()
    assert lookahead.op is (PRE if core_pending else CODA)
    assert lookahead.fused_token is not core_pending
    assert state.spans[lookahead.spans[0].token_start].awaiting_coda_at == coda.spans[0].token_start


@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_abort_one_row_of_a_fused_token(make_v1, async_scheduling):
    s = make_v1(async_scheduling=async_scheduling)
    free = s.kv.block_pool.get_num_free_blocks()
    keep, cancel = [
        seed(s, name, PRE, decode=True, max_tokens=2).request for name in ("keep", "cancel")
    ]
    plan = s.schedule()
    assert plan.fused_token and len(plan.spans) == 2
    blocks = s.kv.get_block_ids("cancel")
    assert any(blocks) and s.finish_requests("cancel", aborted()) == [cancel]
    assert s.kv.get_block_ids("cancel") == blocks and not s.schedule().spans
    outputs = complete(s, plan)[0].outputs
    assert [(out.request_id, out.new_token_ids) for out in outputs] == [("keep", [42])]
    assert list(keep.output_token_ids) == [11, 42] and list(cancel.output_token_ids) == [11]
    assert not cancel.num_output_placeholders and not s._states and not s._in_flight
    assert s.kv.block_pool.get_num_free_blocks() == free
    assert s.schedule().finished_req_ids == {"keep", "cancel"}


def test_decode_recomputing_known_output_does_not_sample(make_v1):
    s = make_v1(tokens=1)
    state = seed(s, "recompute", PRE, decode=True)
    state.request.append_output_token_ids(12)
    plan = s.schedule()
    assert plan.op is PRE and not plan.fused_token and not plan.spans[0].sample
    assert not state.spans[plan.spans[0].token_start].produces_token


@pytest.mark.parametrize("async_scheduling", (False, True), ids=("sync", "async"))
def test_uniform_decode_chains_all_core_depths(make_v1, async_scheduling):
    s = make_v1(async_scheduling=async_scheduling)
    states = [seed(s, name, CORE, decode=True, loops=3, max_tokens=2) for name in ("a", "b")]
    work = [next(iter(state.spans.values())) for state in states]

    chain = dispatch(s, Op.CORE_BEST_EFFORT)
    assert chain.op is CORE and chain.core_end_depth == 2
    assert chain.num_scheduled_tokens == {"a": 1, "b": 1}
    assert all(span.depth == 0 and span.last_core and not span.sample for span in chain.spans)
    assert s._dispatch_step == 3
    assert all(item.completed_depth == -1 for item in work)
    if async_scheduling:
        assert all(item.next_op is CODA and item.next_depth == 2 for item in work)
        coda = dispatch(s, Op.CODA_SUBMIT)
    else:
        assert all(item.next_op is None for item in work)
        assert not dispatch(s, None).spans

    assert not complete(s, chain)
    assert all(item.completed_depth == 2 and item.next_depth == 2 for item in work)
    if not async_scheduling:
        assert all(item.next_op is CODA for item in work)
        coda = dispatch(s, Op.CODA_SUBMIT)
    assert coda.op is CODA and all(span.depth == 2 for span in coda.spans)
    assert not dispatch(s, None).spans
    outputs = complete(s, coda)[0].outputs
    assert {out.request_id: out.new_token_ids for out in outputs} == {"a": [42], "b": [42]}
    assert not s._states and not s._in_flight


def test_mixed_depth_limits_chain_only_after_the_shallow_core_finishes(make_v1):
    s = make_v1()
    seed(s, "shallow", CORE, decode=True, loops=1)
    seed(s, "deep", CORE, decode=True, loops=3)
    core = dispatch(s, Op.CORE_BEST_EFFORT)
    assert core.core_end_depth is None
    assert [(span.request_id, span.depth, span.last_core) for span in core.spans] == [
        ("shallow", 0, True),
        ("deep", 0, False),
    ]
    complete(s, core)

    chain = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert chain.core_end_depth == 2
    assert [(span.request_id, span.depth) for span in chain.spans] == [("deep", 1)]
    complete(s, chain)
    coda = dispatch(s, Op.CODA_SUBMIT)
    assert [(span.request_id, span.depth) for span in coda.spans] == [("shallow", 0), ("deep", 2)]


@pytest.mark.parametrize(
    ("settings", "decode"),
    (
        pytest.param({}, False, id="prefill"),
        pytest.param({"speculate": True}, True, id="self-speculation"),
        pytest.param(
            {"async_scheduling": True, "speculate": True, "pipeline": True},
            True,
            id="decode-pipeline",
        ),
        pytest.param({"ouro": True}, True, id="ouro"),
        pytest.param({"data_parallel_size": 2}, True, id="data-parallel"),
        pytest.param({"additional_config": {"rlt_scheduler_policy": "legacy"}}, True, id="legacy"),
    ),
)
@pytest.mark.parametrize("stage", (PRE, CORE))
def test_chaining_requires_ordinary_v1_inkling_decode(make_v1, settings, decode, stage):
    s = make_v1(**settings)
    seed(s, "row", stage, decode=decode, depth=1, loops=3)
    plan = s.schedule()
    assert not plan.fused_token and plan.core_end_depth is None
    assert plan.op is (CORE if stage is CORE else s.layout.first_op)
    assert plan.spans[0].depth == int(stage is CORE) and not plan.spans[0].last_core
    assert s._dispatch_step == 1


@pytest.mark.parametrize(
    ("age", "full_core", "selected_op", "end_depth"),
    (
        (1, True, Op.SAME_DEPTH_CORE_FULL, 2),
        (2, True, Op.SAME_DEPTH_CORE_FULL, None),
        (4, True, Op.AGING_SUBMIT, None),
        (1, False, Op.CORE_BEST_EFFORT, None),
    ),
)
def test_core_chain_respects_unselected_work_aging_and_policy(
    make_v1, age, full_core, selected_op, end_depth
):
    s = make_v1(
        tokens=1,
        additional_config={"rlt_v1_aging_steps": 4, "rlt_v1_enable_full_core": full_core},
    )
    seed(s, "decode", CORE, decode=True, loops=3)
    waiting = seed(s, "waiting", PRE, decode=True)
    s._dispatch_step = 4
    waiting.ready_dispatch = s._dispatch_step - age

    plan = dispatch(s, selected_op)
    assert plan.op is (PRE if selected_op is Op.AGING_SUBMIT else CORE)
    assert plan.core_end_depth == end_depth
    assert s._dispatch_step == (5 if end_depth is None else 7)


@pytest.mark.parametrize(
    "async_scheduling,coda_in_flight", ((False, False), (True, False), (True, True))
)
def test_abort_waits_for_chained_core_before_releasing_kv(
    make_v1, async_scheduling, coda_in_flight
):
    from vllm.v1.request import RequestStatus

    s = make_v1(async_scheduling=async_scheduling)
    pool = s.kv.block_pool
    initial_free = pool.get_num_free_blocks()
    state = seed(s, "decode", CORE, decode=True, loops=3, max_tokens=2)
    chain = dispatch(s, Op.CORE_BEST_EFFORT)
    assert chain.core_end_depth == 2 and state.in_flight == 1
    coda = dispatch(s, Op.CODA_SUBMIT) if coda_in_flight else None

    allocated_free = pool.get_num_free_blocks()
    assert allocated_free < initial_free
    assert s.finish_requests("decode", RequestStatus.FINISHED_ABORTED) == [state.request]
    assert s.has_request("decode") and pool.get_num_free_blocks() == allocated_free
    assert not dispatch(s, None).finished_req_ids
    assert not complete(s, chain)
    if coda is not None:
        assert s.has_request("decode") and state.in_flight == 1
        assert pool.get_num_free_blocks() == allocated_free
        assert not complete(s, coda)

    assert state.in_flight == 0 and not s._states and not s._in_flight
    assert pool.get_num_free_blocks() == initial_free
    assert dispatch(s, None).finished_req_ids == {"decode"}


def test_integer_metrics_and_slot_limit():
    assert is_full(3, 3, 64, 3)
    assert not is_full(63, 2, 64, 3)
    assert estimate_batches(0, 0, 64, 3) == 0
    assert estimate_batches(4, 4, 64, 3) == 2
    assert dispatch_saving(40, 1, 40, 1, 64, 8) == 0
    assert dispatch_saving(16, 1, 48, 1, 64, 8) == 1
    assert dispatch_saving(2, 2, 2, 2, 64, 3) == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("scheduler_policy", "v2"),
        ("scheduler_policy", True),
        ("v1_policy_order", "policy_d_graph"),
        ("v1_policy_order", []),
        ("v1_aging_steps", False),
        ("v1_aging_steps", 0),
        ("v1_aging_steps", 2.0),
        ("v1_enable_merge", 1),
        ("v1_enable_decode_reservation", "true"),
    ],
)
def test_config_validation(key, value):
    with pytest.raises(ValueError, match=f"rlt_{key}"):
        LoopRuntimeConfig.from_additional_config({f"rlt_{key}": value})


@pytest.mark.parametrize(
    ("flags", "policy", "aging"),
    [
        ([], "v1", 16),
        (["--rlt-scheduler-policy", "legacy"], "legacy", 16),
        (["--rlt-v1-aging-steps", "4"], "v1", 4),
        (["--rlt-scheduler-policy", "v1", "--rlt-v1-aging-steps", "3"], "v1", 3),
    ],
)
def test_cli_scheduler_options(flags, policy, aging):
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={},
        async_scheduling=True,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    args = parser.parse_args(flags)
    apply_runtime_args(args)
    config = LoopRuntimeConfig.from_additional_config(args.additional_config)
    assert (config.scheduler_policy, config.v1_aging_steps) == (policy, aging)


def test_policy_order_is_additional_config_only():
    parser = ArgumentParser()
    add_runtime_args(parser)
    flags = ["--rlt-v1-policy-order", "policy_d"]
    _, unrecognized = parser.parse_known_args(flags)
    assert unrecognized == flags

    for order in ("policy_a", "policy_b", "policy_c", "policy_d"):
        config = LoopRuntimeConfig.from_additional_config({"rlt_v1_policy_order": order})
        assert config.v1_policy_order == order


@pytest.mark.parametrize(
    "field",
    [
        "v1_enable_merge",
        "v1_enable_coda_for_prelude_merge",
        "v1_enable_full_core",
        "v1_enable_cross_depth",
        "v1_enable_decode_reservation",
    ],
)
def test_ablation_options_are_additional_config_only(field):
    parser = ArgumentParser()
    key = f"rlt_{field}"
    parser.set_defaults(
        additional_config={key: False, "rlt_scheduler_policy": "legacy"},
        async_scheduling=True,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    option = key.replace("_", "-")
    flags = [f"--{option}", f"--no-{option}"]
    args, unrecognized = parser.parse_known_args(flags)
    assert unrecognized == flags
    apply_runtime_args(args)
    config = LoopRuntimeConfig.from_additional_config(args.additional_config)
    assert config.scheduler_policy == "legacy"
    assert getattr(config, field) is False


@pytest.mark.parametrize(
    ("merge", "full", "reservation"),
    [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (True, True, True),
    ],
)
def test_ablation_switches(merge, full, reservation):
    config = LoopRuntimeConfig(
        v1_enable_merge=merge, v1_enable_full_core=full, v1_enable_decode_reservation=reservation
    )
    order = policy_order(config)
    assert order[0] is Op.AGING_SUBMIT
    assert order[-3:] == (Op.CODA_SUBMIT, Op.CORE_BEST_EFFORT, Op.PRELUDE_SUBMIT)
    assert (Op.SAME_DEPTH_CORE_FULL in order) == (Op.CROSS_DEPTH_CORE_FULL in order) == full
    assert (Op.CORE_FOR_CODA_MERGE in order) == (Op.PRELUDE_FOR_CORE_REFILL in order) == merge
    assert (Op.CODA_FOR_PRELUDE_MERGE in order) == merge


@pytest.mark.parametrize(
    ("a", "b", "expected", "count"),
    [
        (64, 0, Op.SAME_DEPTH_CORE_FULL, 64),  # C1
        (32, 32, Op.CROSS_DEPTH_CORE_FULL, 64),  # C2
        (64, 32, Op.SAME_DEPTH_CORE_FULL, 64),  # C3
        (16, 8, Op.CORE_BEST_EFFORT, 24),  # C8
    ],
)
def test_core_decisions(make_v1, a, b, expected, count):
    s = make_v1()
    if b:  # Put the competing depth first to exercise anchor selection.
        seed(s, "d1", CORE, b, depth=1)
    seed(s, "d0", CORE, a)
    plan = dispatch(s, expected)
    assert plan.total_num_scheduled_tokens == count
    assert {i.depth for i in plan.spans} == ({0, 1} if 0 < a < 64 else {0})


def test_c4_exit_first_despite_prelude_and_earlier_nonexit(make_v1):
    s = make_v1(additional_config={"rlt_v1_policy_order": "policy_c"})
    seed(s, "busy", CORE, 48, depth=0)
    seed(s, "target", CODA, 16, depth=2)
    seed(s, "exit", CORE, 48, depth=2)
    seed(s, "unrelated", PRE, 64)
    step = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert step.num_scheduled_tokens == {"exit": 48}
    complete(s, step)
    step = dispatch(s, Op.CODA_SUBMIT)
    assert step.num_scheduled_tokens == {"target": 16, "exit": 48}


@pytest.mark.parametrize(
    ("core", "prelude", "expected"),
    [
        (40, 24, Op.SAME_DEPTH_CORE_FULL),
        (16, 16, Op.CORE_BEST_EFFORT),
    ],
)
def test_c5_c6_prefill_refills_core(make_v1, core, prelude, expected):
    s = make_v1()
    seed(s, "core", CORE, core)
    seed(s, "entry", PRE, prelude)
    step = dispatch(s, Op.PRELUDE_FOR_CORE_REFILL)
    complete(s, step)
    together = dispatch(s, expected)
    assert together.num_scheduled_tokens == {"core": core, "entry": prelude}


def test_c7_indivisible_exits_cannot_save_a_dispatch(make_v1):
    s = make_v1()
    seed(s, "core", CORE, 40, depth=2)
    seed(s, "coda", CODA, 40, depth=2)
    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 40}


def test_c9_mixed_core_full_and_indivisible_gap(make_v1):
    s = make_v1()
    seed(s, "large", CORE, 62)
    seed(s, "cannot-fit", CORE, 4)
    seed(s, "a", CORE, decode=True)
    seed(s, "b", CORE, decode=True)
    step = dispatch(s, Op.SAME_DEPTH_CORE_FULL)
    assert step.num_scheduled_tokens == {"large": 62, "a": 1, "b": 1}
    assert next(iter(s._states["cannot-fit"].spans.values())).count == 4


@pytest.mark.parametrize("aged", [False, True])
@pytest.mark.parametrize("reserve", [False, True])
def test_c10_prelude_decode_reservation_and_aging(make_v1, aged, reserve):
    s = make_v1(
        additional_config={"rlt_v1_enable_decode_reservation": reserve, "rlt_v1_aging_steps": 8}
    )
    prompt = seed(s, "prompt", PRE, 64)
    seed(s, "d1", PRE, decode=True)
    seed(s, "d2", PRE, decode=True)
    if aged:
        s._dispatch_step, prompt.ready_dispatch = 8, 0
    plan = dispatch(s, Op.AGING_SUBMIT if aged else Op.PRELUDE_SUBMIT)
    expected = {"prompt": 62, "d1": 1, "d2": 1} if reserve else {"prompt": 64}
    assert plan.num_scheduled_tokens == expected


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_reserve_for_decode_prelude_and_already_ready_core0(make_v1, async_scheduling):
    s = make_v1(tokens=8, slots=4, async_scheduling=async_scheduling)
    seed(s, "prompt", PRE, 8)
    seed(s, "entry", PRE, decode=True)
    seed(s, "core", CORE, decode=True)
    plan = dispatch(s, Op.PRELUDE_FOR_CORE_REFILL)
    assert plan.num_scheduled_tokens == {"prompt": 6, "entry": 1}
    complete(s, plan)
    assert dispatch(s, Op.SAME_DEPTH_CORE_FULL).num_scheduled_tokens == {
        "prompt": 6,
        "entry": 1,
        "core": 1,
    }


def test_c11_aging_under_sustained_full_core_counts_only_dispatches(make_v1):
    from vllm.v1.core.sched.interface import PauseState

    s = make_v1(tokens=8, additional_config={"rlt_v1_aging_steps": 2})
    seed(s, "old-coda", CODA, 1, depth=2, max_tokens=1)
    seed(s, "old-entry", PRE, 1)
    seed(s, "full", CORE, 8)
    complete(s, dispatch(s, Op.SAME_DEPTH_CORE_FULL))
    s.set_pause_state(PauseState.PAUSED_ALL)
    for _ in range(4):
        assert not dispatch(s, None).spans
    assert s._dispatch_step == 1
    s.set_pause_state(PauseState.UNPAUSED)
    complete(s, dispatch(s, Op.SAME_DEPTH_CORE_FULL))
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"old-coda": 1}
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"old-entry": 1}
    assert s._dispatch_step == 4


def test_aging_core_entry_shares_with_same_stage_decode(make_v1):
    s = make_v1(ouro=True, tokens=8, additional_config={"rlt_v1_aging_steps": 8})
    prompt = seed(s, "prompt", PRE, 8)  # An unreserved Ouro entry starts at CORE.
    seed(s, "d1", CORE, decode=True)
    seed(s, "d2", CORE, decode=True)
    s._dispatch_step, prompt.ready_dispatch = 8, 0
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"prompt": 6, "d1": 1, "d2": 1}


def test_c12_basic_fallback_order_and_slot_full(make_v1):
    s = make_v1(
        tokens=64,
        slots=4,
        additional_config={
            "rlt_v1_enable_full_core": False,
            "rlt_v1_enable_merge": False,
        },
    )
    seed(s, "core", CORE, decode=True)
    seed(s, "entry", PRE)
    seed(s, "coda", CODA, decode=True, depth=2)
    assert dispatch(s, Op.CODA_SUBMIT).op is CODA
    assert dispatch(s, Op.CORE_BEST_EFFORT).op is CORE
    assert dispatch(s, Op.PRELUDE_SUBMIT).op is PRE
    assert not dispatch(s, None).spans
    s = make_v1(tokens=64, slots=2)
    for name in "ab":
        seed(s, name, CORE, decode=True)
    step = dispatch(s, Op.SAME_DEPTH_CORE_FULL)
    assert len(step.spans) == step.total_num_scheduled_tokens == 2


@pytest.mark.parametrize(
    ("shallow", "deep", "priority", "expected_depth"),
    [(1, 3, 0, 1), (3, 1, 0, 0), (2, 2, 0, 1), (1, 3, -1, 0)],
)
def test_best_effort_core_wave_size_depth_and_request_priority(
    make_v1, shallow, deep, priority, expected_depth
):
    s = make_v1(policy="priority", additional_config={"rlt_cross_depth_decode": False})
    for i in range(shallow):
        state = seed(s, f"shallow-{i}", CORE, decode=True, priority=priority)
        next(iter(state.spans.values())).ready_dispatch = 0
    s._dispatch_step = 1
    for i in range(deep):
        seed(s, f"deep-{i}", CORE, decode=True, depth=1)
    plan = dispatch(s, Op.CORE_BEST_EFFORT)
    assert {i.depth for i in plan.spans} == {expected_depth}
    assert len(plan.spans) == (deep if expected_depth else shallow)


@pytest.mark.parametrize(
    ("stage", "size", "priority", "prefill", "winner"),
    [
        (CORE, 3, 0, False, Op.CORE_BEST_EFFORT),
        (PRE, 3, 0, False, Op.PRELUDE_SUBMIT),
        (CORE, 3, 1, False, Op.CODA_SUBMIT),
        (PRE, 3, 0, True, Op.CODA_SUBMIT),
        (CORE, 1, 0, False, Op.CODA_SUBMIT),
    ],
)
def test_block_fallback_chooses_largest_decode_batch_at_same_priority(
    make_v1, stage, size, priority, prefill, winner
):
    s = make_v1(speculate=True, policy="priority", additional_config={"rlt_speculative_tokens": 4})
    coda = seed(s, "coda", CODA, depth=2, decode=True, max_tokens=12)
    verify = next(iter(coda.spans.values()))
    verify.count = verify.block.width
    for i in range(size):
        seed(
            s,
            f"peer-{i}",
            stage,
            depth=1 if stage is CORE else 0,
            decode=not prefill,
            priority=priority,
            max_tokens=12,
        )
    plan = dispatch(s, winner)
    assert len(plan.spans) == (1 if winner is Op.CODA_SUBMIT else size)


@pytest.mark.parametrize("wide_priority", [0, -1])
def test_coda_submit_compares_compatible_cohorts_by_priority_then_slots(make_v1, wide_priority):
    s = make_v1(speculate=True, policy="priority", additional_config={"rlt_speculative_tokens": 4})
    cohorts = (("wide", 6, wide_priority), ("narrow-0", 3, 0), ("narrow-1", 3, 0))
    for name, limit, priority in cohorts:
        state = seed(s, name, CODA, depth=2, decode=True, max_tokens=limit, priority=priority)
        verify = next(iter(state.spans.values()))
        verify.count = verify.block.width
    for index in range(2):
        seed(s, f"core-{index}", CORE, decode=True, max_tokens=6)
    plan = dispatch(s, Op.CODA_SUBMIT)
    assert plan.num_scheduled_tokens == (
        {"wide": 5} if wide_priority < 0 else {"narrow-0": 2, "narrow-1": 2}
    )


def test_coda_for_prelude_merge_uses_its_own_producer_group(make_v1):
    s = make_v1(speculate=True, additional_config={"rlt_speculative_tokens": 4})
    seed(s, "continuing", CODA, decode=True, loops=1, max_tokens=6)
    for name in ("draft-0", "draft-1"):
        draft = seed(s, name, CODA, decode=True, max_tokens=6)
        next(iter(draft.spans.values())).draft_coda = True
    seed(s, "prompt", PRE, 2)
    assert dispatch(s, Op.CODA_FOR_PRELUDE_MERGE).num_scheduled_tokens == {"continuing": 1}


@pytest.mark.parametrize(
    ("prelude_rows", "core_rows", "core_priority", "coda_ready", "second"),
    [
        (8, 6, 0, False, Op.PRELUDE_SUBMIT),
        (7, 6, 0, False, Op.CORE_BEST_EFFORT),
        (8, 8, 0, False, Op.CORE_BEST_EFFORT),
        (8, 6, 0, True, Op.CORE_BEST_EFFORT),
        (8, 6, -1, False, Op.CORE_BEST_EFFORT),
    ],
)
def test_block_prefill_fallback_order(
    make_v1, prelude_rows, core_rows, core_priority, coda_ready, second
):
    s = make_v1(
        tokens=8, speculate=True, policy="priority", additional_config={"rlt_speculative_tokens": 4}
    )
    seed(s, "prompt", PRE, prelude_rows)
    seed(s, "core", CORE, core_rows, depth=1, priority=core_priority)
    if coda_ready:
        seed(s, "coda", CODA, depth=2)
    order = BatchBuilder(s, view(s), s._prefill_capacity()).fallback_order()
    assert order[:2] == (Op.CODA_SUBMIT, second)


@pytest.mark.parametrize(
    ("spec_tokens", "prefill", "age"),
    [(4, False, 27), (4, True, 16), (1, False, 16), (1, True, 16)],
)
def test_aging_threshold_for_prefill_and_speculative_decode(make_v1, spec_tokens, prefill, age):
    s = make_v1(speculate=True, additional_config={"rlt_speculative_tokens": spec_tokens})
    state = seed(s, "waiting", CODA, depth=2, decode=not prefill, max_tokens=12)
    work = next(iter(state.spans.values()))
    if work.block:
        work.count = work.block.width
    work.ready_dispatch = 0
    s._dispatch_step = age - 1
    assert view(s).oldest_overdue_work() is None
    s._dispatch_step = age
    assert dispatch(s, Op.AGING_SUBMIT).num_scheduled_tokens == {"waiting": work.count}


@pytest.mark.parametrize("aging", (None, 4), ids=("default16", "explicit4"))
@pytest.mark.parametrize("overdue", (False, True))
def test_single_core_preserves_full_and_aging_selection(make_v1, monkeypatch, aging, overdue):
    from vllm_rlt.core import scheduler as scheduler_module

    settings = {} if aging is None else {"rlt_v1_aging_steps": aging}
    s = make_v1(slots=1, additional_config=settings)
    state = seed(s, "decode", CORE, decode=True)
    next(iter(state.spans.values())).ready_dispatch = 0
    s._dispatch_step = (16 if aging is None else aging) - int(not overdue)
    if not overdue:

        def unexpected_builder(*args):
            pytest.fail("a sole non-overdue CORE should bypass batch construction")

        monkeypatch.setattr(scheduler_module, "BatchBuilder", unexpected_builder)
    op = Op.AGING_SUBMIT if overdue else Op.SAME_DEPTH_CORE_FULL
    assert dispatch(s, op).num_scheduled_tokens == {"decode": 1}


@pytest.mark.parametrize("async_scheduling", (False, True))
def test_single_prelude_reuses_failed_admission_recovery(make_v1, monkeypatch, async_scheduling):
    s = make_v1(async_scheduling=async_scheduling)
    s.add_request(request("prompt", prompt=list(range(9))))
    allocate = s.kv.allocate_slots
    attempts = []

    def only_one(req, count, *args, **kwargs):
        attempts.append(count)
        return allocate(req, count, *args, **kwargs) if count == 1 else None

    monkeypatch.setattr(s.kv, "allocate_slots", only_one)
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert plan.num_scheduled_tokens == {"prompt": 1}
    assert attempts == [9, 1]


def test_single_prelude_retains_prompt_extensions(make_v1):
    s = make_v1(tokens=16, slots=4, long_prefill_token_threshold=4)
    s.add_request(request("prompt", prompt=list(range(20))))
    plan = dispatch(s, Op.PRELUDE_SUBMIT)
    assert [(span.token_start, span.token_count) for span in plan.spans] == [(0, 4), (4, 4), (8, 4)]


@pytest.mark.parametrize(
    ("stage", "tokens", "slots", "op"),
    [
        (PRE, 4, 4, Op.PRELUDE_SUBMIT),
        (CORE, 2, 4, Op.SAME_DEPTH_CORE_FULL),
        (CORE, 4, 2, Op.SAME_DEPTH_CORE_FULL),
        (CORE, 4, 4, Op.CORE_BEST_EFFORT),
        (CODA, 4, 4, Op.CODA_SUBMIT),
    ],
)
def test_uniform_batch_bypasses_builder_in_request_order(
    make_v1, monkeypatch, stage, tokens, slots, op
):
    from vllm_rlt.core import scheduler as scheduler_module

    s = make_v1(tokens=tokens, slots=slots, policy="priority")
    for name, priority in (("last", 1), ("first", 0)):
        state = seed(s, name, CODA if stage is PRE else stage, decode=True, priority=priority)
        state.request.arrival_time = 0
    if stage is PRE:
        complete(s, dispatch(s, Op.CODA_SUBMIT))

    def unexpected_builder(*args):
        pytest.fail("eligible uniform work should bypass batch construction")

    monkeypatch.setattr(scheduler_module, "BatchBuilder", unexpected_builder)
    assert [span.request_id for span in dispatch(s, op).spans] == ["first", "last"]


def test_staggered_spec4_c16_verification_at_both_aging_thresholds(make_v1):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    def replay(policy, aging=None):
        options = {"rlt_scheduler_policy": policy, "rlt_speculative_tokens": 4}
        if aging is not None:
            options["rlt_v1_aging_steps"] = aging
        scheduler = make_v1(
            tokens=1024,
            speculate=True,
            async_scheduling=True,
            additional_config=options,
        )
        scheduler.max_model_len = 256
        scheduler.kv = KVCacheManager(
            replace(scheduler.kv.kv_cache_config, num_blocks=1024),
            scheduler.max_model_len,
            4,
            4,
            enable_caching=False,
            log_stats=False,
        )
        requests = [request(str(index), prompt=[1] * 128, max_tokens=64) for index in range(16)]
        for index, req in enumerate(requests):
            req.arrival_time = float(index)
        waves = (requests[:6], requests[6:11], requests[11:])
        pending = deque()
        forwards, verify_batches = 0, []
        for tick in range(2048):
            if tick < len(waves):
                for req in waves[tick]:
                    scheduler.add_request(req)
            if scheduler.has_requests():
                plan = scheduler.schedule()
                pending.append(plan)
                forwards += bool(plan.spans)
                if plan.op is CODA and plan.spans[0].verifies_block:
                    verify_batches.append(
                        (plan.spans[0].token_count, tuple(span.request_id for span in plan.spans))
                    )
            if pending and (len(pending) == 2 or not scheduler.has_requests()):
                complete(scheduler, pending.popleft())
            if not pending and not scheduler.has_requests():
                break
        assert not pending and not scheduler.has_requests()
        assert all(list(req.output_token_ids) == [42] * 64 for req in requests)
        return forwards, verify_batches

    legacy, _ = replay("legacy")
    # At four dispatches, the last arrivals age in time to join the first cohort.
    aging4, verified = replay("v1", 4)
    assert aging4 < legacy
    assert {(width, len(group)) for width, group in verified} == {
        (width, 16) for width in (5, 4, 3, 2)
    }

    default = replay("v1")
    assert default == replay("v1", 16)
    assert {(width, req_id) for width, group in default[1] for req_id in group} == {
        (width, str(index)) for width in (5, 4, 3, 2) for index in range(16)
    }


@pytest.mark.parametrize(
    "settings",
    [
        {"rlt_mixed_core": False},
        {"rlt_cross_depth_decode": False},
        {"rlt_v1_enable_cross_depth": False},
        {"rlt_v1_enable_full_core": False},
    ],
)
def test_c13_no_unsupported_or_disabled_cross_depth(make_v1, settings):
    s = make_v1(tokens=2, additional_config=settings)
    seed(s, "a", CORE, decode=True)
    seed(s, "b", CORE, depth=1, decode=True)
    step = dispatch(s, Op.CORE_BEST_EFFORT)
    assert len(step.spans) == 1


def test_c14_ouro_adaptive_receipt_controls_exit(make_v1):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = make_v1(ouro=True, async_scheduling=True)
    s.add_request(req := request("adaptive", threshold=0.5))
    for depth in range(s.layout.num_loops):
        plan = s.schedule()
        assert plan.op is CORE and plan.spans[0].depth == depth and not plan.spans[0].check_exit
        complete(s, plan)
    adaptive = s.schedule()
    assert adaptive.spans[0].check_exit
    assert not s.schedule().spans
    out = s.update_from_output(
        adaptive,
        LoopModelRunnerOutput(
            req_ids=["adaptive"],
            sampled_token_ids=[[43]],
            exit_depths=(0,),
        ),
    )
    assert out[0].outputs[0].new_token_ids == [43] and req.num_computed_tokens == 4
    state = s._states["adaptive"]
    work = s._reserve_span(state, 1, [])
    work.next_depth = work.depth_limit - 1
    assert view(s).core_stats.known_exit_slots == 0


def aborted():
    from vllm.v1.request import RequestStatus

    return RequestStatus.FINISHED_ABORTED


@pytest.mark.parametrize("spec_tokens", [1, 4])
def test_c15_draft_coda_saving_and_sampler_isolation(make_v1, spec_tokens):
    s = make_v1(speculate=True, additional_config={"rlt_speculative_tokens": spec_tokens})
    target = seed(s, "target", CODA, decode=True, depth=2, max_tokens=12)
    draft = seed(s, "draft", CODA, decode=True, max_tokens=12)
    source = seed(s, "proposal", CORE, decode=True, max_tokens=12)
    wd = next(iter(draft.spans.values()))
    wd.draft_coda = True
    wt = next(iter(target.spans.values()))
    if wt.block:
        wt.count = wt.block.width
    q = view(s)
    assert q.core[0].decode_stats.known_exit_slots == 1
    assert len(q.coda_by_key) == 2
    plan = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert plan.spans[0].propose_draft and plan.spans[0].request_id == source.request.request_id
    complete(s, plan)
    pair = dispatch(s, Op.CODA_SUBMIT)
    assert {i.request_id for i in pair.spans} == {"proposal", "draft"}
    assert all(i.draft_coda and not i.sample for i in pair.spans)
    step = dispatch(s, Op.CODA_SUBMIT)
    assert {i.request_id for i in step.spans} == {"target"}


@pytest.mark.parametrize("chunk", [2, 4], ids=["reuse-page", "grow-table"])
def test_c16_partial_refill_rollback_preserves_live_kv_and_falls_back(make_v1, monkeypatch, chunk):
    s = make_v1(tokens=16, long_prefill_token_threshold=chunk)
    # The second chunk cannot enter CORE[0] before the first chunk completes CORE[0].
    state = seed(s, "live", CORE, chunk, prompt=[1] * (2 * chunk))
    blocked = seed(s, "witness", PRE, chunk)
    original = next(iter(state.spans.values()))
    initial_blocks = s.kv.get_block_ids("live")
    initial_free = s.kv.block_pool.get_num_free_blocks()
    allocate = s.kv.allocate_slots
    attempts = []

    def fail_witness(req, *args, **kwargs):
        attempts.append(req.request_id)
        if req.request_id != "witness":
            return allocate(req, *args, **kwargs)
        return None

    monkeypatch.setattr(s.kv, "allocate_slots", fail_witness)
    plan = dispatch(s, Op.CORE_BEST_EFFORT)
    assert attempts == (["witness"] if chunk == 2 else ["live", "witness"])
    assert plan.num_scheduled_tokens == {"live": chunk}
    assert list(state.spans.values()) == [original] and state.next_chunk_id == 1
    assert s.kv.get_block_ids("live") == initial_blocks
    assert not blocked.spans and blocked.next_chunk_id == 0
    assert s.kv.block_pool.get_num_free_blocks() == initial_free


def test_c16_slot_full_loses_admission_then_falls_back_without_double_charge(make_v1, monkeypatch):
    s = make_v1(ouro=True, slots=2)
    for name in ("good", "blocked"):
        seed(s, name, PRE, 3)
    alloc = s.kv.allocate_slots
    calls = []

    def limit(req, *args, **kwargs):
        calls.append(req.request_id)
        return None if req.request_id == "blocked" else alloc(req, *args, **kwargs)

    monkeypatch.setattr(s.kv, "allocate_slots", limit)
    free = s.kv.block_pool.get_num_free_blocks()
    step = dispatch(s, Op.CORE_BEST_EFFORT)
    assert calls == ["good", "blocked", "good"]
    assert step.num_scheduled_tokens == {"good": 3} and step.spans[0].chunk_id == 0
    assert s.kv.block_pool.get_num_free_blocks() == free - 1
    s.finish_requests(None, aborted())
    complete(s, step)
    assert s.kv.block_pool.get_num_free_blocks() == free


def test_c16_all_kv_blocked_or_alternate_same_stage_entry(make_v1, monkeypatch):
    s = make_v1(tokens=8)
    s.max_num_active_seqs = 1
    seed(s, "large", PRE, 8)
    seed(s, "small", PRE, 3)
    alloc = s.kv.allocate_slots
    with monkeypatch.context() as patch:
        patch.setattr(s.kv, "allocate_slots", lambda *a, **kw: None)
        for _ in range(2):
            assert not dispatch(s, None).spans and s._dispatch_step == 0
    monkeypatch.setattr(
        s.kv,
        "allocate_slots",
        lambda req, *a, **kw: alloc(req, *a, **kw) if req.request_id == "small" else None,
    )
    assert dispatch(s, Op.PRELUDE_SUBMIT).num_scheduled_tokens == {"small": 3}
    assert s._states["large"].ready_dispatch == 0


def test_c17_async_submit_and_receipt_do_not_duplicate_work(make_v1):
    s = make_v1(async_scheduling=True)
    req = seed(s, "one", PRE, 3).request
    pre = s.schedule()
    assert view(s).core_stats == QueueStats(3, 1, 0, 0, 1)
    first = s.schedule()
    before = view(s).core[1].stats
    assert before == QueueStats(3, 1, 0, 0, 2)
    complete(s, pre)
    assert view(s).core[1].stats == before
    second, third = s.schedule(), s.schedule()
    assert view(s).coda.stats == QueueStats(3, 1, 0, 0, 4)
    coda = s.schedule()
    assert not s.schedule().spans
    for plan in (first, second, third, coda):
        complete(s, plan)
    assert list(req.output_token_ids) == [42] and not s._in_flight


def test_c18_async_cancellation_removes_ready_work_and_waits_to_free_kv(make_v1):
    s = make_v1(async_scheduling=True)
    seed(s, "cancel", PRE)
    free = s.kv.block_pool.get_num_free_blocks()
    pre, core = s.schedule(), s.schedule()
    s.finish_requests("cancel", aborted())
    assert view(s).stats == QueueStats() and not s.schedule().spans
    complete(s, pre)
    assert s.has_request("cancel") and s.kv.block_pool.get_num_free_blocks() < free
    complete(s, core)
    assert not s.has_request("cancel") and s.kv.block_pool.get_num_free_blocks() == free


@pytest.mark.parametrize("token", [42, 99], ids=["retain", "rollback"])
def test_c18_pipeline_only_packs_its_own_tentative_successor(make_v1, token):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = make_v1(async_scheduling=True, speculate=True, pipeline=True)
    s.add_request(request("a", max_tokens=5))
    for _ in range(7):
        complete(s, s.schedule())
    draft = s.schedule()
    assert draft.spans[0].draft_coda
    s.update_from_output(
        draft,
        LoopModelRunnerOutput(req_ids=["a"], sampled_token_ids=[[]], draft_tokens={"a": token}),
    )
    successor = dispatch(s, Op.PRELUDE_SUBMIT)
    assert successor.spans[0].input_token == token
    complete(s, successor)
    pair = dispatch(s, Op.CORE_BEST_EFFORT)
    assert [(i.token_start, i.depth) for i in pair.spans] == [(3, 1), (4, 0)]
    complete(s, pair)
    while (plan := s.schedule()).op is CORE:
        complete(s, plan)
    assert plan.op is CODA and len(plan.spans) == 1
    complete(s, plan)
    following = s.schedule()
    if token == 99:
        assert following.discarded_states == {"a": (4,)}
        assert following.op is PRE and following.spans[0].input_token is None
    else:
        assert not following.discarded_states and following.op in (CORE, CODA)


@pytest.mark.parametrize("order", POLICY_ORDERS)
def test_policy_same_depth_full_vs_exit_merge(make_v1, order):
    s = make_v1(tokens=8, additional_config={"rlt_v1_policy_order": order})
    seed(s, "full", CORE, 8)
    seed(s, "exit", CORE, 3, depth=2)
    seed(s, "coda", CODA, 5, depth=2)
    if order == "policy_c":
        assert dispatch(s, Op.CORE_FOR_CODA_MERGE).num_scheduled_tokens == {"exit": 3}
    else:
        assert dispatch(s, Op.SAME_DEPTH_CORE_FULL).num_scheduled_tokens == {"full": 8}


@pytest.mark.parametrize("order", POLICY_ORDERS)
def test_policy_cross_depth_full_vs_exit_merge(make_v1, order):
    s = make_v1(tokens=8, additional_config={"rlt_v1_policy_order": order})
    seed(s, "d0", CORE, 4)
    seed(s, "d1", CORE, 4, depth=1)
    seed(s, "exit", CORE, 3, depth=2)
    seed(s, "coda", CODA, 5, depth=2)
    if order == "policy_a":
        assert dispatch(s, Op.CROSS_DEPTH_CORE_FULL).num_scheduled_tokens == {"d0": 4, "d1": 4}
    else:
        step = dispatch(s, Op.CORE_FOR_CODA_MERGE)
        assert step.num_scheduled_tokens == {"exit": 3, "d0": 4}


@pytest.mark.parametrize("order", POLICY_ORDERS)
def test_policy_cross_depth_full_vs_coda_continuation(make_v1, order):
    s = make_v1(tokens=8, additional_config={"rlt_v1_policy_order": order})
    seed(s, "d0", CORE, 4)
    seed(s, "d1", CORE, 4, depth=1)
    seed(s, "coda", CODA, decode=True, depth=2, max_tokens=5)
    seed(s, "entry", PRE, 5)  # Fits the CODA continuation but cannot refill CORE[0].
    if order in ("policy_b", "policy_c"):
        assert dispatch(s, Op.CODA_FOR_PRELUDE_MERGE).op is CODA
    else:
        assert dispatch(s, Op.CROSS_DEPTH_CORE_FULL).total_num_scheduled_tokens == 8


@pytest.mark.parametrize("enabled", [True, False])
def test_op5_dispatch_then_actually_merge_successor_with_waiting_entry(make_v1, enabled):
    s = make_v1(tokens=8, additional_config={"rlt_v1_enable_coda_for_prelude_merge": enabled})
    seed(s, "entry", PRE, 7)
    seed(s, "emits", CODA, depth=2, decode=True, max_tokens=4)
    plan = dispatch(s, Op.CODA_FOR_PRELUDE_MERGE if enabled else Op.CODA_SUBMIT)
    complete(s, plan)
    assert dispatch(s, Op.PRELUDE_SUBMIT).num_scheduled_tokens == {"entry": 7, "emits": 1}


@pytest.mark.parametrize("stop", ["token-limit", "context-limit", "stop-id", "eos", "nonsampling"])
def test_op5_requires_known_continuation(make_v1, stop):
    s = make_v1()
    seed(s, "entry", PRE, 2)
    state = seed(
        s,
        "coda",
        CODA,
        depth=2,
        decode=stop != "nonsampling",
        prompt=[1] * (3 if stop == "nonsampling" else 1),
        max_tokens=2 if stop == "token-limit" else 4,
        stop_token_ids=[43] if stop == "stop-id" else None,
    )
    if stop == "context-limit":
        s.max_model_len = state.request.num_tokens + 1
    if stop == "eos":
        state.request.sampling_params.update_from_generation_config({}, eos_token_id=43)
    assert dispatch(s, Op.CODA_SUBMIT).op is CODA


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_pd_queues_stats_request_order_and_aging_are_independent(make_v1, policy):
    s = make_v1(policy=policy, additional_config={"rlt_v1_aging_steps": 8})
    a = seed(s, "older", CORE, 3, depth=2, priority=5)
    b = seed(s, "higher-priority", CORE, 2, depth=2, priority=1)
    c = seed(s, "decode", CORE, decode=True, depth=1, loops=2)
    seed(s, "prelude", PRE, 4)
    s._dispatch_step = 9
    next(iter(a.spans.values())).ready_dispatch = 3
    next(iter(b.spans.values())).ready_dispatch = 0
    next(iter(c.spans.values())).ready_dispatch = 2
    q = view(s)
    assert q.stats == QueueStats(10, 4, 6, 3, 0)
    assert q.core_stats == QueueStats(6, 3, 6, 3, 0)
    assert q.core[2].prefill_stats == QueueStats(5, 2, 5, 2, 0)
    assert q.core[1].decode_stats == QueueStats(1, 1, 1, 1, 2)
    assert q.prelude.stats == QueueStats(4, 1, 0, 0, 9)
    names = [i.request_id for i in q.core[2].prefill]
    assert names == (
        ["higher-priority", "older"] if policy == "priority" else ["older", "higher-priority"]
    )
    assert q.oldest_overdue_work().request_id == "higher-priority"


@pytest.mark.parametrize("unified", [True, False])
@pytest.mark.parametrize("loops", [2, 3])
def test_variable_depth_coda_merge_requires_matching_worker_class(make_v1, unified, loops):
    s = make_v1(additional_config={"rlt_unified_coda": unified})
    seed(s, "coda", CODA, decode=True, depth=0, loops=1)
    seed(s, "ending", CORE, decode=True, depth=1, loops=loops)
    if unified:
        plan = dispatch(s, Op.CORE_FOR_CODA_MERGE)
        assert [(span.request_id, span.depth) for span in plan.spans] == [("ending", 1)]
        assert plan.core_end_depth == (2 if loops == 3 else None)
        complete(s, plan)
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1, "ending": 1}
    else:
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1}


@pytest.mark.parametrize("loops", [2, 3])
@pytest.mark.parametrize("core_priority", [-1, 0])
def test_coda_merge_respects_request_priority(make_v1, loops, core_priority):
    s = make_v1(policy="priority")
    seed(s, "coda", CODA, decode=True, depth=0, loops=1, priority=-1)
    seed(s, "core", CORE, decode=True, depth=1, loops=loops, priority=core_priority)

    if core_priority == -1:
        assert dispatch(s, Op.CORE_FOR_CODA_MERGE).num_scheduled_tokens == {"core": 1}
    else:
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1}


@pytest.mark.parametrize("blocker", ["prelude", "aging"])
def test_coda_lookahead_yields_to_refill_or_aging(make_v1, blocker):
    s = make_v1(additional_config={"rlt_v1_aging_steps": 4})
    coda = seed(s, "coda", CODA, decode=True, depth=0, loops=1, max_tokens=2)
    seed(s, "core", CORE, decode=True, depth=1, loops=3)
    if blocker == "prelude":
        seed(s, "refill", PRE, decode=True)
    else:
        s._dispatch_step = 2
        next(iter(coda.spans.values())).ready_dispatch = 0

    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1}


def test_w6_c8_bimodal_dispatches_one_coda_per_token(make_v1):
    length = 128
    s = make_v1(
        tokens=8 * length,
        async_scheduling=True,
        max_model_len=2 * length,
        num_kv_blocks=1024,
    )
    requests = [
        request(str(i), loops=1 + 2 * (i % 2), prompt=[1] * length, max_tokens=length)
        for i in range(8)
    ]
    for req in requests:
        s.add_request(req)

    pending = deque()
    counts = Counter()
    for _ in range(6 * length + 8):
        if s.has_requests():
            plan = s.schedule()
            pending.append(plan)
            if plan.op is not None:
                counts[plan.op] += 1
        if pending and (len(pending) == 2 or not s.has_requests()):
            complete(s, pending.popleft())
        if not pending and not s.has_requests():
            break

    assert not pending and not s.has_requests()
    # Prefill has three CORE dispatches. Decode shares CORE[0] and chains CORE[1..2].
    assert counts == {PRE: length, CORE: 3 + 2 * (length - 1), CODA: length}
    assert all(req.num_output_tokens == length for req in requests)


@pytest.mark.parametrize("policy", ["legacy", "v1"])
def test_split_prefill_coda_respects_worker_depth(scheduler_factory, policy):
    s = scheduler_factory(
        policy="priority",
        max_num_batched_tokens=8,
        split_prefill_coda=True,
        additional_config={"rlt_scheduler_policy": policy, "rlt_unified_coda": False},
    )
    seed(s, "decode", CODA, decode=True, depth=0, loops=1, priority=-1)
    prompt = seed(s, "prompt", CODA, 8, depth=2)
    step = s.schedule()
    assert step.op is CODA and step.num_scheduled_tokens == {"decode": 1}
    assert prompt.spans[0].count == 8


@pytest.mark.parametrize("depth", [1, 2])
def test_prelude_does_not_refill_a_deeper_core_even_when_cross_depth_fits(make_v1, depth):
    s = make_v1(tokens=8)
    seed(s, "deep", CORE, depth=depth, decode=True)
    seed(s, "prefill", PRE, 6)
    seed(s, "decode", PRE, decode=True)
    step = dispatch(s, Op.CORE_BEST_EFFORT)
    assert step.num_scheduled_tokens == {"deep": 1}


def test_prelude_does_not_refill_a_full_core0_queue_of_indivisible_spans(make_v1):
    s = make_v1(tokens=8)
    seed(s, "first", CORE, 6)
    seed(s, "second", CORE, 6)
    seed(s, "entry", PRE, 2)
    assert dispatch(s, Op.CORE_BEST_EFFORT).num_scheduled_tokens == {"first": 6}


def test_refill_needs_room_in_core0_even_with_a_smaller_deeper_group(make_v1):
    s = make_v1(tokens=8, additional_config={"rlt_v1_policy_order": "policy_c"})
    seed(s, "core0", CORE, 7)
    seed(s, "deep", CORE, 1, depth=1)
    seed(s, "entry", PRE, 2)
    assert dispatch(s, Op.CROSS_DEPTH_CORE_FULL).num_scheduled_tokens == {"core0": 7, "deep": 1}


def test_same_owner_dependency_and_contiguous_preludes(make_v1):
    s = make_v1(tokens=12, slots=3, long_prefill_token_threshold=4)
    seed(s, "request", PRE, 12)
    pre = dispatch(s, Op.PRELUDE_SUBMIT)
    assert [(i.token_start, i.token_count) for i in pre.spans] == [(0, 4), (4, 4), (8, 4)]
    complete(s, pre)
    first = dispatch(s, Op.CORE_BEST_EFFORT)
    assert [(i.chunk_id, i.depth) for i in first.spans] == [(0, 0)]
    complete(s, first)
    pair = dispatch(s, Op.CORE_BEST_EFFORT)
    assert {(i.chunk_id, i.depth) for i in pair.spans} == {(0, 1), (1, 0)}
    complete(s, pair)
    triple = dispatch(s, Op.CROSS_DEPTH_CORE_FULL)
    assert {(i.chunk_id, i.depth) for i in triple.spans} == {(0, 2), (1, 1), (2, 0)}


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("verified", [[10], [10, 11, 12, 13, 14]])
def test_spec4_verdict_only_commits_verified_prefix(make_v1, async_scheduling, verified):
    from vllm_rlt.core.output import LoopModelRunnerOutput

    s = make_v1(
        async_scheduling=async_scheduling,
        speculate=True,
        additional_config={"rlt_speculative_tokens": 4},
    )
    s.add_request(req := request("block", loops=3, max_tokens=10))
    for _ in range(5):
        complete(s, s.schedule())
    start = req.num_computed_tokens
    pending = []
    for offset in range(5):
        ops = (PRE, CORE, CODA) if offset < 4 else (PRE, CORE)
        for op in ops:
            if op is CORE:
                assert view(s).core_stats.known_exit_slots == int(offset < 4)
            plan = s.schedule()
            assert plan.op is op
            (span,) = plan.spans
            assert (span.token_start, span.block_start) == (start + offset, start)
            assert span.propose_draft == (op is CORE and offset < 4)
            assert span.draft_coda == (op is CODA)
            if async_scheduling:
                pending.append(plan)
            else:
                complete(s, plan)
    for depth in (1, 2):
        plan = s.schedule()
        assert plan.op is CORE and plan.spans[0].depth == depth and plan.spans[0].token_count == 5
        if async_scheduling:
            pending.append(plan)
        else:
            complete(s, plan)
    verdict = s.schedule()
    assert verdict.op is CODA and verdict.spans[0].verifies_block
    assert not s.schedule().spans
    for plan in pending:
        complete(s, plan)
    result = s.update_from_output(
        verdict,
        LoopModelRunnerOutput(
            req_ids=["block"],
            sampled_token_ids=[verified],
        ),
    )
    assert result[0].outputs[0].new_token_ids == verified
    assert len(view(s).prelude.ordered) == 1 and not view(s).core_work
    assert s.schedule().spans[0].token_start == start + len(verified)


@pytest.mark.parametrize("op", [CORE, CODA])
def test_spec4_width_and_core_terminal_variant_isolation(make_v1, op):
    s = make_v1(slots=2, speculate=True, additional_config={"rlt_speculative_tokens": 4})
    s.max_num_active_seqs = 5
    for name, loops, max_tokens in [
        ("short", 3, 4),
        ("terminal", 2, 12),
        ("wide-a", 3, 12),
        ("wide-b", 3, 12),
    ]:
        depth = 1 if op is CORE else loops - 1
        state = seed(s, name, op, depth=depth, decode=True, loops=loops, max_tokens=max_tokens)
        w = next(iter(state.spans.values()))
        w.count = w.block.width
    if op is CORE:
        # A full class behind the head wins. Both width-five CORE rows continue.
        step = dispatch(s, Op.SAME_DEPTH_CORE_FULL)
        assert set(step.num_scheduled_tokens) == {"wide-a", "wide-b"}
        assert all(i.token_count == 5 and not i.last_core for i in step.spans)
    else:
        wide = dispatch(s, Op.CODA_SUBMIT)
        assert wide.num_scheduled_tokens == {"terminal": 5, "wide-a": 5}
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"wide-b": 5}
        assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"short": 3}


def test_compatible_exits_are_found_beyond_the_first_coda_class(make_v1):
    s = make_v1(additional_config={"rlt_unified_coda": False})
    seed(s, "unrelated", CODA, depth=0, decode=True, loops=1)
    seed(s, "target", CODA, depth=1, decode=True, loops=2)
    seed(s, "exit", CORE, depth=1, decode=True, loops=2)
    q = view(s)
    assert len(q.coda_by_key) == 2
    step = dispatch(s, Op.CORE_FOR_CODA_MERGE)
    assert step.num_scheduled_tokens == {"exit": 1}


@pytest.mark.parametrize("rows", [3, 4], ids=["reuse-page", "preempt-for-page"])
def test_c16_real_exhaustion_allows_running_decode_to_preempt(make_v1, rows):
    from vllm.v1.request import RequestStatus

    s = make_v1(tokens=8, slots=2)
    pool = s.kv.block_pool
    initial_free = pool.get_num_free_blocks()
    for name in ("a", "b"):
        seed(s, name, CODA, rows, depth=2, max_tokens=4)
    complete(s, dispatch(s, Op.CODA_SUBMIT))
    # With the rest of the real pool pinned, only a decode crossing the page
    # boundary needs a victim.
    held = pool.get_new_blocks(pool.get_num_free_blocks())
    try:
        step = dispatch(s, Op.PRELUDE_SUBMIT)
        victim = s._states["b"]
        if rows == 4:
            assert step.op is PRE and not step.fused_token
            assert step.num_scheduled_tokens == {"a": 1} and step.finished_req_ids == {"b"}
            assert victim.request.status == RequestStatus.PREEMPTED
            assert victim.request.num_preemptions == 1 and not victim.spans
            assert not any(s.kv.get_block_ids("b"))
        else:
            assert step.fused_token
            assert step.num_scheduled_tokens == {"a": 1, "b": 1} and not step.finished_req_ids
            assert victim.request.status == RequestStatus.RUNNING
            assert victim.request.num_preemptions == 0
        complete(s, step)
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == initial_free


def test_c16_prefix_hit_changes_full_batch_without_leaking_cache_refs(make_v1):
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash

    init_none_hash(sha256)
    hasher = get_request_block_hasher(4, sha256)
    s = make_v1(ouro=True, prefix=True, tokens=8)
    free = s.kv.block_pool.get_num_free_blocks()
    for name in ("warm", "repeat"):
        req = request(name, prompt=list(range(8)), max_tokens=1, block_hasher=hasher)
        s.add_request(req)
        for depth in range(4):
            step = dispatch(s, Op.SAME_DEPTH_CORE_FULL if name == "warm" else Op.CORE_BEST_EFFORT)
            (span,) = step.spans
            assert (span.token_start, span.token_count, span.depth, span.chunk_id) == (
                (0, 8, depth, 0) if name == "warm" else (4, 4, depth, 0)
            )
            complete(s, step)
        assert not s.has_request(name)
        assert s.kv.block_pool.get_num_free_blocks() == free


def test_c16_one_available_page_can_advance_a_larger_entry(make_v1):
    s = make_v1(tokens=8)
    seed(s, "prompt", PRE, 8)
    pool = s.kv.block_pool
    free = pool.get_num_free_blocks()
    held = pool.get_new_blocks(free - 1)
    try:
        plan = dispatch(s, Op.PRELUDE_SUBMIT)
        assert plan.num_scheduled_tokens == {"prompt": 1}
        complete(s, plan)
        s.finish_requests(None, aborted())
    finally:
        pool.free_blocks(held)
    assert pool.get_num_free_blocks() == free


def test_op5_checks_successor_reservation_as_well_as_raw_capacity(make_v1):
    s = make_v1(tokens=8)
    seed(s, "decode", CORE, decode=True)
    seed(s, "indivisible", CORE, 6)
    seed(s, "prompt", PRE, 7)
    seed(s, "coda", CODA, depth=2, decode=True, max_tokens=5)
    # The 7-token entry and next decode would fit in isolation. Keeping the
    # promised CORE[0] decode row forces a different chunk in the real PRELUDE.
    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"coda": 1}


@pytest.mark.parametrize(
    ("capacity", "expected"), [(8, Op.CODA_SUBMIT), (9, Op.CODA_FOR_PRELUDE_MERGE)]
)
def test_op5_counts_consecutive_prompt_chunks(make_v1, capacity, expected):
    s = make_v1(tokens=capacity, long_prefill_token_threshold=4)
    seed(s, "prompt", PRE, 8)
    seed(s, "coda", CODA, depth=2, decode=True, max_tokens=5)
    complete(s, dispatch(s, expected))
    pre = dispatch(s, Op.PRELUDE_SUBMIT)
    assert pre.num_scheduled_tokens == {"prompt": capacity - 1, "coda": 1}
    chunks = [i for i in pre.spans if i.prefill]
    assert [i.token_start for i in chunks] == [0, 4]


def test_throttled_waiter_does_not_age_while_other_dispatches_run(make_v1):
    s = make_v1(tokens=4, additional_config={"rlt_v1_aging_steps": 2})
    waiting = seed(s, "waiting", PRE)
    seed(s, "busy", CORE, 4, max_tokens=1)
    complete(s, dispatch(s, Op.SAME_DEPTH_CORE_FULL))
    assert waiting.ready_dispatch == 0
    for _ in range(2):
        plan = s.schedule(throttle_prefills=True)
        assert s.last_selected_op is Op.SAME_DEPTH_CORE_FULL
        complete(s, plan)
    assert dispatch(s, Op.CODA_SUBMIT).op is CODA
    assert waiting.ready_dispatch == 3


def test_coda_saving_uses_future_fcfs_order_for_indivisible_chunks(make_v1):
    s = make_v1(tokens=10)
    # 6+4 would fit twice, but FCFS puts both 4-row producers first.
    # The real CODA batches would be [4,4], [6], [6].
    for name in ("first", "second"):
        seed(s, name, CORE, 4, depth=2)
    for name in ("waiting", "also-waiting"):
        seed(s, name, CODA, 6, depth=2)
    assert dispatch(s, Op.CODA_SUBMIT).num_scheduled_tokens == {"waiting": 6}


def test_aging_coda_shares_spare_slots_without_splitting_a_reserved_prompt(make_v1):
    s = make_v1(tokens=8, additional_config={"rlt_v1_aging_steps": 8})
    aged = seed(s, "aged", CODA, 2, depth=2)
    other = seed(s, "prefill", CODA, 6, depth=2)
    seed(s, "decode", CODA, depth=0, decode=True, loops=1)
    s._dispatch_step = 8
    next(iter(aged.spans.values())).ready_dispatch = 0
    step = dispatch(s, Op.AGING_SUBMIT)
    assert step.num_scheduled_tokens == {"aged": 2, "decode": 1}
    assert next(iter(other.spans.values())).count == 6
