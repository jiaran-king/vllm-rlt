from argparse import ArgumentParser

import pytest

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.entrypoints.runtime_args import add_runtime_args, apply_runtime_args


def test_cli_explicit_flags_overlay_additional_config():
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={"rlt_self_speculation": True, "rlt_trace_steps": True},
        async_scheduling=False,
        scheduler_cls=None,
        worker_cls="auto",
    )
    add_runtime_args(parser)
    args = parser.parse_args(
        [
            "--no-rlt-self-speculation",
            "--rlt-wavefront-prefill",
            "--rlt-prefill-chunk-size",
            "16",
            "--rlt-merge-decode-core",
            "--rlt-decode-state-slots",
            "--rlt-batch-decode-coda",
        ]
    )
    apply_runtime_args(args)

    assert args.additional_config == {
        "rlt_self_speculation": False,
        "rlt_trace_steps": True,
        "rlt_wavefront_prefill": True,
        "rlt_prefill_chunk_size": 16,
        "rlt_merge_decode_core": True,
        "rlt_decode_state_slots": True,
        "rlt_batch_decode_coda": True,
    }
    assert args.scheduler_cls == "vllm_rlt.core.loop_scheduler.LoopScheduler"
    assert args.worker_cls == "vllm_rlt.worker.loop_worker.LoopWorker"


def test_cli_leaves_explicit_upstream_classes_and_config():
    parser = ArgumentParser()
    parser.set_defaults(
        additional_config={"rlt_silu_and_mul": False},
        async_scheduling=True,
        scheduler_cls="custom.Scheduler",
        worker_cls="custom.Worker",
    )
    add_runtime_args(parser)
    args = parser.parse_args(["--rlt-silu-and-mul"])
    apply_runtime_args(args)

    assert args.additional_config == {"rlt_silu_and_mul": True}
    assert args.scheduler_cls == "custom.Scheduler"
    assert args.worker_cls == "custom.Worker"


@pytest.mark.parametrize(
    "flags,config,expected",
    [
        ([], {}, "free"),
        (["--rlt-finish-decode-token"], {}, "lockstep"),
        (["--no-rlt-finish-decode-token"], {"rlt_finish_decode_token": True}, "free"),
        (["--rlt-boundary-policy", "auto"], {"rlt_coalesce_boundaries": True}, "coalesced"),
        (["--rlt-boundary-policy", "free", "--no-rlt-coalesce-boundaries"], {}, "free"),
        (["--rlt-coalesce-boundaries", "--no-rlt-finish-decode-token"], {}, "coalesced"),
        (["--rlt-boundary-policy", "coalesced"], {"rlt_finish_decode_token": False}, "coalesced"),
        (["--rlt-boundary-policy", "lockstep"], {"rlt_finish_decode_token": True}, "lockstep"),
        (["--rlt-boundary-policy", "free"], {"rlt_finish_decode_token": True}, None),
        (["--no-rlt-coalesce-boundaries"], {"rlt_boundary_policy": "coalesced"}, None),
        (["--rlt-coalesce-boundaries", "--rlt-finish-decode-token"], {}, None),
    ],
)
def test_cli_resolves_boundary_flags_with_json(flags, config, expected):
    parser = ArgumentParser()
    add_runtime_args(parser)
    parser.set_defaults(
        additional_config=config, async_scheduling=True, scheduler_cls=None, worker_cls="auto"
    )
    args = parser.parse_args(flags)
    if expected is None:
        with pytest.raises(ValueError, match="conflicts"):
            apply_runtime_args(args)
    else:
        apply_runtime_args(args)
        assert (
            LoopRuntimeConfig.from_additional_config(args.additional_config).boundary_policy
            == expected
        )


@pytest.mark.parametrize(
    "flags",
    [
        ["--rlt-boundary-policy", "invalid"],
        ["--rlt-boundary-policy", "free", "--rlt-boundary-policy", "lockstep"],
        ["--rlt-finish-decode-token", "--no-rlt-finish-decode-token"],
        ["--no-rlt-coalesce-boundaries", "--rlt-coalesce-boundaries"],
    ],
)
def test_cli_rejects_invalid_or_opposite_boundary_flags(flags):
    parser = ArgumentParser()
    add_runtime_args(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(flags)
