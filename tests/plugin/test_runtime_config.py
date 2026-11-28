from types import SimpleNamespace

import pytest

from vllm_rlt.config import BOUNDARY_POLICIES, LoopRuntimeConfig, effective_compact_mixed_core


def test_runtime_options_share_vllm_config_without_consuming_other_keys():
    options = LoopRuntimeConfig.from_additional_config(
        {"rlt_wavefront_prefill": True, "rlt_prefill_chunk_size": 16, "other_setting": "enabled"}
    )
    assert options == LoopRuntimeConfig(wavefront_prefill=True, prefill_chunk_size=16)


@pytest.mark.parametrize(
    "key,value",
    [
        ("rlt_silu_and_mul", "false"),
        ("rlt_wavefront_prefill", 1),
        ("rlt_prefill_chunk_size", 0),
        ("rlt_prefill_chunk_size", True),
        ("rlt_wavefront_prefil", True),
        ("rlt_boundary_policy", "invalid"),
        ("rlt_boundary_policy", None),
        ("rlt_coalesce_boundaries", 1),
    ],
)
def test_runtime_config_rejects_invalid_values_and_unknown_flags(key, value):
    with pytest.raises(ValueError, match=key):
        LoopRuntimeConfig.from_additional_config({key: value})


@pytest.mark.parametrize("policy", BOUNDARY_POLICIES)
@pytest.mark.parametrize("finish", [None, False, True])
@pytest.mark.parametrize("coalesce", [None, False, True])
def test_boundary_policy_legacy_contract(policy, finish, coalesce):
    config = {"rlt_boundary_policy": policy}
    if finish is not None:
        config["rlt_finish_decode_token"] = finish
    if coalesce is not None:
        config["rlt_coalesce_boundaries"] = coalesce
    allowed = [
        name
        for name, f, c in (
            ("free", False, False),
            ("lockstep", True, False),
            ("coalesced", False, True),
        )
        if policy in ("auto", name) and finish in (None, f) and coalesce in (None, c)
    ]
    if not allowed:
        with pytest.raises(ValueError, match="conflicts"):
            LoopRuntimeConfig.from_additional_config(config)
        return
    actual = LoopRuntimeConfig.from_additional_config(config)
    assert actual.boundary_policy == allowed[0]
    assert actual.finish_decode_token is (actual.boundary_policy == "lockstep")
    assert actual.coalesce_boundaries is (actual.boundary_policy == "coalesced")


@pytest.fixture
def compact_engine():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="inkling2_model", num_loop_passes=3, loop_config={"is_varloop": True}
            )
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            use_ubatching=False,
            dbo_schedule="all-reduce-overlap",
        ),
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_compact_requires_both_requested_flags(compact_engine, mixed, compact):
    options = LoopRuntimeConfig(mixed_core=mixed, compact_mixed_core=compact)
    assert effective_compact_mixed_core(compact_engine, options) is (mixed and compact)


@pytest.mark.parametrize(
    "field,value",
    [
        ("parallel_config.tensor_parallel_size", 2),
        ("parallel_config.pipeline_parallel_size", 2),
        ("parallel_config.data_parallel_size", 2),
        ("parallel_config.prefill_context_parallel_size", 2),
        ("parallel_config.decode_context_parallel_size", 2),
        ("parallel_config.use_ubatching", True),
        ("cache_config.kv_sharing_fast_prefill", True),
        ("model_config.enable_return_routed_experts", True),
        ("model_config.hf_text_config.loop_config", {"is_varloop": False}),
        ("lora_config", object()),
        ("kv_transfer_config", object()),
        ("speculative_config", object()),
    ],
)
def test_static_worker_exclusions_disable_compact(compact_engine, field, value):
    owner = compact_engine
    *components, key = field.split(".")
    for component in components:
        owner = getattr(owner, component)
    setattr(owner, key, value)
    options = LoopRuntimeConfig(mixed_core=True, compact_mixed_core=True)
    assert not effective_compact_mixed_core(compact_engine, options)


def test_dp1_dispatch_combine_overlap_has_no_microbatch_runner(compact_engine):
    compact_engine.parallel_config.use_ubatching = True
    compact_engine.parallel_config.dbo_schedule = "dispatch-combine-overlap"
    options = LoopRuntimeConfig(mixed_core=True, compact_mixed_core=True)
    assert effective_compact_mixed_core(compact_engine, options)


@pytest.mark.parametrize(
    "flag", ["decode_state_slots", "self_speculation", "wavefront_prefill", "decode_pipeline"]
)
def test_nonordinary_options_disable_compact(compact_engine, flag):
    options = LoopRuntimeConfig(mixed_core=True, compact_mixed_core=True, **{flag: True})
    assert not effective_compact_mixed_core(compact_engine, options)


@pytest.mark.parametrize(
    "options,enabled",
    [
        ({"rlt_compact_mixed_core": True}, False),
        ({"rlt_compact_mixed_core": True, "rlt_mixed_core": True}, True),
        (
            {
                "rlt_compact_mixed_core": True,
                "rlt_mixed_core": True,
                "rlt_decode_state_slots": True,
            },
            False,
        ),
    ],
)
def test_runner_publishes_effective_compact_to_graph_warmup(
    compact_engine, monkeypatch, options, enabled
):
    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_rlt.worker.loop_model_runner import LoopModelRunner

    def init(runner, config, device):
        runner.parallel_config = config.parallel_config
        runner.model_config = config.model_config

    monkeypatch.setattr(GPUModelRunner, "__init__", init)
    compact_engine.parallel_config.world_size = 1
    compact_engine.cache_config.enable_prefix_caching = False
    compact_engine.max_concurrent_batches = 2
    compact_engine.additional_config = options
    runner = LoopModelRunner(compact_engine, None, None)
    assert runner._compact_mixed_core is enabled
