"""Validate RLT settings carried in vLLM's additional_config."""

from collections.abc import Mapping
from dataclasses import dataclass, fields

from vllm_rlt.core.loop import LoopLayout

BOUNDARY_POLICIES = ("auto", "lockstep", "free", "coalesced")


@dataclass(frozen=True, slots=True)
class LoopRuntimeConfig:
    trace_steps: bool = False
    wavefront_prefill: bool = False
    prefill_chunk_size: int | None = None
    self_speculation: bool = False
    mixed_core: bool = False
    compact_mixed_core: bool = False
    packed_prefill: bool = False
    decode_pipeline: bool = False
    async_prefill_lookahead: bool = False
    merge_decode_core: bool = False
    merge_prefill_core: bool = False
    decode_state_slots: bool = False
    batch_decode_coda: bool = False
    finish_decode_token: bool | None = None
    silu_and_mul: bool = False
    coalesce_boundaries: bool | None = None
    boundary_policy: str = "auto"

    def __post_init__(self):
        policy = self.boundary_policy
        if policy not in BOUNDARY_POLICIES:
            raise ValueError(f"rlt_boundary_policy must be one of {BOUNDARY_POLICIES}")
        if policy == "auto":
            if self.finish_decode_token and self.coalesce_boundaries:
                raise ValueError("rlt_finish_decode_token conflicts with rlt_coalesce_boundaries")
            if self.coalesce_boundaries:
                policy = "coalesced"
            elif self.finish_decode_token:
                policy = "lockstep"
            else:
                policy = "free"
        # Preserve legacy attributes, including explicit negative flags.
        for name, enabled in (
            ("coalesce_boundaries", policy == "coalesced"),
            ("finish_decode_token", policy == "lockstep"),
        ):
            value = getattr(self, name)
            if value is not None and value != enabled:
                raise ValueError(
                    f"rlt_{name}={value} conflicts with rlt_boundary_policy={policy!r}"
                )
            object.__setattr__(self, name, enabled)
        object.__setattr__(self, "boundary_policy", policy)

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "LoopRuntimeConfig":
        values = {}
        names = {f"rlt_{field.name}": field.name for field in fields(cls)}
        for key, value in (config or {}).items():
            if not key.startswith("rlt_"):
                continue
            name = names.get(key)
            if name is None:
                raise ValueError(f"Unknown RLT runtime option {key!r}")
            if name == "prefill_chunk_size":
                if type(value) is not int or value < 1:
                    raise ValueError(f"{key} must be a positive integer")
            elif name != "boundary_policy" and type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
            values[name] = value
        return cls(**values)


def effective_compact_mixed_core(vllm_config, options: LoopRuntimeConfig) -> bool:
    """Static capability shared by boundary pricing, capture and worker dispatch."""
    if not (options.mixed_core and options.compact_mixed_core):
        return False
    layout = LoopLayout.from_model_config(vllm_config.model_config)
    parallel = vllm_config.parallel_config
    return (
        layout.has_coda
        and layout.variable_depth
        and layout.num_loops > 1
        and parallel.tensor_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.data_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and not (parallel.use_ubatching and parallel.dbo_schedule != "dispatch-combine-overlap")
        and not getattr(vllm_config.model_config, "enable_return_routed_experts", False)
        and vllm_config.lora_config is None
        and vllm_config.kv_transfer_config is None
        and vllm_config.speculative_config is None
        and not vllm_config.cache_config.kv_sharing_fast_prefill
        and not options.decode_state_slots
        and not options.wavefront_prefill
        and not options.decode_pipeline
        and not options.self_speculation
    )


def loop_graph_mode(compilation):
    """The per-op mode survives disabling MRv2's whole-model capture in UniProc."""
    return getattr(compilation, "_rlt_op_graph_mode", compilation.cudagraph_mode)


def loop_capture_sizes(config, mode):
    """Static prompt and decode widths shared by admission and graph capture."""
    from vllm.config.compilation import (
        CUDAGraphMode,
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    if mode is None or mode is CUDAGraphMode.NONE:
        return (), ()
    compilation = config.compilation_config
    scheduler = config.scheduler_config
    prefill_limit = min(
        scheduler.max_num_batched_tokens,
        scheduler.max_num_seqs * config.model_config.max_model_len,
    )
    prefill_sizes = sorted(set(compilation.prefill_cudagraph_capture_token_sizes or ()))
    prefill = tuple(
        size
        for size in prefill_sizes
        if mode.mixed_mode() is CUDAGraphMode.PIECEWISE and 0 < size <= prefill_limit
    )
    decode_limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
    if mode.decode_mode() is CUDAGraphMode.FULL:
        decode = tuple(
            requests
            for requests, _ in decode_cudagraph_capture_shapes(
                compilation.decode_cudagraph_capture_request_sizes or (),
                {1: decode_limit},
                decode_cudagraph_capture_max_tokens(compilation),
            )
        )
    elif mode.decode_mode() is CUDAGraphMode.PIECEWISE:
        decode = tuple(size for size in prefill_sizes if 0 < size <= decode_limit)
    else:
        decode = ()
    return prefill, decode
