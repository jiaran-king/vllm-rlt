"""Per-request loop options, carried by the upstream request lifecycle."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from vllm.exceptions import VLLMValidationError
from vllm.v1.request import Request

from vllm_rlt.core.loop import LoopLayout, LoopOp, LoopSpan


@dataclass(frozen=True, slots=True)
class LoopRequestParams:
    target_loops: int | None = None
    exit_threshold: float | None = None
    min_loops: int | None = None
    max_loops: int | None = None

    @classmethod
    def from_extra_args(cls, extra_args: Mapping[str, object] | None) -> "LoopRequestParams":
        if not extra_args:
            return cls()

        target = _read_loop_count(extra_args, "rlt_target_loops")
        minimum = _read_loop_count(extra_args, "rlt_min_loops")
        maximum = _read_loop_count(extra_args, "rlt_max_loops")
        threshold = extra_args.get("rlt_exit_threshold")
        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not 0 <= threshold <= 1
            ):
                raise VLLMValidationError(
                    "rlt_exit_threshold must be a number in [0, 1]",
                    parameter="rlt_exit_threshold",
                    value=threshold,
                )

        if minimum is not None and maximum is not None and minimum > maximum:
            raise VLLMValidationError(
                "rlt_min_loops must be at most rlt_max_loops",
                parameter="rlt_min_loops",
                value=minimum,
            )
        if target is not None and any(value is not None for value in (minimum, maximum, threshold)):
            raise VLLMValidationError(
                "rlt_target_loops cannot be combined with adaptive exit options",
                parameter="rlt_target_loops",
                value=target,
            )

        return cls(target, float(threshold) if threshold is not None else None, minimum, maximum)


def _read_loop_count(extra_args: Mapping[str, object], key: str) -> int | None:
    value = extra_args.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise VLLMValidationError(f"{key} must be a positive integer", parameter=key, value=value)
    return value


class LoopRequest(Request):
    """An upstream request with standalone, validated loop options."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        sampling = self.sampling_params
        self.loop_params = LoopRequestParams.from_extra_args(
            sampling.extra_args if sampling is not None else None
        )


@dataclass(slots=True)
class SpanProgress:
    start: int
    count: int
    depth_limit: int
    prefill: bool
    produces_token: bool
    adaptive: bool
    next_op: LoopOp | None
    next_depth: int = 0
    completed_depth: int = -1
    draft_coda: bool = False
    draft_token: int | None = None
    input_token: int | None = None
    tentative: bool = False
    awaiting_coda_at: int | None = None
    budget_skipped_at: int | None = None
    coda_waited: bool = False
    coda_deferrals: int = 0
    first_span: LoopSpan | None = None


@dataclass(slots=True)
class RequestState:
    request: LoopRequest
    spans: dict[int, SpanProgress] = field(default_factory=dict)
    known_to_worker: bool = False
    in_flight: int = 0
    allocated_until: int = 0
    reclaim_at: int = 0
    newly_allocated: tuple[list[int], ...] | None = None


def validate_request(request: LoopRequest, layout: LoopLayout, self_speculation: bool) -> None:
    if request.sampling_params is None or request.mm_features or request.prompt_embeds is not None:
        raise VLLMValidationError("rlt accepts text generation requests with prompt token IDs")
    if request.num_tokens < 1:
        raise VLLMValidationError("rlt requires a nonempty prompt")
    sampling = request.sampling_params
    if sampling.prompt_logprobs is not None or sampling.prompt_logprob_token_ids is not None:
        raise VLLMValidationError("prompt logprobs are not supported by the rlt scheduler")
    params = request.loop_params
    limits = (params.target_loops, params.min_loops, params.max_loops)
    if any(limit is not None and limit > layout.num_loops for limit in limits):
        raise VLLMValidationError(f"loop limits must be at most {layout.num_loops}")
    if params.target_loops not in (None, layout.num_loops) and not layout.variable_depth:
        raise VLLMValidationError("the checkpoint requires its configured fixed loop depth")
    if not layout.early_exit and any(
        value is not None for value in (params.exit_threshold, params.min_loops, params.max_loops)
    ):
        raise VLLMValidationError("the checkpoint has no adaptive exit gate")
    if request.use_structured_output:
        raise VLLMValidationError("structured output is not yet supported by the rlt scheduler")
    if self_speculation and request.sampling_params.temperature != 0:
        raise VLLMValidationError("rlt one-token self-speculation currently requires greedy")
