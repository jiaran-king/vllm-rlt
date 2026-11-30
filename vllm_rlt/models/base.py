"""Structural interfaces between a recurrent model and the loop runner."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from vllm_rlt.core.loop import LoopSpan

if TYPE_CHECKING:
    from vllm_rlt.core.output import LoopSchedulerOutput
    from vllm_rlt.worker.loop_graph import LoopCudaGraphs
    from vllm_rlt.worker.loop_model_runner import LoopModelRunner
    from vllm_rlt.worker.loop_state import LoopExecution


class PackedLoopState(Protocol):
    def unpack(self) -> None: ...


@dataclass(slots=True)
class ExecutionGroup:
    spans: tuple[LoopSpan, ...]
    merged: bool = False
    compact: bool = False
    payload: object | None = None


class LoopModelAdapter(Protocol):
    """Ordinary sampling CODA must fit in one group for MRv2's final sampler callback."""

    def execution_groups(
        self, runner: LoopModelRunner, plan: LoopSchedulerOutput
    ) -> list[ExecutionGroup]: ...


class LoopModelState(Protocol):
    """Optional hooks include prepare_capture(runner, graphs),
    capture_optional_graphs(runner, graphs, depth) after required capture,
    release_profile_capture(), invalidate_input_storage(graphs) and on_kv_committed(num_blocks).
    """

    def capture_recipes(
        self,
        runner: LoopModelRunner,
        graphs: LoopCudaGraphs,
        rows: tuple[LoopSpan, ...],
        depth: int,
        metadata: object,
    ) -> Iterable[LoopExecution]: ...
