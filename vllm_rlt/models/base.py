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
    def execution_groups(
        self, runner: LoopModelRunner, plan: LoopSchedulerOutput
    ) -> list[ExecutionGroup]: ...


class LoopModelState(Protocol):
    def capture_recipes(
        self,
        runner: LoopModelRunner,
        graphs: LoopCudaGraphs,
        rows: tuple[LoopSpan, ...],
        depth: int,
        metadata: object,
    ) -> Iterable[LoopExecution]: ...
