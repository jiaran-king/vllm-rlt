"""Device state kept by the loop runner between operation boundaries."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_rlt.models.base import PackedLoopState
    from vllm_rlt.worker.loop_graph import LoopCudaGraphs

from vllm_rlt.core.loop import LoopOp, LoopSpan


@dataclass(slots=True)
class PreparedBatch:
    # All views borrow MRv2's most recently prepared input and backend buffers.
    rows: tuple[tuple[str, int, int, int, bool], ...]
    descriptor: BatchExecutionDescriptor
    inputs: InputBatch
    attention: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None = None
    metadata: dict[str, object] | None = None
    metadata_layout: tuple | None = None
    packed_state: PackedLoopState | None = None
    decode_slots_prepared: bool = False

    def unpack_state(self) -> None:
        if self.packed_state is not None:
            self.packed_state.unpack()
            self.packed_state = None


@dataclass(slots=True)
class LoopExecution:
    op: LoopOp
    spans: tuple[LoopSpan, ...]
    state: dict[str, dict[int, object]]
    draft_state: dict[str, dict[int, object]]
    graphs: LoopCudaGraphs | None = None
    prepared_batch: PreparedBatch | None = field(init=False, default=None)
    release_uva_inputs: Callable[[], None] | None = field(init=False, default=None)
    padded_tokens: int | None = field(init=False, default=None)
    uniform_decode: bool | None = field(init=False, default=None)
    graph_stack: torch.Tensor | None = field(init=False, default=None)
    context_limit: int | None = field(init=False, default=None)
    merged_core: bool = field(init=False, default=False)
    model_payload: object | None = field(init=False, default=None)
    compact_full: bool = field(init=False, default=False)
    compact_core: bool = field(init=False, default=False)
    ordered: tuple[LoopSpan, ...] = field(init=False, default=())
    exit_depths: dict[str, int] = field(init=False, default_factory=dict)
    draft_tokens: dict[str, int] = field(init=False, default_factory=dict)
    uncommitted_row_ids: torch.Tensor | None = field(init=False, default=None)


loop_execution: ContextVar[LoopExecution | None] = ContextVar("loop_execution", default=None)


def ordinary_capture_steps(rows, num_loops, graphs, *, boundaries):
    states = {}
    plan = [(LoopOp.CORE, depth) for depth in range(num_loops)]
    if boundaries:
        plan = [(LoopOp.PRELUDE, 0), *plan, (LoopOp.CODA, 0)]
    for op, depth in plan:
        spans = tuple(
            replace(row, depth=depth, last_core=op is LoopOp.CORE and depth == num_loops - 1)
            for row in rows
        )
        step = LoopExecution(op, spans, states, {}, graphs)
        step.context_limit = graphs.config.model_config.max_model_len
        step.ordered = spans
        yield step
