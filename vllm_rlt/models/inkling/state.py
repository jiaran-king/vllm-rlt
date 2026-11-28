"""Own recurrent frames, route live rows and detach borrowed graph state."""

from dataclasses import dataclass

import torch
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.core.loop import LoopSpan
from vllm_rlt.models.inkling.core_routes import route_live_rows


@dataclass(slots=True)
class _InklingState:
    stack: torch.Tensor
    prelude: torch.Tensor
    inputs: torch.Tensor
    bank: torch.Tensor | None
    prelude_blocks: int
    num_blocks: int
    uses_graph_stack: bool = False
    frame: "_InklingState | None" = None
    frame_start: int = 0
    live_tokens: int | None = None

    def pad_rows(self, count):
        if count == 0:
            return
        self.stack = torch.nn.functional.pad(self.stack, (0, 0, 0, count))
        self.prelude = torch.nn.functional.pad(self.prelude, (0, 0, 0, count))
        self.inputs = torch.nn.functional.pad(self.inputs, (0, 0, 0, count))
        if self.bank is not None:
            self.bank = torch.nn.functional.pad(self.bank, (0, 0, 0, count))

    def rows(self, start, end, *, copy=True):
        stack = self.stack[:, start:end]
        prelude = self.prelude[start:end]
        inputs = self.inputs[:, start:end]
        bank = None if self.bank is None else self.bank[:, start:end]
        if copy:
            stack, prelude, inputs = stack.clone(), prelude.clone(), inputs.clone()
            bank = None if bank is None else bank.clone()
        return _InklingState(
            stack,
            prelude,
            inputs,
            bank,
            self.prelude_blocks,
            self.num_blocks,
        )

    def store_rows(self, spans, store, *, copy=True, keep_frame=False):
        start = 0
        for span in spans:
            end = start + span.token_count
            row = self.rows(start, end, copy=copy)
            if keep_frame:
                row.frame = self
                row.frame_start = start
            store.setdefault(span.request_id, {})[span.token_start] = row
            start = end
        if keep_frame:
            self.live_tokens = start

    def select_rows(self, indices):
        return _InklingState(
            self.stack.index_select(1, indices),
            self.prelude.index_select(0, indices),
            self.inputs.index_select(1, indices),
            None if self.bank is None else self.bank.index_select(1, indices),
            self.prelude_blocks,
            self.num_blocks,
        )

    @classmethod
    def concatenate(cls, states, padded_tokens=None, zero_storage=None):
        first = states[0]
        actual = sum(state.stack.shape[1] for state in states)
        tokens = actual if padded_tokens is None else padded_tokens
        padding = tokens - actual
        if len(states) == 1 and padding == 0:
            first.stack = first.stack.contiguous()
            first.inputs = first.inputs.contiguous()
            if first.bank is not None:
                first.bank = first.bank.contiguous()
            return first

        def join(tensors, dim, out=None):
            if padding:
                prototype = tensors[0]
                shape = list(prototype.shape)
                shape[dim] = padding
                size = prototype.numel() // prototype.shape[dim] * padding
                zeros = zero_storage.get(prototype.dtype)
                if zeros is None or zeros.numel() < size:
                    capacity = 1 << (size - 1).bit_length()
                    zeros = zero_storage[prototype.dtype] = prototype.new_zeros(capacity)
                tensors.append(zeros[:size].view(shape))
            return torch.cat(tensors, dim=dim, out=out)

        # The graph expects room for later blocks. Only the blocks produced by
        # the previous operation will be read by the next one.
        stack = first.stack.new_empty((first.stack.shape[0], tokens, first.stack.shape[2]))
        live = first.num_blocks + 1
        join([state.stack[:live] for state in states], 1, out=stack[:live])
        return cls(
            stack,
            join([state.prelude for state in states], 0),
            join([state.inputs for state in states], 1),
            None if first.bank is None else join([state.bank for state in states], 1),
            first.prelude_blocks,
            first.num_blocks,
        )


@dataclass(slots=True)
class _InklingStateSlot:
    state: _InklingState
    index: int


class _InklingDecodeStatePool:
    """Own decode rows at MRv2 request slots for each intermediate state layout."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.layouts = {}

    def store(self, source, spans, store, slots, indices):
        layout = (
            source.prelude_blocks,
            source.num_blocks,
            source.inputs.shape[0],
            source.inputs.dtype,
            None if source.bank is None else (source.bank.shape[0], source.bank.dtype),
        )
        entry = self.layouts.get(layout)
        if entry is None:
            target = _InklingState(
                source.stack.new_empty(
                    (source.stack.shape[0], self.capacity, source.stack.shape[2])
                ),
                source.prelude.new_empty((self.capacity, source.prelude.shape[1])),
                source.inputs.new_empty(
                    (source.inputs.shape[0], self.capacity, source.inputs.shape[2])
                ),
                None
                if source.bank is None
                else source.bank.new_empty(
                    (source.bank.shape[0], self.capacity, source.bank.shape[2])
                ),
                source.prelude_blocks,
                source.num_blocks,
            )
            entry = target, {}
            self.layouts[layout] = entry
        target, owners = entry
        for span, slot in zip(spans, slots, strict=True):
            key = (span.request_id, span.token_start)
            old = owners.get(slot)
            if old is not None and old != key:
                positions = store.get(old[0], {})
                existing = positions.get(old[1])
                if isinstance(existing, _InklingStateSlot) and existing.state is target:
                    # An older position can still be live with an async lookahead.
                    positions[old[1]] = target.rows(slot, slot + 1)
            owners[slot] = key
            store.setdefault(span.request_id, {})[span.token_start] = _InklingStateSlot(
                target, slot
            )
        count = len(spans)
        live = source.num_blocks + 1
        target.stack[:live].index_copy_(1, indices, source.stack[:live, :count])
        target.prelude.index_copy_(0, indices, source.prelude[:count])
        target.inputs.index_copy_(1, indices, source.inputs[:, :count])
        if target.bank is not None:
            target.bank.index_copy_(1, indices, source.bank[:, :count])


@dataclass(slots=True)
class _InklingBatchState:
    state: _InklingState
    spans: tuple[LoopSpan, ...]
    store: dict[str, dict[int, object]]
    pool: _InklingDecodeStatePool | None = None
    slots: tuple[int, ...] = ()
    indices: torch.Tensor | None = None
    move_rows: bool = False

    @torch.inference_mode()
    def unpack(self):
        # Use the physical order of the preceding op and exclude padding rows.
        if self.pool is None:
            if self.move_rows and self.state.uses_graph_stack:
                stack = torch.empty_like(self.state.stack)
                live = self.state.num_blocks + 1
                stack[:live].copy_(self.state.stack[:live])
                self.state.stack = stack
                self.state.inputs = self.state.inputs.clone()
                if self.state.bank is not None:
                    self.state.bank = self.state.bank.clone()
                self.state.uses_graph_stack = False
            self.state.store_rows(self.spans, self.store, copy=not self.move_rows)
        else:
            assert self.indices is not None
            self.pool.store(self.state, self.spans, self.store, self.slots, self.indices)


class InklingStateHandoff:
    def _take_state(self, step):
        states = [
            (step.draft_state if span.draft_coda else step.state)[span.request_id].pop(
                span.token_start
            )
            for span in step.ordered
        ]
        prepared = step.prepared_batch
        first = states[0]
        if isinstance(first, _InklingState) and first.frame is not None:
            frame = first.frame
            expected = step.padded_tokens or sum(span.token_count for span in step.ordered)
            if frame.prelude.shape[0] == expected:
                offset = 0
                for row in states:
                    if (
                        not isinstance(row, _InklingState)
                        or row.frame is not frame
                        or row.frame_start != offset
                    ):
                        break
                    offset += row.prelude.shape[0]
                else:
                    if offset == frame.live_tokens:
                        return frame
        if (
            isinstance(first, _InklingStateSlot)
            and prepared is not None
            and all(
                isinstance(item, _InklingStateSlot)
                and item.state is first.state
                and item.index == row[1]
                for item, row in zip(states, prepared.rows, strict=True)
            )
        ):
            state = first.state.select_rows(prepared.inputs.idx_mapping)
            if step.padded_tokens is not None:
                state.pad_rows(step.padded_tokens - state.prelude.shape[0])
            return state
        zero_storage = getattr(self, "_state_padding", None)
        if step.padded_tokens is not None and zero_storage is None:
            zero_storage = self._state_padding = {}
        return _InklingState.concatenate(
            [
                item.state.rows(item.index, item.index + 1, copy=len(states) == 1)
                if isinstance(item, _InklingStateSlot)
                else item
                for item in states
            ],
            step.padded_tokens,
            zero_storage,
        )

    def _decode_pool_for(self, step):
        if not execution(step).decode_slot_capacity or step.prepared_batch is None:
            return None
        pool = getattr(self, "_decode_state_pool", None)
        if pool is None:
            pool = self._decode_state_pool = _InklingDecodeStatePool(
                execution(step).decode_slot_capacity
            )
        return pool

    def _continue_core(self, state, prelude_dests=None, *, borrow_bank=False):
        model = self.model
        blocks = state.prelude_blocks
        bank = state.stack[blocks + 1 : state.num_blocks + 1]
        # The next graph stages these blocks before it overwrites the shared
        # stack. Changing the batch detaches all borrowed state in unpack().
        state.bank = bank if borrow_bank else bank.clone()
        state.num_blocks = blocks
        # A block-aligned CORE starts a new residual block immediately, so its
        # layers preserve the prelude slot throughout the pass.
        if model.loop_core.start % model.block_size:
            state.stack[blocks].copy_(state.prelude)
        if prelude_dests is None:
            prelude_dests = attn_res(
                state.stack[:blocks],
                state.prelude,
                None,
                model.attn_res.attn_queries[model.loop_core.start - 1],
                None,
                0.0,
                True,
            )
        state.inputs = prelude_dests

    @staticmethod
    def _prepare_core_routes(step, device):
        continuing, terminal = [], []
        continuing_rows, terminal_rows = [], []
        offset = 0
        for index, span in enumerate(step.ordered):
            spans, rows = (
                (terminal, terminal_rows) if span.last_core else (continuing, continuing_rows)
            )
            spans.append(index)
            end = offset + span.token_count
            rows.extend(range(offset, end))
            offset = end
        # MRv2's pinned, nonblocking input transfer keeps the host ahead of replay.
        indices = async_tensor_h2d(continuing_rows + terminal_rows, device=device, dtype=torch.long)
        cutoff = len(continuing_rows)
        return ((continuing, indices[:cutoff]), (terminal, indices[cutoff:]))

    def _store_fused_core_routes(self, step, state, blocks, inputs, routes, seq_idx):
        continuing_rows = routes.lengths[0]
        continue_width = continuing_rows
        if step.graphs is not None:
            prefill = any(span.prefill for span in routes.spans[0])
            choose = (
                step.graphs.padded_piecewise_size if prefill else step.graphs.padded_decode_size
            )
            continue_width = choose(continuing_rows) or continuing_rows
        cont_stack, cont_prelude, cont_inputs, bank, term_stack, term_prelude, term_inputs = (
            route_live_rows(state, blocks, inputs, routes, seq_idx, continue_width)
        )
        prelude_blocks = state.prelude_blocks
        continuing = _InklingState(
            cont_stack,
            cont_prelude,
            cont_inputs,
            bank,
            prelude_blocks,
            prelude_blocks,
        )
        if continuing.inputs is None:
            model = self.model
            continuing.inputs = attn_res(
                cont_stack[:prelude_blocks, :continuing_rows],
                cont_prelude[:continuing_rows],
                None,
                model.attn_res.attn_queries[model.loop_core.start - 1],
                None,
                0.0,
                True,
            )
        terminal = _InklingState(
            term_stack,
            term_prelude,
            term_inputs,
            None,
            prelude_blocks,
            blocks,
        )
        if continuing.inputs.shape[1] < continue_width:
            continuing.inputs = torch.nn.functional.pad(
                continuing.inputs, (0, 0, 0, continue_width - continuing_rows)
            )
        continuing.store_rows(routes.spans[0], step.state, copy=False, keep_frame=True)
        terminal.store_rows(routes.spans[1], step.state, copy=False)

    def _store_merged_core(self, step, state, blocks, inputs, routes):
        # The last layer writes the same stack for both routes. Its Coda mix is
        # consumed by terminal rows; continuing rows re-mix the Prelude stack.
        pool = self._decode_pool_for(step)
        for final, (indices, rows) in zip((False, True), routes, strict=True):
            spans = tuple(step.ordered[i] for i in indices)
            child = _InklingState(
                state.stack.index_select(1, rows),
                state.prelude.index_select(0, rows),
                inputs.index_select(1, rows) if final else None,
                None,
                state.prelude_blocks,
                blocks,
            )
            if not final:
                prelude_dests = (
                    state.inputs.index_select(1, rows) if state.bank is not None else None
                )
                self._continue_core(child, prelude_dests)
            if pool is None:
                child.store_rows(spans, step.state, copy=False)
            else:
                prepared = step.prepared_batch
                assert prepared is not None
                pool.store(
                    child,
                    spans,
                    step.state,
                    (prepared.rows[i][1] for i in indices),
                    prepared.inputs.idx_mapping.index_select(0, rows),
                )


@dataclass(slots=True)
class InklingExecution:
    compact_decode: object | None = None
    compact_cohort_floor: int | None = None
    core_group_metadata: tuple = ()
    decode_slot_capacity: int = 0
    coda_tail_moe: bool = False


def execution(step):
    # Some callers construct a single ordinary step directly.
    if step.model_payload is None:
        step.model_payload = InklingExecution()
    return step.model_payload
