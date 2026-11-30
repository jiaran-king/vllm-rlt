"""Select ready spans within the token, row and native KV budgets."""

from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import CachedRequestData, IterationDetails
from vllm.v1.request import RequestStatus

from vllm_rlt.core.loop import LoopOp, LoopSpan
from vllm_rlt.core.request import RequestState, SpanProgress


class _LoraBatch:
    """Adapter capacity of one scheduler plan, independent of resident requests."""

    def __init__(self, limit):
        self.limit = limit
        self.ids: set[int] = set()

    def allows(self, request):
        adapter = request.lora_request
        return adapter is None or len(self.ids) < self.limit or adapter.lora_int_id in self.ids

    def add(self, request):
        if request.lora_request is not None:
            self.ids.add(request.lora_request.lora_int_id)


class SpanSelection:
    """Shared synchronous and asynchronous selection over the scheduler's live queues."""

    def _select_ordinary(self, throttle_prefills):
        # Ordinary tokens have a single executable span per request. Async CODA
        # may also reserve the next PRELUDE, which waits for the receipt before CORE.
        if self._pause_state == PauseState.PAUSED_ALL:
            return [], None
        ready, reserve, waiting = [], [], []
        default_op = None
        running = 0
        prelude = LoopOp.PRELUDE
        for state in self._states.values():
            status = state.request.status
            if status != RequestStatus.RUNNING:
                if status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                    waiting.append(state)
                continue
            running += 1
            work = next(iter(state.spans.values()), None)
            if work is None or (work.next_op is None and self._pending_coda(state) is not None):
                reserve.append(state)
                default_op = default_op or prelude
            elif work.next_op is not None and work.awaiting_coda_at is None:
                ready.append((state, work))
                default_op = default_op or work.next_op
        if self._pause_state == PauseState.PAUSED_NEW or (throttle_prefills and running):
            waiting.clear()

        if (
            ready
            and len(ready) == running
            and running <= min(self.max_num_seqs, self.max_num_scheduled_tokens)
            and (
                not self.max_loras
                or len(
                    {
                        state.request.lora_request.lora_int_id
                        for state, _ in ready
                        if state.request.lora_request is not None
                    }
                )
                <= self.max_loras
            )
        ):
            work = ready[0][1]
            op, depth = work.next_op, work.next_depth
            if op is not prelude and all(
                not item.prefill
                and item.count == 1
                and item.next_op is op
                and (op is LoopOp.CODA or item.next_depth == depth)
                for _, item in ready
            ):
                if self.coalesce_boundaries:
                    self.boundary.boundary_since.clear()
                    if op is LoopOp.CODA:
                        self.boundary.full_coda()
                if op is LoopOp.CORE:
                    self._decode_frame = (
                        ready,
                        [s.request.request_id for s, _ in ready],
                        [item.start for _, item in ready],
                        [s.request.num_output_tokens for s, _ in ready],
                    )
                return [(st, self._make_span(st.request, item, op)) for st, item in ready], op

        first = None
        depth = None
        op = default_op or (prelude if waiting else None)
        if self.coalesce_boundaries:
            op, first, depth = self.boundary.coalesced_op(self, ready, reserve, running, op)
            if op is LoopOp.CORE and depth is None:
                # Keep chunked prompts on the wide, homogeneous prefill graph.
                # Ordinary decode cohorts can share a FULL graph across depths.
                prompt = next((w for _, w in ready if w.prefill and w.next_op is op), None)
                if prompt is not None:
                    depth = first[1].next_depth if first is not None else prompt.next_depth
        elif ready:
            first = self.boundary.choose_first_span(self, ready)
            if first is not None:
                op = first[1].next_op
            if (
                self.finish_decode_token
                and op is LoopOp.CORE
                and any(work.prefill and work.next_op is op for _, work in ready)
            ):
                depth = (first or next(pair for pair in ready if pair[1].next_op is op))[
                    1
                ].next_depth
        selected = []
        loras = _LoraBatch(self.max_loras) if self.max_loras else None
        budget = self.max_num_scheduled_tokens
        if first is not None:
            state, work = first
            selected.append((state, self._make_span(state.request, work, op)))
            if loras is not None:
                loras.add(state.request)
            budget -= work.count
        for state, work in ready:
            if work.next_op is not op or (first is not None and work is first[1]):
                continue
            if len(selected) == self.max_num_seqs or work.count > budget:
                if work.budget_skipped_at is None:
                    work.budget_skipped_at = self._schedule_step
                continue
            if depth is not None and work.next_depth != depth:
                continue
            if loras is not None and not loras.allows(state.request):
                continue
            selected.append((state, self._make_span(state.request, work, op)))
            if loras is not None:
                loras.add(state.request)
            budget -= work.count
        if depth is not None and (
            len(selected) == self.max_num_seqs or budget < self.max_num_scheduled_tokens
        ):
            # A different depth can be visited before this batch consumes its budget.
            # Preserve its admission priority on the next plan if it no longer fits.
            for _, work in ready:
                if (
                    work.next_op is op
                    and work.next_depth != depth
                    and (len(selected) == self.max_num_seqs or work.count > budget)
                    and work.budget_skipped_at is None
                ):
                    work.budget_skipped_at = self._schedule_step
        if op is prelude:
            # A decode cohort can give up one PRELUDE to avoid padding a
            # prompt into a wider graph. It takes its turn on the next PRELUDE.
            self._decode_due = bool(
                self.boundary.prompt_sizes
                and waiting
                and reserve
                and not selected
                and not self._decode_due
                and self.boundary.prefer_prompt_batch(self, reserve, waiting, running, budget)
            )
            # Running allocations may preempt a later candidate. Recount only
            # when there are waiting admissions that can use the freed slot.
            for state in () if self._decode_due else reserve:
                if not budget or len(selected) == self.max_num_seqs:
                    break
                if state.request.status == RequestStatus.RUNNING and (
                    loras is None or loras.allows(state.request)
                ):
                    work = self.reservation.reserve(self, state, budget, selected)
                    if work is not None:
                        selected.append((state, self._make_span(state.request, work, op)))
                        if loras is not None:
                            loras.add(state.request)
                        budget -= work.count
            if waiting and budget and len(selected) < self.max_num_seqs:
                running = sum(
                    s.request.status == RequestStatus.RUNNING for s in self._states.values()
                )
                for state in waiting:
                    if running >= self.max_num_active_seqs or (throttle_prefills and running):
                        break
                    if loras is not None and not loras.allows(state.request):
                        continue
                    work = self.reservation.reserve(self, state, budget, selected)
                    if work is not None:
                        selected.append((state, self._make_span(state.request, work, op)))
                        if loras is not None:
                            loras.add(state.request)
                        budget -= work.count
                        running += 1
                        if not budget or len(selected) == self.max_num_seqs:
                            break
            if self._decode_due and not selected:
                self._decode_due = False
                return self._select_spans(throttle_prefills)
        if selected:
            if self.coalesce_boundaries:
                self.boundary.boundary_since.pop(op, None)
            return selected, op
        if op is prelude and ready:
            # Page growth failed. Dispatch work with existing pages, rechecking
            # its owner because the reservation attempt could have preempted it.
            return self._select_spans(throttle_prefills, reserved_only=True)
        return [], None

    def _select_spans(self, throttle_prefills, *, reserved_only=False):
        selected: list[tuple[RequestState, LoopSpan]] = []
        loras = _LoraBatch(self.max_loras) if self.max_loras else None
        selected_op = None
        selected_depth = None
        budget = self.max_num_scheduled_tokens
        ready = self._ready_reserved_spans()
        align_core_depth = (self.finish_decode_token or self.coalesce_boundaries) and any(
            work.prefill and work.next_op is LoopOp.CORE for _, work in ready
        )
        first = self.boundary.choose_first_span(self, ready)
        if reserved_only:
            if not ready:
                return [], None
            first = first or ready[0]
            align_core_depth |= self.coalesce_boundaries and not self.boundary.mixed
        if first is not None:
            state, work = first
            selected_op = work.next_op
            selected_depth = work.next_depth
            selected.append((state, self._make_span(state.request, work, selected_op)))
            if loras is not None:
                loras.add(state.request)
            budget -= work.count

        for state in self._schedule_candidates(throttle_prefills):
            if budget == 0 or len(selected) == self.max_num_seqs:
                break
            if self.decode_pipeline and state.in_flight:
                continue
            if loras is not None and not loras.allows(state.request):
                continue
            picked_depths = (
                {first[1].next_depth} if first is not None and state is first[0] else set()
            )
            for work in self._ready_spans(state):
                op = work.next_op if work is not None else self.layout.first_op
                depth = work.next_depth if work is not None else 0
                if (
                    op is None
                    or (selected_op is not None and selected_op is not op)
                    or (
                        align_core_depth
                        and op is LoopOp.CORE
                        and selected_depth is not None
                        and depth != selected_depth
                    )
                    or depth in picked_depths
                ):
                    continue
                if work is None:
                    if reserved_only:
                        continue
                    work = self.reservation.reserve(self, state, budget, selected)
                    if work is None:
                        continue
                if work.count > budget:
                    continue

                span = self._make_span(state.request, work, op)
                selected.append((state, span))
                if loras is not None:
                    loras.add(state.request)
                selected_op = op
                selected_depth = depth
                picked_depths.add(span.depth)
                budget -= work.count
                if budget == 0 or len(selected) == self.max_num_seqs:
                    break

        if selected:
            self._remember_budget_skips(ready, selected, selected_op, budget)

        return selected, selected_op

    def _ready_reserved_spans(self):
        if self._pause_state == PauseState.PAUSED_ALL:
            return []
        return [
            (state, work)
            for state in self._states.values()
            if state.request.status == RequestStatus.RUNNING
            and state.spans
            and not (self.decode_pipeline and state.in_flight)
            for work in self._ready_spans(state)
            if work is not None and work.next_op is not None
        ]

    def _remember_budget_skips(self, ready, selected, op, budget):
        selected_positions = {(span.request_id, span.token_start) for _, span in selected}
        slots_full = len(selected) == self.max_num_seqs
        for state, work in ready:
            if (
                work.next_op is op
                and work.budget_skipped_at is None
                and state.request.status == RequestStatus.RUNNING
                and (slots_full or work.count > budget)
                and (state.request.request_id, work.start) not in selected_positions
            ):
                work.budget_skipped_at = self._schedule_step

    def _schedule_candidates(self, throttle_prefills):
        if self._pause_state == PauseState.PAUSED_ALL:
            return
        running, waiting = [], []
        for state in self._states.values():
            if state.request.status == RequestStatus.RUNNING:
                running.append(state)
            elif state.request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED):
                waiting.append(state)

        # A running request can preempt a later candidate while extending its KV.
        for state in running:
            if state.request.status == RequestStatus.RUNNING:
                yield state
        if self._pause_state == PauseState.PAUSED_NEW:
            return
        num_running = sum(state.request.status == RequestStatus.RUNNING for state in running)
        for state in waiting:
            if num_running >= self.max_num_active_seqs or (throttle_prefills and num_running):
                break
            yield state
            num_running += state.request.status == RequestStatus.RUNNING

    def _ready_spans(self, state):
        if not state.spans:
            yield None
            return
        active = tuple(state.spans.values())
        last = active[-1]
        if (
            self.wavefront_prefill
            and len(active) < self.layout.num_loops
            and last.completed_depth >= 0
            and last.start + last.count < state.request.num_prompt_tokens
        ):
            yield None
        elif self.decode_pipeline and len(active) == 1 and self._lookahead_token(state) is not None:
            yield None
        elif self._pending_coda(state) is not None:
            yield None
        previous = None
        for work in active:
            if work.awaiting_coda_at is None and (
                previous is None
                or (work.next_op is LoopOp.CORE and previous.completed_depth >= work.next_depth)
            ):
                yield work
            previous = work

    def _make_span(self, request, work, op):
        last_core = op is LoopOp.CORE and work.next_depth + 1 == work.depth_limit
        if self._ordinary:
            if (
                op is LoopOp.CORE
                and work.next_depth == 0
                and not last_core
                and work.first_span is not None
            ):
                return work.first_span
            span = LoopSpan(
                request.request_id,
                work.start,
                work.count,
                work.next_depth,
                work.prefill,
                last_core,
                op is LoopOp.CODA and work.produces_token,
            )
            if op is LoopOp.PRELUDE:
                work.first_span = span
            return span
        return LoopSpan(
            request.request_id,
            work.start,
            work.count,
            work.next_depth,
            prefill=work.prefill,
            last_core=last_core,
            sample=work.produces_token
            and not work.draft_coda
            and (op is LoopOp.CODA or (last_core and not self.layout.has_coda)),
            exit_threshold=(
                request.loop_params.exit_threshold if op is LoopOp.CORE and work.adaptive else None
            ),
            min_loops=request.loop_params.min_loops or 1,
            propose_draft=(
                self.self_speculation
                and not work.prefill
                and work.produces_token
                and op is LoopOp.CORE
                and work.next_depth == 0
                and not work.tentative
                and work.depth_limit > 1
            ),
            draft_coda=work.draft_coda,
            input_token=work.input_token,
        )

    def _lookahead_token(self, state):
        request = state.request
        first = next(iter(state.spans.values()))
        if (
            first.prefill
            or first.tentative
            or request.num_output_tokens + 1 >= request.max_tokens
            or first.start + first.count >= self.max_model_len
        ):
            return None
        return first.draft_token

    def _pending_coda(self, state) -> SpanProgress | None:
        return None

    def _continue_decode_frame(self):
        rows, ids, starts, output_counts = self._decode_frame
        first = rows[0][1]
        op, depth = first.next_op, first.next_depth
        if op is None or not all(
            work.next_op is op and (op is LoopOp.CODA or work.next_depth == depth)
            for _, work in rows
        ):
            self._decode_frame = None
            return None
        # Between the first ordinary CORE and its CODA no row can commit a
        # token or acquire KV pages. Worker deltas remain independent per plan.
        output = self._new_output(op)
        n = len(ids)
        output.num_scheduled_tokens = dict.fromkeys(ids, 1)
        output.total_num_scheduled_tokens = n
        output.scheduled_cached_reqs = CachedRequestData(
            req_ids=ids.copy(),
            new_token_ids=[],
            new_block_ids=[None] * n,
            num_computed_tokens=starts.copy(),
            num_output_tokens=output_counts.copy(),
        )
        output.iteration_details = IterationDetails(num_decode_requests=n, num_decode_tokens=n)
        spans, receipts = [], []
        for state, work in rows:
            span = self._make_span(state.request, work, op)
            state.in_flight += 1
            receipts.append((state, work, span, self._on_submit(state, work, op, span)))
            spans.append(span)
        output.spans = tuple(spans)
        self._in_flight[output.step_id] = receipts
        if op is LoopOp.CODA:
            self._decode_frame = None
            if self.coalesce_boundaries:
                self.boundary.full_coda()
        return output
