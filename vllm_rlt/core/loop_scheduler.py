"""Schedule one loop operation using vLLM's request and KV interfaces."""

from collections import defaultdict
from collections.abc import Iterable

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import CachedRequestData, IterationDetails, NewRequestData
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.request import RequestStatus

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.boundary_policy import BoundaryPolicy
from vllm_rlt.core.kv_reservation import KVReservation, can_replay, full_depth_decode
from vllm_rlt.core.loop import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.core.request import LoopRequest, RequestState, SpanProgress, validate_request
from vllm_rlt.core.selection import SpanSelection
from vllm_rlt.models.specs import shares_pass_cache, validate_model_options

logger = init_logger("vllm.rlt.loop_scheduler")


_Submission = tuple[RequestState, SpanProgress, LoopSpan, bool]


class LoopScheduler(SpanSelection, SchedulerInterface):
    connector = None
    ec_connector = None

    def __init__(
        self,
        vllm_config,
        kv_cache_config,
        structured_output_manager,
        block_size,
        hash_block_size,
        mm_registry=MULTIMODAL_REGISTRY,
        include_finished_set=False,
        log_stats=False,
    ):
        config = vllm_config.scheduler_config
        self.layout = LoopLayout.from_model_config(vllm_config.model_config)
        self.max_model_len = vllm_config.model_config.max_model_len
        self.max_num_seqs = config.max_num_seqs
        self.max_num_active_seqs = getattr(config, "max_num_active_seqs", None) or self.max_num_seqs
        self.max_loras = vllm_config.lora_config.max_loras if vllm_config.lora_config else 0
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_num_scheduled_tokens = min(
            getattr(config, "max_num_scheduled_tokens", None) or self.max_num_batched_tokens,
            self.max_num_batched_tokens,
        )
        self.long_prefill_token_threshold = getattr(config, "long_prefill_token_threshold", 0)
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        self.wavefront_prefill = options.wavefront_prefill
        self.self_speculation = options.self_speculation
        self.trace_steps = options.trace_steps
        self.decode_pipeline = options.decode_pipeline
        self.async_prefill_lookahead = options.async_prefill_lookahead
        ordinary_tokens = not (
            self.wavefront_prefill or self.self_speculation or self.decode_pipeline
        )
        self._worker_decode = (
            ordinary_tokens and not self.layout.has_coda and not config.async_scheduling
        )
        self.batch_decode_coda = options.batch_decode_coda and ordinary_tokens
        self.finish_decode_token = (
            options.boundary_policy == "lockstep" and ordinary_tokens and self.layout.has_coda
        )
        self._ordinary = ordinary_tokens and self.layout.has_prelude and self.layout.has_coda
        shared_pass_cache = shares_pass_cache(vllm_config.model_config)
        self.coalesce_boundaries = options.boundary_policy == "coalesced"
        if self.coalesce_boundaries and (
            not self._ordinary or self.finish_decode_token or self.batch_decode_coda
        ):
            raise ValueError("rlt_coalesce_boundaries requires ordinary split Inkling scheduling")
        self.boundary = BoundaryPolicy(self, vllm_config, options)
        self._decode_due = False
        if self.decode_pipeline and (
            not self.self_speculation or not config.async_scheduling or shared_pass_cache
        ):
            raise ValueError("rlt_decode_pipeline requires async self-speculation and per-pass KV")
        if self.self_speculation and not self.layout.has_coda:
            raise ValueError("rlt self-speculation requires Inkling's Coda")
        validate_model_options(self.layout, options)
        self.prefill_chunk_size = options.prefill_chunk_size or max(
            1, self.max_num_batched_tokens // self.layout.num_loops
        )
        if self.wavefront_prefill and (
            not self.layout.has_prelude
            or shared_pass_cache
            or not 1 <= self.prefill_chunk_size <= self.max_num_batched_tokens
        ):
            raise ValueError("rlt wavefront prefill requires per-pass Inkling KV and a valid chunk")
        self.log_stats = log_stats
        self.hash_block_size = hash_block_size or block_size
        prefix_caching = vllm_config.cache_config.enable_prefix_caching
        if prefix_caching and shared_pass_cache and self.layout.num_loops > 1:
            # A cached prefix contains the donor's final-pass KV. A cold
            # prefill needs the KV written by the pass that is currently running.
            logger.info("RLT prefix caching is disabled for multi-pass shared KV")
            prefix_caching = False
        self.kv = KVCacheManager(
            kv_cache_config,
            self.max_model_len,
            block_size,
            self.hash_block_size,
            enable_caching=prefix_caching,
            log_stats=log_stats,
        )
        self._needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self._request_counts_changed = False
        self._reported_kv_usage = self.kv.usage if log_stats else 0.0
        self.reservation = KVReservation(self.kv, self._ordinary)
        self._states: dict[str, RequestState] = {}
        self._schedule_step = 0
        self._decode_frame = None
        self._in_flight: dict[int, list[_Submission]] = {}
        self._finished: set[str] = set()
        self._discarded_states: dict[str, tuple[int, ...]] = {}
        self._finished_by_client: dict[int, set[str]] = defaultdict(set)
        self._rejected_by_client: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        self._include_finished_set = include_finished_set
        self._pause_state = PauseState.UNPAUSED

    def add_request(self, request: LoopRequest) -> None:
        try:
            if request.request_id in self._states:
                raise VLLMValidationError(f"duplicate request ID {request.request_id}")
            validate_request(request, self.layout, self.self_speculation)
        except VLLMValidationError as error:
            self._rejected_by_client[request.client_index].append(
                EngineCoreOutput(
                    request.request_id,
                    [],
                    finish_reason=FinishReason.ERROR,
                    error=RequestError(code="validation_error", message=str(error)),
                )
            )
            return
        self._decode_frame = None
        self._states[request.request_id] = RequestState(request)
        self._request_counts_changed = True

    def _new_output(self, op):
        output = LoopSchedulerOutput.make_empty()
        output.op, output.step_id = op, self._schedule_step
        output.finished_req_ids, self._finished = self._finished, set()
        output.discarded_states, self._discarded_states = self._discarded_states, {}
        return output

    def schedule(self, throttle_prefills: bool = False) -> LoopSchedulerOutput:
        self._schedule_step += 1
        if self._decode_frame is not None:
            output = self._continue_decode_frame()
            if output is not None:
                return output
        if self._ordinary:
            selected, selected_op = self._select_ordinary(throttle_prefills)
        else:
            selected, selected_op = self._select_spans(throttle_prefills)
        blocked, self.reservation.blocked = self.reservation.blocked, None
        if blocked is not None and not selected and not self._in_flight:
            # Every attempted append failed, including replayable preemption.
            # No reserved op or outstanding receipt can release another page.
            request = blocked.request
            request.status = RequestStatus.FINISHED_ERROR
            self._rejected_by_client[request.client_index].append(
                EngineCoreOutput(
                    request.request_id,
                    [],
                    finish_reason=FinishReason.ERROR,
                    error=RequestError(
                        code="kv_cache_exhausted",
                        message="Insufficient KV cache to advance the request after preemption.",
                    ),
                )
            )
            self._release_finished(blocked)
        output = self._new_output(selected_op)
        output.spans = tuple(span for _, span in selected)
        cached = output.scheduled_cached_reqs
        context_requests = 0
        context_tokens = 0
        submissions = []
        counts = output.num_scheduled_tokens
        total = 0
        for state, span in selected:
            request = state.request
            work = state.spans[span.token_start]
            previous = counts.get(span.request_id, 0)
            counts[span.request_id] = previous + span.token_count
            total += span.token_count
            if not previous:
                if not state.known_to_worker:
                    output.scheduled_new_reqs.append(
                        NewRequestData.from_request(
                            request,
                            self.kv.get_block_ids(span.request_id),
                            list(request.all_token_ids),
                        )
                    )
                    state.known_to_worker = True
                else:
                    self._append_cached_request(
                        cached,
                        state,
                        span.token_start if work.awaiting_coda_at is not None else None,
                    )
                state.newly_allocated = None
            if span.prefill:
                context_requests += 1
                context_tokens += span.token_count
            state.in_flight += 1
            assert selected_op is not None
            work.budget_skipped_at = None
            advanced = self._on_submit(state, work, selected_op, span)
            submissions.append((state, work, span, advanced))
        if self._worker_decode and selected_op is LoopOp.CORE:
            output.finish_decode_batch = (
                len(submissions) == len(self._states)
                and not self._in_flight
                and not output.scheduled_new_reqs
                and all(
                    not span.prefill
                    and work.produces_token
                    and work.depth_limit == self.layout.num_loops
                    for _, work, span, _ in submissions
                )
            )
        if submissions:
            self._in_flight[output.step_id] = submissions
        if self._needs_kv_cache_zeroing:
            output.new_block_ids_to_zero = self.kv.take_new_block_ids() or None
        output.total_num_scheduled_tokens = total
        output.iteration_details = IterationDetails(
            num_prefill_requests=context_requests,
            num_prefill_tokens=context_tokens,
            num_decode_requests=len(selected) - context_requests,
            num_decode_tokens=output.total_num_scheduled_tokens - context_tokens,
        )
        return output

    def _preempt_for(self, waiting, selected) -> bool:
        selected_ids = {span.request_id for _, span in selected}
        for victim in reversed(self._states.values()):
            request = victim.request
            if (
                victim is waiting
                or request.status != RequestStatus.RUNNING
                or victim.in_flight
                or victim.spans
                or request.request_id in selected_ids
                or not can_replay(request, self.layout.num_loops)
            ):
                continue
            self._preempt(victim)
            return True
        return False

    def _preempt(self, state):
        self._decode_frame = None
        request = state.request
        self.kv.free(request)
        if state.known_to_worker:
            self._finished.add(request.request_id)
        state.known_to_worker = False
        state.spans.clear()
        state.allocated_until = state.reclaim_at = 0
        state.newly_allocated = None
        request.num_computed_tokens = 0
        request.status = RequestStatus.PREEMPTED
        request.num_preemptions += 1
        self._request_counts_changed = True

    @staticmethod
    def _append_cached_request(
        cached: CachedRequestData, state: RequestState, position: int | None
    ) -> None:
        request = state.request
        cached.req_ids.append(request.request_id)
        cached.new_block_ids.append(state.newly_allocated)
        cached.num_computed_tokens.append(
            request.num_computed_tokens if position is None else position
        )
        cached.num_output_tokens.append(request.num_output_tokens)

    def _on_submit(self, state, work, op, span) -> bool:
        work.next_op = None
        return False

    def _advance(self, work: SpanProgress, op: LoopOp, span: LoopSpan, exited: bool) -> None:
        if op is LoopOp.PRELUDE:
            work.next_op = LoopOp.CORE
        elif op is LoopOp.CORE:
            if span.propose_draft:
                work.draft_coda = True
                work.next_op = LoopOp.CODA
            elif span.last_core or exited:
                work.next_op = LoopOp.CODA if self.layout.has_coda else None
            else:
                work.next_depth += 1
                work.next_op = LoopOp.CORE
        elif span.draft_coda:
            work.draft_coda = False
            work.next_depth = 1
            work.next_op = LoopOp.CORE

    def update_from_output(self, scheduler_output, model_runner_output):
        submissions = self._in_flight.get(scheduler_output.step_id, ())
        op = scheduler_output.op
        exit_depths = (
            model_runner_output.exit_depths
            if isinstance(model_runner_output, LoopModelRunnerOutput)
            else ()
        )
        if exit_depths:
            if len(exit_depths) != len(submissions):
                raise RuntimeError("rlt exit results do not match the submitted spans")
            # Validate the entire receipt before advancing or publishing any row.
            for receipt, (state, work, span, _) in zip(exit_depths, submissions, strict=True):
                if receipt is None or state.request.status > RequestStatus.PREEMPTED:
                    continue
                if (
                    op is not LoopOp.CORE
                    or not span.depth <= receipt < work.depth_limit
                    or (receipt != span.depth and not scheduler_output.finish_decode_batch)
                    or (
                        receipt + 1 < work.depth_limit
                        and (not span.check_exit or receipt + 1 < span.min_loops)
                    )
                ):
                    raise RuntimeError(
                        f"rlt invalid exit depth {receipt + 1} for request {span.request_id}"
                    )
        self._in_flight.pop(scheduler_output.step_id, None)
        grouped, self._rejected_by_client = self._rejected_by_client, defaultdict(list)
        token_rows = (
            dict(zip(model_runner_output.req_ids, model_runner_output.sampled_token_ids))
            if scheduler_output.op is LoopOp.CODA or not self.layout.has_coda
            else {}
        )
        row_indices = (
            {request_id: i for i, request_id in enumerate(model_runner_output.req_ids)}
            if model_runner_output.logprobs is not None
            else {}
        )
        draft_tokens = getattr(model_runner_output, "draft_tokens", None) or {}
        for index, (state, work, span, advanced) in enumerate(submissions):
            request = state.request
            # A submitted state is retained (also on abort) until its last receipt.
            state.in_flight -= 1
            if request.status > RequestStatus.PREEMPTED:
                self._release_finished(state)
                continue

            assert op is not None
            receipt = exit_depths[index] if exit_depths else None
            if op is LoopOp.CORE:
                work.completed_depth = span.depth if receipt is None else receipt
            if advanced:
                # Async submission already advanced this nonterminal ordinary op.
                continue
            exited = receipt is not None
            if span.draft_coda:
                work.draft_token = draft_tokens.get(span.request_id)
                if work.draft_token is None:
                    raise RuntimeError(f"rlt draft Coda dropped request {span.request_id}")
            terminal = (op is LoopOp.CODA and not span.draft_coda) or (
                op is LoopOp.CORE and (span.last_core or exited) and not self.layout.has_coda
            )
            self._advance(work, op, span, exited)
            if not terminal:
                continue
            if request.num_computed_tokens != span.token_start:
                raise RuntimeError("rlt completed a token span ahead of its committed prefix")
            request.num_computed_tokens = span.token_end
            if self.kv.enable_caching and (
                work.prefill
                or (
                    span.token_end % self.hash_block_size == 0
                    and full_depth_decode(request, self.layout.num_loops)
                )
            ):
                self.kv.cache_blocks(request, span.token_end)
            del state.spans[span.token_start]
            if work.produces_token:
                tokens = token_rows.get(span.request_id, [])
                if not tokens:
                    raise RuntimeError(f"rlt final op did not sample request {span.request_id}")
                if work.draft_token is not None:
                    accepted = work.draft_token == tokens[0]
                    if self.trace_steps:
                        logger.info(
                            "rlt draft verdict request=%s accepted=%s", span.request_id, accepted
                        )
                    if accepted:
                        tokens[0] = work.draft_token
                if self.trace_steps and not self.layout.has_coda:
                    logger.info(
                        "rlt commit request=%s position=%d depth=%d",
                        span.request_id,
                        span.token_end,
                        work.completed_depth + 1,
                    )
                logprobs = None
                assert request.sampling_params is not None
                if request.sampling_params.num_logprobs is not None:
                    if isinstance(model_runner_output, LoopModelRunnerOutput):
                        logprobs = model_runner_output.logprobs_by_request.get(span.request_id)
                    elif model_runner_output.logprobs is not None:
                        logprobs = model_runner_output.logprobs.slice_request(
                            row_indices[span.request_id], len(tokens)
                        )
                if self.decode_pipeline and (lookahead := state.spans.get(span.token_end)):
                    retained = lookahead.input_token == tokens[0]
                    if self.trace_steps:
                        logger.info(
                            "rlt pipeline request=%s position=%d retained=%s",
                            span.request_id,
                            span.token_end,
                            retained,
                        )
                    if retained:
                        lookahead.tentative = False
                    else:
                        del state.spans[span.token_end]
                        self._discarded_states[span.request_id] = (span.token_end,)
                self._commit_tokens(request, tokens, grouped, logprobs=logprobs)
            lookahead = state.spans.get(span.token_end)
            if (
                lookahead is not None
                and lookahead.awaiting_coda_at == span.token_start
                and not request.is_finished()
            ):
                lookahead.awaiting_coda_at = None
            self._release_finished(state)

        clients = grouped.keys() | self._finished_by_client.keys()
        results = {
            client: EngineCoreOutputs(
                outputs=grouped.get(client, []),
                finished_requests=self._finished_by_client.get(client),
            )
            for client in clients
        }
        self._finished_by_client.clear()
        cache_stats = self.kv.prefix_cache_stats
        if self.log_stats and (
            self._request_counts_changed
            or scheduler_output.scheduled_new_reqs
            or self.kv.usage != self._reported_kv_usage
            or (
                cache_stats
                and (cache_stats.requests or cache_stats.preempted_requests or cache_stats.reset)
            )
        ):
            # A gauge-only snapshot drains no additional prefix observations.
            client = next(iter(results), 0)
            if client not in results:
                results[client] = EngineCoreOutputs()
            results[client].scheduler_stats = self.make_stats()
        return results

    def _commit_tokens(self, request, tokens, grouped, *, logprobs):
        accepted = []
        self._resolve_output_placeholder(request)
        for token in tokens:
            request.append_output_token_ids(token)
            accepted.append(token)
            if check_stop(request, self.max_model_len):
                break
        prefill_stats = request.take_prefill_stats()
        if prefill_stats is not None and self.kv.enable_caching:
            prefill_stats.finalize(self.kv.estimate_cached_tokens(request))
        grouped[request.client_index].append(
            EngineCoreOutput(
                request.request_id,
                accepted,
                new_logprobs=(
                    logprobs.slice_request(0, len(accepted)) if logprobs is not None else None
                ),
                finish_reason=request.get_finished_reason(),
                stop_reason=request.stop_reason,
                prefill_stats=prefill_stats,
            )
        )

    def _resolve_output_placeholder(self, request):
        pass

    def _release_finished(self, state):
        request = state.request
        if not request.is_finished() or state.in_flight:
            return
        self.kv.free(request)
        self._states.pop(request.request_id)
        self._request_counts_changed = True
        if state.known_to_worker:
            self._finished.add(request.request_id)
        if self._include_finished_set:
            self._finished_by_client[request.client_index].add(request.request_id)

    def finish_requests(self, request_ids: str | Iterable[str] | None, finished_status):
        self._decode_frame = None
        if request_ids is None:
            request_ids = tuple(self._states)
        elif isinstance(request_ids, str):
            request_ids = (request_ids,)
        finished = []
        for request_id in request_ids:
            state = self._states.get(request_id)
            if state is not None and not state.request.is_finished():
                state.request.status = finished_status
                self._request_counts_changed = True
                finished.append(state.request)
                self._release_finished(state)
        return finished

    def has_request(self, request_id):
        return request_id in self._states

    def get_num_unfinished_requests(self):
        return sum(not state.request.is_finished() for state in self._states.values())

    def has_finished_requests(self):
        return bool(self._finished or self._rejected_by_client or self._finished_by_client)

    @property
    def pause_state(self):
        return self._pause_state

    def set_pause_state(self, pause_state):
        self._decode_frame = None
        self._pause_state = pause_state

    def reset_prefix_cache(self, reset_running_requests=False, reset_connector=False):
        if reset_running_requests:
            running = [
                state
                for state in self._states.values()
                if state.request.status == RequestStatus.RUNNING
            ]
            if self._in_flight or any(
                not can_replay(state.request, self.layout.num_loops) for state in running
            ):
                return False
            for state in running:
                self._preempt(state)
        return self.kv.reset_prefix_cache()

    def reset_encoder_cache(self):
        pass

    def get_request_counts(self):
        running = sum(
            state.request.status == RequestStatus.RUNNING for state in self._states.values()
        )
        return running, self.get_num_unfinished_requests() - running

    def get_kv_cache_usage(self):
        return self.kv.usage

    def make_stats(self):
        if not self.log_stats:
            return None
        running, waiting = self.get_request_counts()
        self._request_counts_changed = False
        self._reported_kv_usage = self.kv.usage
        return SchedulerStats(
            num_running_reqs=running,
            num_waiting_reqs=waiting,
            kv_cache_usage=self._reported_kv_usage,
            prefix_cache_stats=self.kv.make_prefix_cache_stats(),
        )

    def get_grammar_bitmask(self, scheduler_output):
        return None

    def update_draft_token_ids(self, draft_token_ids):
        pass

    def update_draft_token_ids_in_output(self, draft_token_ids, scheduler_output):
        pass

    def shutdown(self):
        self._decode_frame = None
        for state in self._states.values():
            self.kv.free(state.request)
        self._states.clear()
        self._in_flight.clear()
