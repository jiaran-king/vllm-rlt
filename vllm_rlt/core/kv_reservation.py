"""Reserve native KV pages and reconstruct deterministic decode prefixes."""

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.request import RequestStatus

from vllm_rlt.core.request import LoopRequest, SpanProgress


def full_depth_decode(request: LoopRequest, num_loops: int) -> bool:
    """Whether every saved decode position has prompt-equivalent pass KV."""
    params = request.loop_params
    return (params.target_loops or params.max_loops or num_loops) == num_loops and (
        params.exit_threshold is None
        or params.exit_threshold >= 1.0
        or (params.min_loops or 1) == num_loops
    )


def can_replay(request: LoopRequest, num_loops: int) -> bool:
    # The first output was sampled from the full-depth prompt. Only
    # subsequent outputs have a committed decode position to reconstruct.
    params = request.loop_params
    return (
        request.num_output_tokens <= 1
        or params.exit_threshold is None
        or params.exit_threshold == 0.0
        or params.exit_threshold >= 1.0
        or (params.min_loops or 1) == (params.max_loops or num_loops)
    )


class KVReservation:
    def __init__(self, manager, ordinary):
        self.blocked = None
        # Within allocated pages the ordinary forward has no KV delta. A sliding
        # window can still release an old page before the next append boundary.
        self.page_sizes = set()
        self.retention = set()
        if not ordinary or getattr(manager, "enable_caching", True):
            return
        managers = (
            getattr(getattr(manager, "coordinator", None), "single_type_managers", None) or ()
        )
        if all(
            type(m) in (FullAttentionManager, SlidingWindowManager)
            and hasattr(m, "block_size")
            and (type(m) is not SlidingWindowManager or hasattr(m, "num_retained_tokens"))
            for m in managers
        ):
            self.page_sizes = {m.block_size for m in managers}
            self.retention = {
                (m.block_size, m.num_retained_tokens)
                for m in managers
                if type(m) is SlidingWindowManager
            }

    def reserve(self, scheduler, state, budget, selected):
        request = state.request
        start = request.num_computed_tokens
        hit_blocks, hit_count = scheduler.kv.empty_kv_cache_blocks, 0
        admission = not state.known_to_worker and not state.spans and start == 0
        if state.spans:
            last = next(reversed(state.spans.values()))
            start = last.start + last.count
        elif admission:
            # A preempted shallow request must reconstruct its generated IDs at
            # their decode depth, even if a full-depth donor cached those IDs.
            limit = (
                request.num_prompt_tokens
                if request.num_output_tokens
                and not full_depth_decode(request, scheduler.layout.num_loops)
                else None
            )
            hit_blocks, hit_count, request.shared_prefix_boundary = (
                scheduler.kv.get_computed_blocks(request, max_cache_hit_length=limit)
            )
        start += hit_count
        input_token = (
            scheduler._lookahead_token(state)
            if scheduler.decode_pipeline and start >= request.num_tokens and len(state.spans) == 1
            else None
        )
        pending = scheduler._pending_coda(state)
        produces_token = input_token is not None or (pending is not None and not pending.prefill)
        count = 1 if produces_token else min(budget, request.num_tokens - start)
        prefill = start < request.num_prompt_tokens
        if prefill:
            count = min(count, request.num_prompt_tokens - start)
            prefill_limit = (
                scheduler.prefill_chunk_size
                if scheduler.wavefront_prefill
                else scheduler.long_prefill_token_threshold
            )
            if prefill_limit:
                count = min(count, prefill_limit)
        elif count > 1:
            # MRv2 holds the saved IDs in prefill_token_ids. Rebuild each
            # generated position at its decode depth; sample only at the tail.
            count = 1
        if count < 1:
            return None
        reserve = start + count - request.num_computed_tokens - hit_count
        end = start + count
        processed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
        if end > state.allocated_until:
            blocks = scheduler.kv.allocate_slots(
                request,
                reserve,
                num_new_computed_tokens=hit_count,
                new_computed_blocks=hit_blocks,
                delay_cache_blocks=True,
            )
            while (
                blocks is None
                and pending is None
                and request.status == RequestStatus.RUNNING
                and scheduler._preempt_for(state, selected)
            ):
                blocks = scheduler.kv.allocate_slots(
                    request,
                    reserve,
                    num_new_computed_tokens=hit_count,
                    new_computed_blocks=hit_blocks,
                    delay_cache_blocks=True,
                )
            if blocks is None:
                if self.blocked is None or request.status == RequestStatus.RUNNING:
                    self.blocked = state
                return None

            if self.page_sizes:
                state.allocated_until = min(end + (-end % size) for size in self.page_sizes)
            state.newly_allocated = blocks.get_block_ids(allow_none=True)
        elif processed >= state.reclaim_at:
            scheduler.kv.remove_skipped_blocks(
                request.request_id, processed, request.num_prompt_tokens
            )
        if self.page_sizes and processed >= state.reclaim_at:
            state.reclaim_at = min(
                (
                    reach + (max(0, processed - reach) // size + 1) * size
                    for size, reach in self.retention
                ),
                default=scheduler.max_model_len + 1,
            )
        if admission:
            scheduler.kv.record_prefix_cache_stats(request, hit_count)
            if request.prefill_stats is not None and not request.num_preemptions:
                request.prefill_stats.set(request.num_prompt_tokens, hit_count, 0)
        request.num_computed_tokens += hit_count
        request.status = RequestStatus.RUNNING
        params = request.loop_params
        depth_limit = scheduler.layout.num_loops
        adaptive = False
        if not prefill:
            depth_limit = params.target_loops or params.max_loops or depth_limit
            adaptive = params.exit_threshold is not None and params.exit_threshold < 1.0
            if adaptive and not produces_token and start + count < request.num_tokens:
                # Saved positions have a deterministic exit. Rebuild their KV
                # without advancing the sampler for tokens we already own.
                if params.exit_threshold == 0.0:
                    depth_limit = params.min_loops or 1
                adaptive = False
        state.spans[start] = SpanProgress(
            start,
            count,
            depth_limit,
            prefill,
            produces_token or start + count == request.num_tokens,
            adaptive,
            scheduler.layout.first_op,
            input_token=input_token,
            tentative=input_token is not None,
            awaiting_coda_at=pending.start if pending is not None else None,
        )
        return state.spans[start]
