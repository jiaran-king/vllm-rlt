"""Choose token boundaries and price prompt admission against captured graph widths."""

from bisect import bisect_left

from vllm.config.compilation import (
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)

from vllm_rlt.config import effective_compact_mixed_core
from vllm_rlt.core.loop import LoopOp
from vllm_rlt.models.specs import layer_costs


class BoundaryPolicy:
    def __init__(self, scheduler, vllm_config, options):
        self.mixed = effective_compact_mixed_core(vllm_config, options)
        if scheduler.coalesce_boundaries and self.mixed:
            self.core_layers, self.boundary_layers = layer_costs(vllm_config.model_config)
        self.split_interval = 2 * scheduler.layout.num_loops
        self.boundary_since: dict[LoopOp, int] = {}
        self.full_codas = 0
        self.prompt_sizes = ()
        self.decode_sizes = ()
        compilation = getattr(vllm_config, "compilation_config", None)
        if (
            (scheduler.finish_decode_token or scheduler.coalesce_boundaries)
            and compilation is not None
            and compilation.max_cudagraph_capture_size
            and not vllm_config.cache_config.enable_prefix_caching
            and vllm_config.parallel_config.tensor_parallel_size == 1
        ):
            self.prompt_sizes = tuple(
                sorted(
                    n
                    for n in compilation.prefill_cudagraph_capture_token_sizes or ()
                    if 0 < n <= scheduler.max_num_batched_tokens
                )
            )
            self.decode_sizes = tuple(
                n
                for n, _ in decode_cudagraph_capture_shapes(
                    compilation.decode_cudagraph_capture_request_sizes or (),
                    {1: min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)},
                    decode_cudagraph_capture_max_tokens(compilation),
                )
            )

    def full_coda(self):
        if not self.mixed:
            self.full_codas = min(self.split_interval, self.full_codas + 1)

    def prefer_prompt_batch(self, scheduler, reserve, waiting, running, budget):
        if any(st.request.num_computed_tokens < st.request.num_prompt_tokens for st in reserve):
            return False
        seats = max(0, scheduler.max_num_active_seqs - running)
        prompts = waiting[:seats]
        rows = len(reserve)
        if not prompts or rows + len(prompts) > scheduler.max_num_seqs:
            return False
        limit = scheduler.long_prefill_token_threshold or budget
        tokens = sum(
            min(limit, st.request.num_tokens - st.request.num_computed_tokens) for st in prompts
        )
        together = bisect_left(self.prompt_sizes, tokens + rows)
        decode = bisect_left(self.decode_sizes, rows)
        if (
            tokens + rows > budget
            or together == len(self.prompt_sizes)
            or decode == len(self.decode_sizes)
        ):
            return False
        prompt = bisect_left(self.prompt_sizes, tokens)
        return self.prompt_sizes[together] > self.prompt_sizes[prompt] + self.decode_sizes[decode]

    def coalesced_op(self, scheduler, ready, reserve, running, default):
        prelude, core, coda = LoopOp.PRELUDE, LoopOp.CORE, LoopOp.CODA
        if not ready:
            self.boundary_since.clear()
            return default, None, None
        first = self.choose_first_span(scheduler, ready)
        if first is not None and first[1].budget_skipped_at is not None:
            work = first[1]
            return (
                work.next_op,
                first,
                work.next_depth if work.next_op is core and not self.mixed else None,
            )

        cores = [pair for pair in ready if pair[1].next_op is core]
        codas = [pair for pair in ready if pair[1].next_op is coda]
        # A partially admitted prompt keeps the existing chunk/catch-up policy.
        # Any available new requests enter on the next PRELUDE within its token budget.
        if any(work.prefill for _, work in ready) or any(
            state.request.num_computed_tokens < state.request.num_prompt_tokens for state in reserve
        ):
            self.boundary_since.clear()
            self.full_codas = 0
            choice = (
                self._advance_ready_core(scheduler, first, ready)
                if first is None or first[1].produces_token
                else first
            )
            op = choice[1].next_op if choice else default
            depth = None
            if op is core and not self.mixed:
                depth = (
                    choice[1].next_depth if choice else min(work.next_depth for _, work in cores)
                )
            return op, choice, depth

        # Bound waits for each ready boundary even while other rows keep
        # supplying executable CORE work.
        forward_capacity = min(scheduler.max_num_seqs, scheduler.max_num_scheduled_tokens)
        capacity = min(running, forward_capacity)
        limit = scheduler.layout.num_loops
        sizes = {coda: len(codas), prelude: len(reserve)}
        for op, count in sizes.items():
            if count:
                self.boundary_since.setdefault(op, scheduler._schedule_step)
            else:
                self.boundary_since.pop(op, None)
        due = min(self.boundary_since, key=self.boundary_since.get, default=None)
        if due is not None and scheduler._schedule_step - self.boundary_since[due] >= 2 * limit + 2:
            return due, None, None
        if len(codas) >= capacity:
            self.full_coda()
            return coda, None, None
        if codas and cores and 2 * len(codas) >= capacity:
            if self.mixed:
                release = self._release_mixed_coda(scheduler, codas, cores, capacity)
            else:
                release = self.full_codas >= self.split_interval
            if release:
                self.full_codas = 0
                return coda, None, None
        if reserve and len(reserve) * 2 >= capacity:
            return prelude, None, None
        if cores:
            depth = None if self.mixed else min(work.next_depth for _, work in cores)
            return core, None, depth
        if codas:
            return coda, None, None
        return default, None, None

    def _release_mixed_coda(self, scheduler, codas, cores, capacity):
        exits = len(codas)
        refill = cores[: capacity - exits]
        depths = [work.depth_limit for _, work in (*codas, *refill)]
        peak = max(depths) if len(depths) == capacity else scheduler.layout.num_loops

        # Compare the unused CORE row-layers in a synchronized batch with
        # the cost of an extra PRELUDE and CODA over that batch.
        saved = sum(peak - depth for depth in depths)
        if saved * self.core_layers <= capacity * self.boundary_layers:
            return False
        # Wait one CORE if the fractional gain in exiting rows (joining/exits)
        # exceeds the fraction of next-token CORE work we could advance now
        # (exits/work). Charge any unfilled rows at peak depth.
        joining = sum(work.next_depth + 1 == work.depth_limit for _, work in refill)
        return joining * (capacity * peak - saved) <= exits * exits

    def choose_first_span(self, scheduler, ready):
        first = first_priority = None
        for state, work in ready:
            if work.budget_skipped_at is not None:
                priority = (0, work.budget_skipped_at)
            elif (work.next_op is LoopOp.CODA and not work.draft_coda) or (
                work.next_op is LoopOp.CORE
                and not scheduler.layout.has_coda
                and work.next_depth + 1 == work.depth_limit
            ):
                priority = (1 if work.produces_token else 2, 0)
            else:
                continue
            if first_priority is None or priority < first_priority:
                first = (state, work)
                first_priority = priority
        if scheduler.finish_decode_token and first_priority in (None, (1, 0)):
            return self._advance_ready_core(scheduler, first, ready)
        if scheduler.batch_decode_coda and first_priority == (1, 0):
            return self._batch_ready_decode_coda(scheduler, first, ready)
        return first

    def _advance_ready_core(self, scheduler, first, ready):
        if first is not None and any(
            work.prefill and work.next_op is LoopOp.CODA for _, work in ready
        ):
            return first

        core = [(state, work) for state, work in ready if work.next_op is LoopOp.CORE]
        # A prompt shares the token barrier: a shallow decode CODA would
        # otherwise open a PRELUDE before the prompt finishes its COREs.
        align = any(work.prefill for _, work in core)
        candidate = min(
            core,
            key=lambda pair: (pair[1].next_depth, pair[1].prefill),
            default=None,
        )
        if align and candidate is not None:
            depth = candidate[1].next_depth
            core = [pair for pair in core if pair[1].next_depth == depth]
        if (
            len(core) > scheduler.max_num_seqs
            or sum(work.count for _, work in core) > scheduler.max_num_scheduled_tokens
        ):
            return first
        if candidate is None:
            return first

        if first is not None:
            waiting = [
                work
                for _, work in ready
                if work.next_op is LoopOp.CODA and not work.prefill and work.produces_token
            ]
            if not waiting or any(
                work.coda_deferrals >= scheduler.layout.num_loops - 1 for work in waiting
            ):
                return first
            for work in waiting:
                work.coda_deferrals += 1
        return candidate

    def _batch_ready_decode_coda(self, scheduler, first, ready):
        if first[1].next_op is not LoopOp.CODA or any(work.prefill for _, work in ready):
            return first
        waiting = []
        final_core = []
        core_tokens = 0
        capacity = min(scheduler.max_num_seqs, scheduler.max_num_scheduled_tokens)
        for state, work in ready:
            if work.next_op is LoopOp.CODA:
                if work.coda_waited or not work.produces_token or work.draft_coda:
                    return first
                waiting.append(work)
            elif work.next_op is LoopOp.CORE:
                core_tokens += work.count
                if work.next_depth + 1 == work.depth_limit and not work.adaptive:
                    final_core.append((state, work))
        if not final_core or core_tokens > capacity or len(waiting) + len(final_core) > capacity:
            return first
        # One useful CORE plan can make more rows ready to sample. A waiting
        # Coda gets its usual priority on the next scheduling decision.
        for work in waiting:
            work.coda_waited = True
        return final_core[0]
