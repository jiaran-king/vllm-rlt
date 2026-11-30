"""Execute loop steps through the existing MRv2 worker and input builders."""

from collections import defaultdict, deque
from dataclasses import replace

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.outputs import AsyncModelRunnerOutput, LogprobsLists, ModelRunnerOutput
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.workspace import lock_workspace

from vllm_rlt.config import LoopRuntimeConfig, effective_compact_mixed_core
from vllm_rlt.core.loop import LoopLayout, LoopOp
from vllm_rlt.core.output import LoopModelRunnerOutput, LoopSchedulerOutput
from vllm_rlt.models.base import LoopModelAdapter
from vllm_rlt.worker.input_batches import LoopInputBatches, _DecodeCohort
from vllm_rlt.worker.loop_state import LoopExecution, PreparedBatch, loop_execution

logger = init_logger("vllm.rlt.loop_model_runner")


class LoopModelRunner(LoopInputBatches, GPUModelRunner):
    def __init__(self, vllm_config, device, graph_mode):
        super().__init__(vllm_config, device)
        self._loop_graphs = None
        if graph_mode not in (None, CUDAGraphMode.NONE):
            from vllm_rlt.worker.loop_graph import LoopCudaGraphs

            self._loop_graphs = LoopCudaGraphs(vllm_config, graph_mode)
        self._loop_states: dict[str, dict[int, object]] = {}
        self._draft_states: dict[str, dict[int, object]] = {}
        self._loop_completion: ModelRunnerOutput | None = None
        self._prepared_batch: PreparedBatch | None = None
        self._decode_cohorts: dict[tuple, _DecodeCohort] = {}
        self._cohort_limit = 2 * LoopLayout.from_model_config(self.model_config).num_loops + 2
        self._uva_capacity = max(2, vllm_config.max_concurrent_batches)
        self._uva_pending: deque[torch.cuda.Event] = deque()
        self._uva_current: torch.cuda.Event | None = None
        self._uva_current_recorded = False
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        self._early_uva_release = (
            self.parallel_config.world_size == 1
            and vllm_config.kv_transfer_config is None
            and vllm_config.speculative_config is None
            and vllm_config.lora_config is None
            and not options.self_speculation
        )
        self._trace_steps = options.trace_steps
        self._wavefront_prefill = options.wavefront_prefill
        self._mixed_core = options.mixed_core
        self._compact_mixed_core = effective_compact_mixed_core(vllm_config, options)
        self._packed_prefill = options.packed_prefill
        self._decode_pipeline = options.decode_pipeline
        self._merge_decode_core = options.merge_decode_core
        self._merge_prefill_core = options.merge_prefill_core
        self._decode_state_slots = options.decode_state_slots
        if (self._mixed_core or self._packed_prefill) and (
            self.parallel_config.tensor_parallel_size != 1
            or getattr(self.model_config, "enable_return_routed_experts", False)
        ):
            raise ValueError(
                "RLT CORE packing requires TP=1 with routed-experts reporting disabled"
            )

    def _needs_loop_graph_capture(self):
        graphs = self._loop_graphs
        return (
            graphs is not None
            and bool(graphs.sizes)
            and not graphs.warmed_up
            and getattr(self.get_model(), "rlt_graph_warmup", False)
        )

    def needs_cudagraph_capture(self):
        return self._needs_loop_graph_capture() or super().needs_cudagraph_capture()

    @torch.inference_mode()
    def capture_model(self, *, profile_only=False):
        self._clear_prepared_batch()
        self._decode_cohorts.clear()
        if not self._needs_loop_graph_capture():
            return super().capture_model(profile_only=profile_only)
        memory = 0
        if super().needs_cudagraph_capture():
            memory += super().capture_model(profile_only=profile_only)
        assert self._loop_graphs is not None
        self._bind_input_storage()
        layout = LoopLayout.from_model_config(self.model_config)
        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            free_before = torch.accelerator.get_memory_info()[0]
            try:
                prepare = getattr(self.model_state, "prepare_capture", None)
                if prepare is not None:
                    prepare(self, self._loop_graphs)
                self._loop_graphs.warmup(self, layout, profile_only=profile_only)
                torch.accelerator.empty_cache()
                memory += max(0, free_before - torch.accelerator.get_memory_info()[0])
            finally:
                if profile_only:
                    # vLLM releases the temporary KV cache and graph pool next.
                    self._loop_graphs.entries.clear()
                    release = getattr(self.model_state, "release_profile_capture", None)
                    if release is not None:
                        release()
        if not profile_only:
            lock_workspace()
        return memory

    def update_requests(self, scheduler_output):
        super().update_requests(scheduler_output)
        step = loop_execution.get()
        if step is None or not (self._wavefront_prefill or self._decode_pipeline):
            return
        req_states = self.req_states
        seen = set()
        for span in step.spans:
            if span.request_id in seen:
                continue
            seen.add(span.request_id)
            slot = req_states.req_id_to_index[span.request_id]
            req_states.num_computed_tokens_np[slot] = span.token_start
            req_states.num_computed_prefill_tokens[slot] = min(
                span.token_start, req_states.prefill_len.np[slot]
            )
            req_states.num_computed_tokens.stage_write_elem(slot, span.token_start)
        req_states.num_computed_tokens.apply_write()

    def _record_uva_completion(self):
        if not self._uva_current_recorded:
            assert self._uva_current is not None
            self._uva_current.record(self.main_stream)
            self._uva_current_recorded = True

    def _submit_forward(self, scheduler_output, *args, **kwargs):
        if not kwargs.get("dummy_run"):
            # An intermediate RLT receipt can reach EngineCore before device work
            # finishes, and one plan can issue several MRv2 forwards. Count the
            # actual consumers before rotating MRv2's host-visible staging slots.
            if self._uva_current is not None:
                self._record_uva_completion()
                self._uva_pending.append(self._uva_current)
            if len(self._uva_pending) == self._uva_capacity:
                self._uva_current = self._uva_pending.popleft()
                self._uva_current.synchronize()
            else:
                self._uva_current = torch.cuda.Event(blocking=True)
            self._uva_current_recorded = False
            step = loop_execution.get()
            if (
                self._early_uva_release
                and step is not None
                and step.op in (LoopOp.PRELUDE, LoopOp.CORE)
                and self.ubatch_runner is None
                and not getattr(self.model, "rlt_core_samples", False)
            ):
                # The Inkling model state signals after enqueuing the input readers.
                step.release_uva_inputs = self._record_uva_completion
        return super().execute_model(scheduler_output, *args, **kwargs)

    def execute_model(self, scheduler_output, *args, **kwargs):
        if not isinstance(scheduler_output, LoopSchedulerOutput) or kwargs.get("dummy_run"):
            self._clear_prepared_batch()
            self._decode_cohorts.clear()
            return self._submit_forward(scheduler_output, *args, **kwargs)

        if (
            scheduler_output.finished_req_ids
            or scheduler_output.preempted_req_ids
            or scheduler_output.scheduled_new_reqs
            or scheduler_output.discarded_states
            or scheduler_output.new_block_ids_to_zero
            or scheduler_output.kv_cache_block_copies
            or any(
                block_ids is not None
                for block_ids in scheduler_output.scheduled_cached_reqs.new_block_ids
            )
        ):
            self._clear_prepared_batch()
        if (
            scheduler_output.finished_req_ids
            or scheduler_output.preempted_req_ids
            or scheduler_output.scheduled_new_reqs
        ):
            self._decode_cohorts.clear()
        for request_id in scheduler_output.finished_req_ids:
            self._loop_states.pop(request_id, None)
            self._draft_states.pop(request_id, None)
        for request_id in scheduler_output.preempted_req_ids or ():
            self._loop_states.pop(request_id, None)
            self._draft_states.pop(request_id, None)
        for request_id, positions in scheduler_output.discarded_states.items():
            for states in (self._loop_states, self._draft_states):
                if request_id in states:
                    for position in positions:
                        states[request_id].pop(position, None)
        op = scheduler_output.op
        if op is None:
            return self._submit_forward(scheduler_output, *args, **kwargs)

        if not getattr(self.model, "rlt_loop_ops", False):
            raise RuntimeError("the rlt worker loaded a model without the loop plugin adapter")
        if self._trace_steps:
            logger.info("rlt step %s %s", op.value, scheduler_output.spans)
        if self._loop_completion is not None:
            raise RuntimeError("a loop completion is still waiting to be collected")

        core_samples = op is LoopOp.CORE and getattr(self.model, "rlt_core_samples", False)
        manual_coda = op is LoopOp.CODA and any(span.draft_coda for span in scheduler_output.spans)
        adapter: LoopModelAdapter = self.model
        groups = adapter.execution_groups(self, scheduler_output)
        if self._trace_steps and op is LoopOp.CORE:
            for group in groups:
                depths = sorted({span.depth for span in group.spans})
                if len(depths) > 1:
                    logger.info(
                        "rlt packed core depths=%s spans=%d tokens=%d",
                        depths,
                        len(group.spans),
                        sum(span.token_count for span in group.spans),
                    )
        # Worker request/block deltas apply once even when several groups execute.
        exits: dict[str, int] = {}
        sampled: dict[str, list[int]] = {}
        drafts: dict[str, int] = {}
        logprobs: dict[str, LogprobsLists] = {}
        for index, group in enumerate(groups):
            spans = group.spans
            group_output = scheduler_output
            if len(groups) > 1:
                counts: dict[str, int] = defaultdict(int)
                for span in spans:
                    counts[span.request_id] += span.token_count
                group_output = replace(
                    scheduler_output,
                    spans=tuple(spans),
                    num_scheduled_tokens=dict(counts),
                    total_num_scheduled_tokens=sum(span.token_count for span in spans),
                    scheduled_new_reqs=scheduler_output.scheduled_new_reqs if index == 0 else [],
                    scheduled_cached_reqs=(
                        scheduler_output.scheduled_cached_reqs
                        if index == 0
                        else CachedRequestData.make_empty()
                    ),
                    finished_req_ids=scheduler_output.finished_req_ids if index == 0 else set(),
                    preempted_req_ids=scheduler_output.preempted_req_ids if index == 0 else None,
                    new_block_ids_to_zero=(
                        scheduler_output.new_block_ids_to_zero if index == 0 else None
                    ),
                    kv_cache_block_copies=(
                        scheduler_output.kv_cache_block_copies if index == 0 else None
                    ),
                )
            step = LoopExecution(
                op, tuple(spans), self._loop_states, self._draft_states, self._loop_graphs
            )
            step.context_limit = getattr(self, "max_model_len", None)
            step.merged_core, step.compact_core = group.merged, group.compact
            step.model_payload = group.payload
            context = loop_execution.set(step)
            try:
                result = self._submit_forward(group_output, *args, **kwargs)
            finally:
                loop_execution.reset(context)
            if result is not None:
                return result
            resolve_samples = (
                getattr(step.model_payload, "resolve_samples", None) if core_samples else None
            )
            if manual_coda or (
                core_samples
                and (
                    resolve_samples is not None
                    or any(span.last_core for span in spans)
                    or step.exit_depths
                )
            ):
                context = loop_execution.set(step)
                try:
                    result = super().sample_tokens(None)
                finally:
                    loop_execution.reset(context)
                if isinstance(result, AsyncModelRunnerOutput):
                    result = result.get_output()
                if resolve_samples is not None:
                    resolve_samples(step, result)
                if manual_coda:
                    drafts.update(step.draft_tokens)
                if result is not None:
                    sampled.update(
                        (request_id, ids)
                        for request_id, ids in zip(result.req_ids, result.sampled_token_ids)
                        if request_id not in step.draft_tokens
                    )
                    if result.logprobs is not None:
                        for row, (request_id, ids) in enumerate(
                            zip(result.req_ids, result.sampled_token_ids)
                        ):
                            if ids:
                                logprobs[request_id] = result.logprobs.slice_request(row, len(ids))
                exits.update(step.exit_depths)
                if self._trace_steps:
                    for span in spans:
                        if span.request_id in step.exit_depths:
                            logger.info(
                                "rlt exited depth=%d span=%s",
                                step.exit_depths[span.request_id],
                                span,
                            )
            elif op is LoopOp.CORE or op is LoopOp.PRELUDE:
                self.execute_model_state = None

        if op is not LoopOp.CODA or manual_coda:
            req_ids = list(scheduler_output.num_scheduled_tokens)
            self._loop_completion = LoopModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[sampled.get(request_id, []) for request_id in req_ids],
                exit_depths=(
                    tuple(exits.get(span.request_id) for span in scheduler_output.spans)
                    if exits
                    else ()
                ),
                draft_tokens=drafts or None,
                logprobs_by_request=logprobs,
            )
        return None

    def sample_tokens(self, grammar_output):
        if self._loop_completion is None:
            return super().sample_tokens(grammar_output)
        result, self._loop_completion = self._loop_completion, None
        return result

    def sample(self, hidden_states, input_batch, grammar_output):
        output, num_sampled, num_rejected = super().sample(
            hidden_states, input_batch, grammar_output
        )
        step = loop_execution.get()
        if (
            step is not None
            and step.op is LoopOp.CODA
            and any(span.draft_coda for span in step.ordered)
        ):
            rows = [i for i, span in enumerate(step.ordered) if span.draft_coda]
            row_ids = torch.as_tensor(rows, device=num_sampled.device)
            step.draft_tokens.update(
                zip(
                    (step.ordered[i].request_id for i in rows),
                    output.sampled_token_ids[row_ids, 0].tolist(),
                )
            )
            step.uncommitted_row_ids = row_ids
            num_sampled = num_sampled.clone()
            num_sampled.index_fill_(0, row_ids, 0)
        elif (
            step is not None
            and step.op is LoopOp.CORE
            and getattr(self.model, "rlt_core_samples", False)
        ):
            if getattr(step.model_payload, "samples_all", False):
                return output, num_sampled, num_rejected
            mask = getattr(step.model_payload, "sample_mask", None)
            if mask is not None:
                return output, num_sampled.masked_fill(~mask, 0), num_rejected
            # MRv2 advances computed positions by query length even for zero
            # sampled tokens. Exclude unfinished CORE rows from both receipts
            # and device-side position, token-history and penalty updates.
            continuing = [
                i
                for i, span in enumerate(step.ordered)
                if not span.last_core and span.request_id not in step.exit_depths
            ]
            if continuing:
                step.uncommitted_row_ids = torch.tensor(continuing, device=num_sampled.device)
                num_sampled = num_sampled.index_fill(0, step.uncommitted_row_ids, 0)
        return output, num_sampled, num_rejected

    def postprocess_sampled(
        self,
        idx_mapping,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc=None,
        draft_tokens=None,
    ):
        self._clear_prepared_batch()
        step = loop_execution.get()
        mask = getattr(step.model_payload, "sample_mask", None) if step is not None else None
        if mask is not None:
            idx_mapping = idx_mapping.masked_fill(~mask, -1)
        elif step is not None and step.uncommitted_row_ids is not None:
            idx_mapping = idx_mapping.clone()
            idx_mapping.index_fill_(0, step.uncommitted_row_ids, -1)
        return super().postprocess_sampled(
            idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            draft_tokens,
        )
