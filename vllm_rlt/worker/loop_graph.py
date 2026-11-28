"""Capture one recurrent model operation with vLLM's CUDA graph wrappers."""

from bisect import bisect_left

import torch
from vllm.config.compilation import (
    CUDAGraphMode,
    decode_cudagraph_capture_max_tokens,
    decode_cudagraph_capture_shapes,
)
from vllm.forward_context import BatchDescriptor, get_forward_context, set_forward_context
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

from vllm_rlt.core.loop import LoopLayout, LoopSpan
from vllm_rlt.models.base import LoopModelState
from vllm_rlt.worker.graph_staging import (
    _FullGraphMetadata,
    _graph_input_layout,
    _GraphEntry,
    _metadata_layout,
    _persistent_metadata_storage,
    _tensor_layout,
)
from vllm_rlt.worker.loop_state import loop_execution

logger = init_logger("vllm.rlt.loop_graph")


class LoopCudaGraphs:
    def __init__(self, config, mode):
        self.config = config
        self.mode = mode
        compilation = config.compilation_config
        scheduler = config.scheduler_config
        prefill_limit = min(
            scheduler.max_num_batched_tokens,
            scheduler.max_num_seqs * config.model_config.max_model_len,
        )
        prefill_sizes = sorted(set(compilation.prefill_cudagraph_capture_token_sizes or ()))
        self.prefill_sizes = tuple(
            size
            for size in prefill_sizes
            if mode.mixed_mode() is CUDAGraphMode.PIECEWISE and 0 < size <= prefill_limit
        )
        decode_limit = min(scheduler.max_num_seqs, scheduler.max_num_batched_tokens)
        if mode.decode_mode() is CUDAGraphMode.FULL:
            self.decode_sizes = tuple(
                requests
                for requests, _ in decode_cudagraph_capture_shapes(
                    compilation.decode_cudagraph_capture_request_sizes or (),
                    {1: decode_limit},
                    decode_cudagraph_capture_max_tokens(compilation),
                )
            )
        elif mode.decode_mode() is CUDAGraphMode.PIECEWISE:
            self.decode_sizes = tuple(size for size in prefill_sizes if 0 < size <= decode_limit)
        else:
            self.decode_sizes = ()
        self.sizes = frozenset(self.prefill_sizes + self.decode_sizes)
        self.compact_full_sizes: tuple[int, ...] = ()
        self.compact_sizes: tuple[int, ...] = ()
        self.entries = {}
        self.capture_stream = torch.cuda.Stream()
        self._capture_metadata: _FullGraphMetadata | None = None
        self._capture_piecewise = None
        self._capture_inputs = None
        self._capture_stacks = {}
        self.full_decode_sizes: tuple[int, ...] = ()
        self.piecewise_sizes: tuple[int, ...] = ()
        self.warming_up = False
        self.warmed_up = False

    def warmup(self, runner, layout: LoopLayout, *, profile_only=False):
        depth = layout.num_loops
        # The final CORE mix is always a coda handoff. Continuing requests
        # restart from their prelude, so one pass captures every legal exit.
        targets = (depth,)
        steps_per_decode = depth + int(layout.has_prelude) + int(layout.has_coda)
        self.warming_up = True
        full_decode = self.mode.decode_mode() is CUDAGraphMode.FULL
        captured_decode_sizes = []
        captured_piecewise_sizes = []
        state = runner.model_state
        widths = (
            state.compact_widths(self)
            if getattr(runner, "_compact_mixed_core", False) and layout.variable_depth
            else ()
        )
        self.compact_sizes = widths if self.mode.mixed_mode() is CUDAGraphMode.PIECEWISE else ()
        self.compact_full_sizes = (
            widths if full_decode and getattr(state, "compact_kv", None) is not None else ()
        )
        is_compact = getattr(state, "is_compact_variant", lambda variant: False)
        try:
            for tokens in reversed(self.decode_sizes):
                self._warm_shape(runner, tokens, tokens, False, targets)
                if full_decode:
                    captured = len(
                        {
                            key[1]
                            for key in self.entries
                            if key[0] is CUDAGraphMode.FULL
                            and key[2] == tokens
                            and not is_compact(key[1])
                        }
                    )
                    if captured == steps_per_decode:
                        captured_decode_sizes.append(tokens)
                    else:
                        logger.warning(
                            "RLT FULL batch %d captured %d/%d per-op graphs",
                            tokens,
                            captured,
                            steps_per_decode,
                        )
            for tokens in reversed(self.prefill_sizes):
                requests = cdiv(tokens, self.config.model_config.max_model_len)
                self._warm_shape(runner, requests, tokens, True, targets)
                variants = {
                    key[1]
                    for key in self.entries
                    if key[0] is CUDAGraphMode.PIECEWISE and key[2] == tokens
                }
                if sum(not is_compact(v) for v in variants) == steps_per_decode:
                    captured_piecewise_sizes.append(tokens)
                prefill_layout = getattr(
                    getattr(runner, "model", None), "rlt_prefill_graph_rows", None
                )
                if prefill_layout is not None:
                    rows = prefill_layout(
                        tokens, self.prefill_sizes, self.config.scheduler_config.max_num_seqs
                    )
                    if len(rows) > requests:
                        self._warm_shape(runner, len(rows), tokens, True, targets)
            self.compact_sizes = tuple(
                sorted(
                    {
                        key[2]
                        for key in self.entries
                        if key[0] is CUDAGraphMode.PIECEWISE and is_compact(key[1])
                    }
                )
            )
            self.compact_full_sizes = tuple(
                sorted(
                    {
                        key[2]
                        for key in self.entries
                        if key[0] is CUDAGraphMode.FULL and is_compact(key[1])
                    }
                )
            )
            logger.info(
                "RLT CUDA Graph %s complete: %d per-op graphs, "
                "FULL decode batches=%s with %d graphs per batch, "
                "PIECEWISE prefill capture sizes=%s, compact CORE sizes=%s, FULL compact decode=%s",
                "memory estimate capture" if profile_only else "startup warmup",
                len(self.entries),
                sorted(captured_decode_sizes),
                steps_per_decode,
                sorted(captured_piecewise_sizes),
                self.compact_sizes,
                self.compact_full_sizes,
            )
            self.warmed_up = not profile_only
            if self.warmed_up:
                self.full_decode_sizes = tuple(sorted(captured_decode_sizes))
                self.piecewise_sizes = tuple(sorted(captured_piecewise_sizes))
        finally:
            self.warming_up = False
            self._capture_stacks.clear()

    def can_run_compact(self, tokens):
        return tokens in self.compact_sizes

    def padded_compact_full_size(self, tokens):
        index = bisect_left(self.compact_full_sizes, tokens)
        return self.compact_full_sizes[index] if index < len(self.compact_full_sizes) else None

    def padded_compact_size(self, tokens):
        index = bisect_left(self.compact_sizes, tokens)
        return self.compact_sizes[index] if index < len(self.compact_sizes) else None

    def padded_decode_size(self, tokens):
        index = bisect_left(self.full_decode_sizes, tokens)
        if index >= len(self.full_decode_sizes):
            return None
        return self.full_decode_sizes[index]

    def padded_piecewise_size(self, tokens):
        index = bisect_left(self.piecewise_sizes, tokens)
        if index >= len(self.piecewise_sizes):
            return None
        return self.piecewise_sizes[index]

    def _warm_shape(self, runner, requests, tokens, prefill, targets):
        model = runner.get_model()
        mode = self.mode.mixed_mode() if prefill else self.mode.decode_mode()
        query_len, extra = divmod(tokens, requests)
        attn = prepare_inputs_to_capture(
            requests,
            tokens,
            runner.model_state,
            runner.input_buffers,
            runner.block_tables,
            runner.attn_groups,
            runner.kv_cache_config,
            full_cudagraph=mode is CUDAGraphMode.FULL,
            max_query_len=query_len + bool(extra),
            pcp_manager=runner.pcp_manager,
        )
        inputs = runner.input_buffers
        # Match MRv2 InputBatch.make_dummy's distribution, including the remainder.
        rows = [
            LoopSpan(str(index), 0, query_len + (index >= requests - extra), 0, prefill=prefill)
            for index in range(requests)
        ]
        state: LoopModelState = runner.model_state
        if isinstance(attn.attn_metadata, dict):
            storage = frozenset()
            if runner.pcp_manager is None and runner.dcp_size == 1 and runner.ubatch_runner is None:
                self._capture_inputs = inputs
                storage = _persistent_metadata_storage(runner)
            if mode is CUDAGraphMode.FULL:
                self._capture_metadata = _FullGraphMetadata(attn.attn_metadata, storage)
            elif stage := getattr(state, "stage_piecewise_metadata", None):
                self._capture_piecewise = stage(
                    attn.attn_metadata,
                    min(tokens, self.config.scheduler_config.max_num_seqs),
                    storage,
                )
        try:
            with set_forward_context(
                attn.attn_metadata,
                runner.vllm_config,
                num_tokens=tokens,
                slot_mapping=attn.slot_mappings,
                is_padding=inputs.is_padding[:tokens],
            ):
                for num_loops in targets:
                    for step in state.capture_recipes(
                        runner, self, rows, num_loops, attn.attn_metadata
                    ):
                        context = loop_execution.set(step)
                        try:
                            model(
                                input_ids=inputs.input_ids[:tokens],
                                positions=inputs.positions[:tokens],
                            )
                        finally:
                            loop_execution.reset(context)
        finally:
            self._capture_metadata = None
            self._capture_piecewise = None
            self._capture_inputs = None

    def run(
        self,
        variant,
        step,
        function,
        *inputs,
        stack_input_blocks,
        stack_output_blocks,
        positions_index,
    ):
        context = get_forward_context()
        metadata = context.attn_metadata
        prepared = step.prepared_batch
        uniform_decode = step.uniform_decode
        if uniform_decode is None:
            uniform_decode = all(
                not span.prefill and span.token_count == 1 for span in step.ordered
            )
        tokens = step.padded_tokens or (
            prepared.inputs.num_tokens
            if prepared is not None
            else sum(span.token_count for span in step.ordered)
        )
        mode = (
            self.mode.decode_mode()
            if uniform_decode and (not step.compact_core or step.compact_full)
            else self.mode.mixed_mode()
        )
        if mode is CUDAGraphMode.FULL and not uniform_decode:
            # FULL replay requires the captured uniform decode geometry.
            mode = CUDAGraphMode.NONE
        if tokens not in self.sizes or mode is CUDAGraphMode.NONE or not isinstance(metadata, dict):
            return function(*inputs)

        layout = None
        if mode is CUDAGraphMode.FULL and not step.compact_full:
            if prepared is not None and prepared.metadata is metadata:
                if prepared.metadata_layout is None:
                    prepared.metadata_layout = _metadata_layout(metadata)
                layout = prepared.metadata_layout
            else:
                layout = _metadata_layout(metadata)
        key = (
            mode,
            variant,
            tokens,
            tuple(_graph_input_layout(tensor) if tensor is not None else None for tensor in inputs),
            layout,
            _tensor_layout(context.is_padding) if context.is_padding is not None else None,
        )
        entry = self.entries.get(key)
        if entry is None and not self.warming_up:
            return function(*inputs)
        padding = context.is_padding
        is_new = entry is None
        if is_new:
            stack_layout = _tensor_layout(inputs[0])
            stack = self._capture_stacks.get(stack_layout)
            if stack is None:
                stack = self._capture_stacks[stack_layout] = torch.empty_like(inputs[0])
            entry = _GraphEntry(
                self.config,
                mode,
                function,
                inputs,
                None if step.compact_core else self._capture_metadata,
                None if step.compact_core else self._capture_piecewise,
                stack_input_blocks=stack_input_blocks,
                padding=padding,
                persistent_inputs=self._capture_inputs,
                shared_stack=stack,
                positions_index=positions_index,
            )
        if not entry.matches_borrowed_inputs(inputs, padding):
            return function(*inputs)
        staged_metadata = entry.stage_metadata(metadata)
        if staged_metadata is None:
            return function(*inputs)
        entry.stage_inputs(inputs)
        previous = context.cudagraph_runtime_mode, context.batch_descriptor
        if padding is not None and not entry.borrowed_padding:
            if entry.padding is None:
                entry.padding = padding.clone()
            else:
                entry.padding.copy_(padding)
        context.attn_metadata = staged_metadata
        context.is_padding = entry.padding
        context.batch_descriptor = BatchDescriptor(num_tokens=tokens)
        try:
            if is_new:
                context.cudagraph_runtime_mode = CUDAGraphMode.NONE
                entry.forward(*entry.inputs)
                entry.stage_inputs(inputs)
                context.cudagraph_runtime_mode = mode
                current = torch.cuda.current_stream()
                self.capture_stream.wait_stream(current)
                with torch.cuda.stream(self.capture_stream):
                    entry.forward(*entry.inputs)
                current.wait_stream(self.capture_stream)
                self.entries[key] = entry
                span = step.ordered[0]
                logger.debug(
                    "rlt captured %s %s for %d tokens (depth=%d, terminal=%s)",
                    mode.name,
                    step.op.value,
                    tokens,
                    span.depth,
                    span.last_core,
                )
            context.cudagraph_runtime_mode = mode
            output = entry.forward(*entry.inputs)
            if stack_output_blocks:
                if step.prepared_batch is not None:
                    # A batch change unpacks live state before another replay
                    # can overwrite this shared stack on the same stream.
                    step.graph_stack = entry.inputs[0]
                elif inputs[0] is not entry.inputs[0]:
                    inputs[0][:stack_output_blocks].copy_(entry.inputs[0][:stack_output_blocks])
            return output
        finally:
            context.attn_metadata = metadata
            context.is_padding = padding
            context.cudagraph_runtime_mode, context.batch_descriptor = previous
