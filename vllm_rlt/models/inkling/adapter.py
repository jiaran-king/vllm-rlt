"""Execute the registered Inkling PRELUDE, CORE and CODA operations."""

from collections import defaultdict
from contextvars import ContextVar
from types import MethodType

import numpy as np
import torch
from vllm import envs
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.models.inkling2.nvidia.loop import Inkling2LoopForConditionalGeneration
from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
from vllm.models.inkling2.nvidia.sconv import conv_metadata
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.core.loop import LoopOp, LoopSpan
from vllm_rlt.models.base import ExecutionGroup
from vllm_rlt.models.inkling.core_routes import prepare_routes
from vllm_rlt.models.inkling.graphs import compact_core_forward
from vllm_rlt.models.inkling.metadata import LoopInklingModelState
from vllm_rlt.models.inkling.state import (
    InklingExecution,
    InklingStateHandoff,
    _InklingBatchState,
    _InklingState,
    execution,
)
from vllm_rlt.worker.loop_state import LoopExecution, loop_execution

_coda_tail_padding = ContextVar("rlt_coda_tail_padding", default=None)


def _bind_uniform_decode_plan(layer):
    native = layer._plan_decode

    def plan(self, metadata, tokens):
        requests, decode_tokens, splits = native(metadata, tokens)
        step = loop_execution.get()
        warming_full = (
            step is not None
            and step.graphs is not None
            and step.graphs.warming_up
            and not any(span.prefill for span in step.ordered)
        )
        if (
            step is not None
            and splits
            and requests
            and decode_tokens == tokens
            and metadata.max_query_len == 1
            and (warming_full or get_forward_context().cudagraph_runtime_mode is CUDAGraphMode.FULL)
        ):
            work_per_split = requests * self.num_kv_heads
            splits = min(splits, cdiv(2 * num_compute_units(), work_per_split))
        return requests, decode_tokens, splits

    if not layer.is_local:
        layer._plan_decode = MethodType(plan, layer)


class LoopInklingForConditionalGeneration(
    InklingStateHandoff, Inkling2LoopForConditionalGeneration
):
    rlt_loop_ops = True
    rlt_graph_warmup = True

    @staticmethod
    def execution_groups(runner, plan):
        op = plan.op
        groups: dict[tuple[int, bool, bool] | int, list[LoopSpan]] = defaultdict(list)
        request_lanes: dict[str, int] = defaultdict(int)
        contains_prefill = any(span.prefill for span in plan.spans)
        compact_core = (
            op is LoopOp.CORE
            and runner._compact_mixed_core
            and runner.fast_prefill is None
            and not plan.scheduled_spec_decode_tokens
            and runner._can_reuse_inputs(plan.spans)
            and len({span.request_id for span in plan.spans}) == len(plan.spans)
            and len({span.depth for span in plan.spans}) > 1
            and compact_core_forward() is not None
        )
        pack_core = runner._mixed_core or (runner._packed_prefill and contains_prefill)
        if op is LoopOp.CORE and runner.vllm_config.kv_transfer_config is None:
            # Build real request and attention metadata per variant through MRv2.
            pack_core = False
        ordinary_core = (
            (runner._merge_decode_core or runner._merge_prefill_core or runner._decode_state_slots)
            and runner.parallel_config.tensor_parallel_size == 1
            and runner.vllm_config.kv_transfer_config is None
            and runner.vllm_config.lora_config is None
            and runner._can_reuse_inputs(plan.spans)
        )
        ordinary_decode = (
            ordinary_core
            and not contains_prefill
            and all(span.token_count == 1 for span in plan.spans)
        )
        merge_core = op is LoopOp.CORE and (
            (runner._merge_decode_core and ordinary_decode)
            or (runner._merge_prefill_core and ordinary_core and contains_prefill)
        )
        for span in plan.spans:
            if compact_core:
                key = 0
            elif op is LoopOp.CORE and not pack_core:
                key = span.depth, span.last_core and not merge_core, span.propose_draft
            elif op is LoopOp.CORE and span.prefill and runner._packed_prefill:
                key = 0
            else:
                key = request_lanes[span.request_id]
                request_lanes[span.request_id] += 1
            groups[key].append(span)

        result = []
        for spans in groups.values():
            payload = InklingExecution(
                coda_tail_moe=op is LoopOp.CODA and runner.model_state.coda_tail_enabled(runner)
            )
            merged = (
                not compact_core
                and merge_core
                and any(span.last_core != spans[0].last_core for span in spans[1:])
            )
            if ordinary_decode and runner._decode_state_slots:
                payload.decode_slot_capacity = runner.max_num_reqs
            result.append(ExecutionGroup(tuple(spans), merged, compact_core, payload))
        return result

    @staticmethod
    def get_model_state_cls():
        return LoopInklingModelState

    def initialize_loop_kernels(self):
        if getattr(self, "_rlt_kernel_plans_ready", False):
            return
        if use_sm100_kernels():
            for layer in self.model.layers:
                _bind_uniform_decode_plan(layer.attn)
        elif current_platform.is_device_capability_family(90) and not envs.VLLM_BATCH_INVARIANT:
            try:
                from vllm_rlt.models.inkling.hopper_logits import bind_logits_softcap
                from vllm_rlt.models.inkling.hopper_moe import bind_hopper_moe
                from vllm_rlt.models.inkling.hopper_recurrent import bind_recurrent_kernels
                from vllm_rlt.models.inkling.hopper_tuning import tune_humming_experts
            except ImportError:
                self._rlt_kernel_plans_ready = True
                return
            h20 = num_compute_units() == 78
            for layer in self.model.layers:
                if tune_humming_experts(layer.mlp.experts, h20=h20):
                    bind_hopper_moe(layer.mlp)
            if h20:
                bind_logits_softcap(self.logits_processor)
                for i in self.model.loop_core:
                    bind_recurrent_kernels(self.model.layers[i])
                from vllm_rlt.models.inkling.hopper_bank import bind_banked_core

                bind_banked_core(self)
        self._rlt_kernel_plans_ready = True

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs
    ):
        step = loop_execution.get()
        if step is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        self.initialize_loop_kernels()
        if step.op is LoopOp.PRELUDE and inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        return self._forward_step(step, positions, inputs_embeds)

    def _forward_step(self, step: LoopExecution, positions, inputs_embeds):
        model = self.model
        core = model.loop_core
        # Within the scaling floor the native formula yields exactly 1.
        # The prologue already has an unscaled branch with the same rounding.
        floor = model.config.log_scaling_n_floor
        identity_scale = (
            step.context_limit is not None
            and floor is not None
            and floor > 0
            and floor & (floor - 1) == 0
            and step.context_limit <= floor
        )
        tau = None if identity_scale else model._log_scaling_tau(positions)
        if step.compact_core:
            return compact_core_forward()(self, step, positions, tau)
        if (
            step.op is LoopOp.CORE
            and not step.merged_core
            and len({(span.depth, span.last_core, span.propose_draft) for span in step.ordered}) > 1
        ):
            from vllm_rlt.models.inkling.mixed_core import execute_mixed_core

            return execute_mixed_core(self, step, positions, tau)
        plan = [(False, False)] * 2
        workspace = model.allreduce_workspace
        if workspace is not None and conv_metadata(model.layers[0].conv_state) is not None:
            plan = workspace.plan(positions.numel())

        prepared = step.prepared_batch
        if step.op is LoopOp.PRELUDE:
            if prepared is not None:
                prepared.unpack_state()
            stack = inputs_embeds.new_empty((model._max_loop_blocks() + 1, *inputs_embeds.shape))
            stack[0].copy_(inputs_embeds)
            blocks, inputs = self._execute_layers(
                step,
                range(core.start),
                0,
                stack,
                0,
                None,
                None,
                core.start,
                0,
                positions,
                tau,
                plan,
            )
            if step.graph_stack is not None:
                stack = step.graph_stack
            state = _InklingState(
                stack,
                stack[blocks].clone(),
                inputs,
                None,
                blocks,
                blocks,
                uses_graph_stack=step.graph_stack is not None,
            )
        else:
            pending = prepared.packed_state if prepared is not None else None
            if pending is not None:
                assert isinstance(pending, _InklingBatchState)
                assert prepared is not None
                prepared.packed_state = None
                state = pending.state
            else:
                state = self._take_state(step)
            if step.op is LoopOp.CODA:
                _, inputs = self._execute_layers(
                    step,
                    range(core.stop, len(model.layers)),
                    0,
                    state.stack,
                    state.num_blocks,
                    state.inputs,
                    None,
                    len(model.layers),
                    0,
                    positions,
                    tau,
                    plan,
                )
                return inputs[0]

            depth = step.ordered[0].depth
            final = step.ordered[0].last_core
            proposal = step.ordered[0].propose_draft
            conv = (
                conv_metadata(model.layers[core.start].conv_states[depth])
                if step.merged_core and not execution(step).decode_slot_capacity
                else None
            )
            if conv is not None:
                routes = prepare_routes(step.ordered, positions.device)
            else:
                routes = (
                    self._prepare_core_routes(step, positions.device) if step.merged_core else None
                )
            # Continuing rows discard the last mix and restart from the prelude.
            # The coda handoff is therefore valid for every terminal policy.
            blocks, inputs = self._execute_layers(
                step,
                core,
                depth,
                state.stack,
                state.num_blocks,
                state.inputs,
                state.bank,
                core.stop,
                0,
                positions,
                tau,
                plan,
            )
            if step.graph_stack is not None:
                state.stack = step.graph_stack
                state.uses_graph_stack = True
            if conv is not None:
                self._store_fused_core_routes(step, state, blocks, inputs, routes, conv.seq_idx)
                return state.stack[blocks]
            if routes is not None:
                self._store_merged_core(step, state, blocks, inputs, routes)
                return state.stack[blocks]
            prelude_dests = state.inputs if state.bank is not None else None
            state.num_blocks = blocks
            state.inputs = inputs
            if final:
                state.bank = None
            else:
                if proposal:
                    state.store_rows(step.ordered, step.draft_state)
                self._continue_core(state, prelude_dests, borrow_bank=step.graph_stack is not None)

        if prepared is None:
            state.store_rows(step.ordered, step.state)
        else:
            pool = self._decode_pool_for(step)
            if pool is None:
                prepared.packed_state = _InklingBatchState(
                    state, step.ordered, step.state, move_rows=True
                )
            else:
                prepared.packed_state = _InklingBatchState(
                    state,
                    step.ordered,
                    step.state,
                    pool,
                    tuple(row[1] for row in prepared.rows),
                    prepared.inputs.idx_mapping,
                )
        return state.stack[state.num_blocks]

    def _coda_mlp_padding(self, step, positions):
        if (
            not execution(step).coda_tail_moe
            or step.op is not LoopOp.CODA
            or positions.numel() < 256
            or not any(span.prefill for span in step.ordered)
        ):
            return None
        moe = self.model.layers[-1].mlp
        if not getattr(moe, "_rlt_tail_padding", False):
            forward = moe.forward

            def masked_mlp(*args, **kwargs):
                padding = _coda_tail_padding.get()
                if padding is None:
                    return forward(*args, **kwargs)
                context = get_forward_context()
                original = context.is_padding
                context.is_padding = padding
                try:
                    return forward(*args, **kwargs)
                finally:
                    context.is_padding = original

            moe.forward = masked_mlp
            moe._rlt_tail_padding = True

        # The last layer has already produced attention KV for every row.
        # Retain the short-conv window at each request's tail for sampling
        # and for the next chunk's causal convolution.
        width = self.model.layers[-1].mlp_sconv.conv_weight.shape[1]
        padding = np.ones(positions.numel(), dtype=np.bool_)
        start = 0
        for span in step.ordered:
            end = start + span.token_count
            padding[max(start, end - width) : end] = False
            start = end
        return async_tensor_h2d(padding, device=positions.device, dtype=torch.bool)

    def _execute_layers(
        self,
        step,
        layers,
        depth,
        stack,
        blocks,
        inputs,
        bank,
        next_layer,
        next_depth,
        positions,
        tau,
        plan,
    ):
        coda_padding = self._coda_mlp_padding(step, positions)

        def compute(stack, inputs, bank, positions, tau, coda_padding):
            _, output = self._run_layers(
                layers,
                depth,
                stack,
                blocks,
                inputs,
                bank,
                next_layer,
                next_depth,
                positions,
                tau,
                plan,
                coda_padding,
            )
            return output

        if step.graphs is None:
            return self._run_layers(
                layers,
                depth,
                stack,
                blocks,
                inputs,
                bank,
                next_layer,
                next_depth,
                positions,
                tau,
                plan,
                coda_padding,
            )
        variant = (
            step.op,
            layers.start,
            layers.stop,
            depth,
            blocks,
            next_layer,
            next_depth,
            tuple(plan),
        )
        completed = blocks + sum(i % self.model.block_size == 0 for i in layers)
        output = step.graphs.run(
            variant,
            step,
            compute,
            stack,
            inputs,
            bank,
            positions,
            tau,
            coda_padding,
            positions_index=3,
            stack_input_blocks=blocks + 1,
            stack_output_blocks=0 if step.op is LoopOp.CODA else completed + 1,
        )
        return completed, output

    def _run_layers(
        self,
        layers,
        depth,
        stack,
        blocks,
        inputs,
        bank,
        next_layer,
        next_depth,
        positions,
        tau,
        plan,
        coda_padding=None,
    ):
        model = self.model
        banked = getattr(self, "_rlt_banked_core", None)
        if banked is not None and bank is not None and layers == model.loop_core:
            result = banked(stack, blocks, inputs, bank, positions, tau, depth, plan)
            if result is not None:
                return result
        for layer in layers:
            following = layer + 1
            following_depth = depth
            if following == layers.stop:
                following, following_depth = next_layer, next_depth
            if following == len(model.layers):
                query, norm = model.attn_res.output_query, model.norm
            else:
                query = model.attn_res.attn_queries[following - 1]
                norm = None if following_depth else model.layers[following].attn_norm
            padding = (
                coda_padding if following == len(model.layers) and layer + 1 == following else None
            )
            token = _coda_tail_padding.set(padding) if padding is not None else None
            try:
                blocks, inputs = model._run_layer(
                    layer, depth, stack, blocks, inputs, bank, query, norm, positions, tau, plan
                )
            finally:
                if token is not None:
                    _coda_tail_padding.reset(token)
        return blocks, inputs
