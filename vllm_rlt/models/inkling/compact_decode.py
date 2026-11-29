"""Execute compact CORE layers and hand off live recurrent rows."""

from itertools import groupby
from operator import attrgetter

import numpy as np
import torch
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.models.inkling2.nvidia.ops.linear import linear
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_rlt.models.inkling.compact_blend import compact_blend
from vllm_rlt.models.inkling.compact_kv import gather_decode_state
from vllm_rlt.models.inkling.core_routes import balanced_cohort_floor
from vllm_rlt.models.inkling.hopper_recurrent import project_streams
from vllm_rlt.models.inkling.mixed_core import (
    _attention_metadata,
)
from vllm_rlt.models.inkling.mixed_core import (
    execute_compact_core as _eager_compact_core,
)
from vllm_rlt.models.inkling.piecewise import (
    _compact_attention,
    _compact_conv,
    _compact_conv_bindings,
    _compact_groups,
    _CompactMix,
)
from vllm_rlt.models.inkling.sm90_attention import cohort_floor
from vllm_rlt.models.inkling.state import _InklingState, execution


def _compact_layers(
    model, blocks, stack, inputs, bank, positions, tau, rows, bindings, kv=None, shallow_prefix=0
):
    """Run shared weights over the bucket. Attention resolves the live slices."""
    if kv is not None:
        kv.route(rows)
    else:
        mask = rows.bitwise_and(1).bool().view(1, -1, 1)
        mix = _CompactMix(stack[blocks], positions)
    for i in model.loop_core:
        layer = model.layers[i]
        partial = stack[blocks]
        messages = attn_res(
            bank[:1, shallow_prefix:],
            bank[1, shallow_prefix:],
            None,
            model.message_queries[i - model.loop_core.start],
            None,
            0.0,
            True,
        )
        norm = layer.attn_norm
        weights = norm.weight.expand(3, -1) if layer.is_local else norm.weight
        dests = inputs.expand(3, -1, -1)
        if kv is None:
            blended = layer.blend(slice(0, 3), dests, messages[:3], weights, norm.eps)
            attn_inputs = torch.where(mask, blended, dests.to(blended.dtype))
        else:
            attn_inputs = compact_blend(
                layer,
                slice(0, 3),
                dests,
                messages[:3],
                weights,
                norm.eps,
                rows,
                normalize=i != model.loop_core.start,
                shallow_prefix=shallow_prefix,
            )
        attn = layer.attn
        q, r, gate, sinks, k, v, k_taps, v_taps = project_streams(attn, attn_inputs)
        output = torch.zeros_like(gate, dtype=q.dtype)
        attention = _compact_attention if kv is None else type(attn)._attention
        attention(
            attn if kv is None else kv.attention[i],
            positions,
            q,
            r,
            gate,
            sinks,
            k,
            v,
            k_taps,
            v_taps,
            None if layer.is_local else tau,
            output,
        )
        projected = linear(output, attn.wo_ud.weight)
        first = i % model.block_size == 0
        blocks += first
        last = None if first else partial
        query = model.attn_res.mlp_queries[i]
        norm = layer.mlp_norm
        if kv is None:
            owner = layer.conv_states[0]
            binding = bindings[i - model.loop_core.start]
            attn_out = _compact_conv(layer.attn_sconv, owner, projected, positions, rows, binding)
            mixed = mix(attn_out, stack[:blocks], last, query, None)
            normalized = mix(attn_out, stack[:blocks], last, query, norm)
            blended = layer.blend(slice(3, 4), mixed, messages[3:], norm.weight, norm.eps)
            mlp_inputs = torch.where(mask, blended, normalized)
        else:
            owner = kv.attention[i].conv_states[0]
            attn_out = torch.empty_like(partial)
            mixed = layer.attn_sconv.conv_mix(
                projected, positions, attn_out, stack[:blocks], last, query, None, owner=owner
            )
            mlp_inputs = compact_blend(
                layer,
                slice(3, 4),
                mixed,
                messages[3:],
                norm.weight,
                norm.eps,
                rows,
                normalize=True,
                shallow_prefix=shallow_prefix,
            )
        mlp_out = layer.mlp(mlp_inputs[0])
        following = i + 1
        query = model.attn_res.attn_queries[following - 1]
        norm = model.layers[following].attn_norm
        final = following == model.loop_core.stop
        if kv is None:
            conv_out = _compact_conv(layer.mlp_sconv, owner, mlp_out, positions, rows, binding)
            # Match the native conv's BF16 rounding before FP32 residual accumulation.
            residual = attn_out.float() if first else partial.float() + attn_out.float()
            stack[blocks].copy_(residual + conv_out.float())
            normalized = mix(stack[blocks], stack[:blocks], None, query, norm)
            if final:
                return normalized
            raw = mix(stack[blocks], stack[:blocks], None, query, None)
            inputs = torch.where(mask, raw, normalized)
        else:
            raw = layer.mlp_sconv.conv_mix(
                mlp_out,
                positions,
                stack[blocks],
                stack[:blocks],
                None,
                query,
                norm if final else None,
                addend=attn_out,
                residual=last,
                owner=owner,
            )
            if final:
                return raw
            inputs = raw
    raise AssertionError("empty Inkling core")


def _full_compact_core(adapter, step, positions, tau):
    model = adapter.model
    kv = execution(step).compact_decode
    tokens = positions.numel()
    sources = [step.state[s.request_id].pop(s.token_start) for s in step.ordered]
    first = sources[0]
    blocks = first.num_blocks
    completed = blocks + sum(i % model.block_size == 0 for i in model.loop_core)
    queries = first.inputs.size(0)
    hidden = first.stack.size(2)
    # These per-request owners stay live until the gather has been enqueued
    # on the runner stream. The graph owns only the fixed-shape descriptor.
    descriptors = np.zeros((7, tokens), dtype=np.int64)
    descriptors[0].fill(-2)
    smallest = tokens
    row = 0
    for (depth, _), spans in groupby(step.ordered, attrgetter("depth", "last_core")):
        count = sum(1 for _ in spans)
        smallest = min(smallest, count)
        tag = 2 * (count * kv.plans.size(1) + depth)
        for state in sources[row : row + count]:
            bank = state.bank
            descriptors[:, row] = (
                tag + (bank is not None),
                state.stack.data_ptr(),
                state.stack.stride(0),
                state.inputs.data_ptr(),
                state.inputs.stride(0),
                bank.data_ptr() if bank is not None else 0,
                bank.stride(0) if bank is not None else 0,
            )
            row += 1
    floor = execution(step).compact_cohort_floor
    if floor is None:
        bound = balanced_cohort_floor(tokens, kv.plans.size(1))
        half = tokens // 2
        prefix = bound > 1 and len(sources) >= half and all(s.bank is None for s in sources[:half])
        floor = bound if prefix and smallest >= bound else 1
    shallow_prefix = tokens // 2 if floor > 1 else 0
    rows = async_tensor_h2d(descriptors, device=positions.device)
    stack = first.stack.new_empty((first.stack.size(0), tokens, hidden))

    def compute(stack, _inputs, _bank, positions, tau, rows):
        inputs = stack.new_empty((queries, tokens, hidden), dtype=torch.float32)
        bank = stack.new_empty((completed - blocks, tokens, hidden))
        gather_decode_state(rows, stack, inputs, bank, blocks + 1)
        # A continuing token restarts from its prelude, whose raw mix is the
        # same for all later passes. Compute it before overwriting the stack.
        restart = attn_res(
            stack[:blocks],
            stack[blocks],
            None,
            model.attn_res.attn_queries[model.loop_core.start - 1],
            None,
            0.0,
            True,
        )
        token = cohort_floor.set(floor)
        try:
            with _attention_metadata(kv.metadata(tokens)):
                output = _compact_layers(
                    model,
                    blocks,
                    stack,
                    inputs,
                    bank,
                    positions,
                    tau,
                    rows[0],
                    None,
                    kv,
                    shallow_prefix,
                )
        finally:
            cohort_floor.reset(token)
        return output, restart

    terminal, restart = step.graphs.run(
        ("compact_full", blocks, floor),
        step,
        compute,
        stack,
        None,
        None,
        positions,
        tau,
        rows,
        positions_index=3,
        stack_input_blocks=0,
        stack_output_blocks=completed + 1,
    )
    # The graph's return tensors are borrowed until its next replay. The
    # copied stack already owns the new message bank for every continuing row.
    if any(s.last_core for s in step.ordered):
        terminal = terminal.clone()
    if any(not s.last_core and state.bank is None for s, state in zip(step.ordered, sources)):
        restart = restart.clone()
    for i, (span, state) in enumerate(zip(step.ordered, sources, strict=True)):
        # Rejoining this cohort must consume its compact result. Its earlier
        # homogeneous frame still describes the preceding pass.
        state.frame = None
        if span.last_core:
            state.stack = stack[:, i : i + 1]
            state.num_blocks = completed
            state.inputs = terminal[:, i : i + 1]
            state.bank = None
        else:
            if state.bank is None:
                state.inputs = restart[:, i : i + 1]
            state.bank = stack[blocks + 1 : completed + 1, i : i + 1]
        step.state[span.request_id][span.token_start] = state
    return stack[completed]


def execute_compact_core(adapter, step, positions, tau):
    graphs = step.graphs
    if execution(step).compact_decode is not None:
        return _full_compact_core(adapter, step, positions, tau)
    if graphs is None or not graphs.can_run_compact(positions.numel()):
        return _eager_compact_core(adapter, step, positions, tau)

    groups, span_groups = [], []
    offset = 0
    for index, ((depth, terminal), spans) in enumerate(
        groupby(step.ordered, attrgetter("depth", "last_core"))
    ):
        metadata = execution(step).core_group_metadata[index]
        spans = tuple(spans)
        rows = slice(offset, offset + sum(s.token_count for s in spans))
        groups.append((depth, rows, metadata))
        span_groups.append((rows, spans, terminal))
        offset = rows.stop

    model = adapter.model
    bindings = _compact_conv_bindings(model, groups, positions.device)
    if bindings is None:
        return _eager_compact_core(adapter, step, positions, tau)
    states = [
        (
            _InklingState.concatenate([step.state[s.request_id].pop(s.token_start) for s in spans]),
            rows,
            spans,
            terminal,
        )
        for rows, spans, terminal in span_groups
    ]
    tokens = positions.numel()
    first = states[0][0]
    blocks = first.num_blocks
    completed = blocks + sum(i % model.block_size == 0 for i in model.loop_core)
    stack = first.stack.new_zeros((first.stack.size(0), tokens, first.stack.size(2)))
    inputs = first.inputs.new_zeros(
        (first.inputs.size(0), tokens, first.inputs.size(2)), dtype=torch.float32
    )
    bank = stack.new_zeros((completed - blocks, tokens, stack.size(2)))
    row_groups = np.full(tokens, -2, dtype=np.int32)
    for index, (state, rows, _, _) in enumerate(states):
        row_groups[rows] = 2 * index + (state.bank is not None)
        stack[: blocks + 1, rows].copy_(state.stack[: blocks + 1])
        inputs[:, rows].copy_(state.inputs)
        if state.bank is not None:
            bank[:, rows].copy_(state.bank)

    tags = async_tensor_h2d(row_groups, device=stack.device)

    def compute(stack, inputs, bank, positions, tau, tags, bindings):
        return _compact_layers(model, blocks, stack, inputs, bank, positions, tau, tags, bindings)

    handle = _compact_groups.set(groups)
    try:
        output = graphs.run(
            ("compact_core", blocks),
            step,
            compute,
            stack,
            inputs,
            bank,
            positions,
            tau,
            tags,
            bindings,
            positions_index=3,
            stack_input_blocks=blocks + 1,
            stack_output_blocks=completed + 1,
        )
    finally:
        _compact_groups.reset(handle)
    for state, rows, spans, terminal in states:
        state.stack = stack[:, rows]
        state.num_blocks = completed
        if terminal:
            # The graph output is borrowed until the next replay of this bucket.
            state.inputs = output[:, rows].clone()
            state.bank = None
        else:
            adapter._continue_core(state)
        state.store_rows(spans, step.state, copy=False)
    return stack[completed]
