"""Ouro model execution and adaptive exit receipts."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.llama import LlamaForCausalLM

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.models.base import ExecutionGroup
from vllm_rlt.models.ouro.layer import _OuroLayer
from vllm_rlt.models.ouro.metadata import _OuroModelState
from vllm_rlt.worker.kv_updates import backfill_kv, mask_slot_mapping
from vllm_rlt.worker.loop_state import loop_execution


@dataclass(slots=True)
class _OuroToken:
    hidden: torch.Tensor
    masses: torch.Tensor
    exit_depth: int


@dataclass(slots=True)
class _OuroState:
    hidden: torch.Tensor
    remaining: torch.Tensor | None = None
    token: _OuroToken | None = None


@dataclass(slots=True)
class _OuroGateReceipt:
    sample_mask: torch.Tensor

    def resolve_samples(self, step, output):
        # A gate-bearing decode span produces one token on exit. The native
        # sampler has already copied its mask-filtered counts to the host.
        sampled = dict(zip(output.req_ids, output.sampled_token_ids, strict=True))
        for span in step.ordered:
            if span.check_exit and not span.last_core and sampled[span.request_id]:
                step.exit_depths[span.request_id] = span.depth
                del step.state[span.request_id][span.token_start]


class LoopOuroForCausalLM(LlamaForCausalLM):
    """Use `ouro_prefill_graph_layouts` in additional_config for exact PIECEWISE splits.

    Each list gives per-request token counts for one configured prefill bucket.
    For example, [[2, 124]] captures that layout alongside the 126-token prompt.
    """

    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_graph_warmup = True

    def rlt_prefill_graph_rows(self, tokens, sizes, max_requests):
        if layout := self._prefill_layouts.get(tokens):
            return layout
        width = sizes[0]
        if self._prefill_layouts and sizes[-1] > width * max_requests:
            # Small tail buckets cannot tile the main prompt burst. Use the
            # smallest configured width that fits the largest bucket in one batch.
            width = next(
                (s for s in sizes if sizes[-1] % s == 0 and sizes[-1] // s <= max_requests),
                width,
            )
        requests, tail = divmod(tokens, width)
        return (
            (width,) * requests if width > 1 and not tail and 1 < requests <= max_requests else ()
        )

    @staticmethod
    def execution_groups(runner, plan):
        # A decode row can select its native pass inside the shared layer stack.
        # Prefill still needs one depth and each prompt's own dense reduction shape.
        if not runner.model_state.batched_attention:
            return [ExecutionGroup((span,)) for span in plan.spans]
        groups = defaultdict(list)
        lanes = defaultdict(int)
        route = runner.model_state.decode_kv
        for span in plan.spans:
            depth = None if route is not None and not span.prefill else span.depth
            key = (
                depth,
                span.prefill,
                span.prefill and span.token_count == 1,
                lanes[span.request_id],
            )
            groups[key].append(span)
            lanes[span.request_id] += 1
        result = []
        for spans in groups.values():
            mixed = any(s.depth != spans[0].depth for s in spans)
            graphs = runner._loop_graphs
            if mixed and graphs.padded_decode_size(len(spans)) not in graphs.compact_full_sizes:
                by_depth = defaultdict(list)
                for span in spans:
                    by_depth[span.depth].append(span)
                result.extend(ExecutionGroup(tuple(group)) for group in by_depth.values())
            else:
                payload = route if mixed else None
                first = spans[0]
                if (
                    len(spans) == 1
                    and first.check_exit
                    and not first.prefill
                    and route is not None
                    and route.if_else is not None
                    and first.request_id in runner.model_state.full_gate_requests
                    and not plan.scheduled_new_reqs
                    and graphs.padded_decode_size(1) == 1
                    and 1 in graphs.compact_full_sizes
                ):
                    if first.depth:
                        prior = runner._loop_states.get(first.request_id, {}).get(first.token_start)
                        if prior is not None and prior.token is not None:
                            payload = route
                    elif not first.last_core and len(runner.req_states.req_id_to_index) == 1:
                        payload = route
                result.append(ExecutionGroup(tuple(spans), merged=mixed, payload=payload))
        return result

    @staticmethod
    def get_model_state_cls():
        return _OuroModelState

    def __init__(self, *, vllm_config, prefix=""):
        config = vllm_config.model_config.hf_config
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        if options.silu_and_mul and vllm_config.quant_config is not None:
            raise ValueError("rlt_silu_and_mul requires an unquantized Ouro model")
        if getattr(config, "rope_parameters", None) is None:
            config.rope_parameters = {"rope_type": "default", "rope_theta": config.rope_theta}
        super().__init__(vllm_config=vllm_config, prefix=prefix, layer_type=_OuroLayer)
        self._prefill_layouts = {}
        for shape in (vllm_config.additional_config or {}).get("ouro_prefill_graph_layouts", ()):
            if not isinstance(shape, (list, tuple)) or not (
                1 < len(shape) <= vllm_config.scheduler_config.max_num_seqs
                and all(
                    type(n) is int and 0 < n <= vllm_config.model_config.max_model_len
                    for n in shape
                )
            ):
                raise ValueError(
                    "ouro_prefill_graph_layouts requires valid per-request token counts"
                )
            if 1 in shape and max(shape) > 1:
                raise ValueError("Ouro runs unit-query prefill tails in a separate attention group")
            total = sum(shape)
            if total in self._prefill_layouts:
                raise ValueError(f"multiple Ouro prefill layouts for {total} tokens")
            self._prefill_layouts[total] = tuple(shape)
        self.model.early_exit_gate = nn.Linear(config.hidden_size, 1)
        self._exit_kv = None
        self._batch_prompt_projections = False

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        step = loop_execution.get()
        if step is None:
            hidden = (
                self.model.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            )
            for depth in range(self.config.total_ut_steps):
                hidden, _ = self._run_pass(positions, hidden, depth, capture_kv=False)
            return hidden

        spans = step.ordered
        if len(spans) == 1 and step.model_payload is not None:
            if positions.numel() == 1:
                return self._singleton_token(step, input_ids, positions)
            step.model_payload = None
        depth = spans[0].depth
        sizes = [span.token_count for span in spans]
        real_tokens = sum(sizes)
        padding = positions.shape[0] - real_tokens
        prior = []
        route = step.model_payload
        if route is not None:
            embeds = (
                self.model.embed_input_ids(input_ids) if any(s.depth == 0 for s in spans) else None
            )
            prior = [
                step.state[s.request_id].pop(s.token_start) if s.depth else None for s in spans
            ]
            hidden = torch.cat(
                [p.hidden if p is not None else embeds[i : i + 1] for i, p in enumerate(prior)]
            )
            if padding:
                hidden = torch.nn.functional.pad(hidden, (0, 0, 0, padding))
        elif depth == 0:
            hidden = self.model.embed_input_ids(input_ids)
        else:
            prior = [step.state[span.request_id].pop(span.token_start) for span in spans]
            hidden = prior[0].hidden if len(prior) == 1 else torch.cat([s.hidden for s in prior])

            if padding:
                hidden = torch.nn.functional.pad(hidden, (0, 0, 0, padding))

        can_skip = depth + 1 < self.config.total_ut_steps
        capture_kv = can_skip and any(
            not span.prefill and (span.last_core or span.check_exit) for span in spans
        )
        prefill_sizes = tuple(sizes) if len(spans) > 1 and any(s.prefill for s in spans) else ()
        if padding and any(s.prefill for s in spans):
            width = sizes[0]
            if all(n == width for n in sizes) and padding % width == 0:
                prefill_sizes = (width,) * (positions.shape[0] // width)
            else:
                prefill_sizes = (*sizes, padding)
        graphs = step.graphs
        if route is not None:
            # A tagged row may finish here. Fixed full-depth rows never need a copy.
            steps = self.config.total_ut_steps
            tags = torch.tensor(
                [s.depth + steps * (s.last_core or s.check_exit) for s in spans] + [0] * padding
            ).to(hidden.device, non_blocking=True)
            hidden = graphs.run(
                ("decode_by_row",),
                step,
                lambda x, pos, d: route.run(self.model, x, pos, d),
                hidden,
                positions,
                tags,
                stack_input_blocks=hidden.shape[0],
                stack_output_blocks=0,
                positions_index=1,
            )
        elif graphs is None:
            hidden, kv = self._run_pass(
                positions, hidden, depth, capture_kv=capture_kv, prefill_sizes=prefill_sizes
            )
        else:
            # A decode graph returns K/V at every depth that can backfill. The
            # policy and active slots are resolved only after the graph returns.
            # PIECEWISE-only mode shares its small buckets between prefill and
            # decode. Both calls must have the same graph output signature.
            decode_kv = can_skip and (
                not spans[0].prefill
                or (
                    graphs.mode.decode_mode() is CUDAGraphMode.PIECEWISE
                    and positions.shape[0] in graphs.decode_sizes
                )
            )

            def recurrent_pass(x, pos):
                return self._run_pass(
                    pos, x, depth, capture_kv=decode_kv, prefill_sizes=prefill_sizes
                )

            hidden, kv = graphs.run(
                ("core", depth, decode_kv, prefill_sizes),
                step,
                recurrent_pass,
                hidden,
                positions,
                stack_input_blocks=hidden.shape[0],
                stack_output_blocks=0,
                positions_index=1,
            )

        live = hidden[:real_tokens]
        deferred = None
        if (
            route is not None
            and step.prepared_batch is not None
            and any(s.check_exit for s in spans)
        ):
            slots = step.prepared_batch.inputs.idx_mapping_np
            sampler = route.sampler
            if any(s.last_core for s in spans) or (
                not sampler.sampling_states.temperature.np[slots].any()
                and not sampler.needs_logits_processing[slots].any()
            ):
                deferred = step
        remaining, exited = self._gate_exits(spans, live, sizes, prior, deferred)
        # A later replay can overwrite the graph output while a different
        # cohort is still waiting for its next depth. Copy live state once.
        if graphs is not None and any(
            not s.last_core and i not in exited for i, s in enumerate(spans)
        ):
            live = live.clone()
        rows = live.split(sizes)
        backfill = set()
        for index, (span, row) in enumerate(zip(spans, rows, strict=True)):
            if span.last_core or index in exited:
                if span.check_exit:
                    step.exit_depths[span.request_id] = span.depth
                if (
                    route is None
                    and span.depth + 1 < self.config.total_ut_steps
                    and not span.prefill
                ):
                    backfill.add(index)
            else:
                step.state.setdefault(span.request_id, {})[span.token_start] = _OuroState(
                    row, remaining.get(index)
                )

        if backfill:
            ctx = get_forward_context()
            slots = ctx.slot_mapping
            if self._exit_kv is not None and all(n == 1 for n in sizes):
                if self._exit_kv.copy(depth, slots, backfill, len(spans)):
                    return hidden
            try:
                if len(backfill) != len(spans):
                    # A continuing row keeps the KV produced by its own later passes.
                    active = torch.tensor(
                        [i in backfill for i, size in enumerate(sizes) for _ in range(size)]
                        + [False] * padding,
                        device=hidden.device,
                    )
                    ctx.slot_mapping = mask_slot_mapping(slots, active)
                for layer, (key, value) in zip(self.model.layers, kv, strict=True):
                    for cache in layer.pass_caches[depth:]:
                        backfill_kv(cache, key, value)
            finally:
                ctx.slot_mapping = slots
        return hidden

    def _singleton_token(self, step, input_ids, positions):
        (span,) = step.ordered
        states = step.state.setdefault(span.request_id, {})
        if span.depth:
            token = states.pop(span.token_start).token
        else:
            hidden = self.model.embed_input_ids(input_ids)
            limits = torch.tensor([span.exit_threshold, span.min_loops], dtype=torch.float32).to(
                hidden.device, non_blocking=True
            )
            if_else = step.model_payload.if_else
            outputs, masses, cdf = step.graphs.run(
                ("singleton_token",),
                step,
                lambda x, pos, lim: self._run_gated_token(x, pos, lim, if_else),
                hidden,
                positions,
                limits,
                stack_input_blocks=1,
                stack_output_blocks=0,
                positions_index=1,
            )
            # Admission established a full-depth ceiling. Read the gate decisions
            # once and return each committed depth through its scheduler receipt.
            threshold = float(np.float32(span.exit_threshold))
            exit_depth = next(
                (
                    i
                    for i, p in enumerate(cdf.tolist())
                    if i + 1 >= span.min_loops and p >= threshold
                ),
                self.config.total_ut_steps - 1,
            )
            token = _OuroToken(outputs.clone(), masses.clone(), exit_depth)
        hidden = token.hidden[span.depth]
        if span.last_core or span.depth == token.exit_depth:
            step.exit_depths[span.request_id] = span.depth
            if span.depth + 1 < self.config.total_ut_steps:
                name = self.model.layers[0].self_attn.attn.layer_name
                step.model_payload.stage_exit_slots(
                    get_forward_context().slot_mapping[name], span.depth
                )
        else:
            # If the next plan batches this row with other requests, the ordinary
            # path consumes exactly this depth's hidden state and survival mass.
            states[span.token_start] = _OuroState(
                hidden, token.masses[span.depth : span.depth + 1], token
            )
        return hidden

    def _run_gated_token(self, hidden, positions, limits, if_else):
        outputs, masses = [], []
        mass = hidden.new_ones(1, dtype=torch.float32)
        steps = self.config.total_ut_steps
        for depth in range(steps):

            def advance(x, previous, depth=depth):
                x, _ = self._run_pass(positions, x, depth, capture_kv=False)
                if depth + 1 == steps:
                    # The CUDA conditional merges branch outputs in place.
                    return x, previous.clone()
                hazard = self.model.early_exit_gate(x).float().sigmoid().view(1)
                return x, previous * (1.0 - hazard)

            if depth == 0:
                hidden, mass = advance(hidden, mass)
            else:
                keep = (~(1.0 - mass >= limits[0]) | (depth < limits[1])).reshape(())
                if torch.cuda.is_current_stream_capturing():
                    hidden, mass = if_else(keep, advance, lambda x, p: (x, p), (hidden, mass))
                elif keep.item():
                    hidden, mass = advance(hidden, mass)
            outputs.append(hidden)
            if depth + 1 < steps:
                masses.append(mass)
        survival = torch.cat(masses)
        return torch.stack(outputs), survival, 1.0 - survival

    def _gate_exits(self, spans, hidden, sizes, prior, deferred=None):
        checked = [i for i, span in enumerate(spans) if span.check_exit and not span.last_core]
        if not checked:
            return {}, set()
        if deferred is not None and len(checked) != len(spans):
            indices = torch.tensor(checked).to(hidden.device, non_blocking=True)
            gate_input = hidden.index_select(0, indices)
        elif len(checked) == hidden.shape[0]:
            gate_input = hidden
        else:
            # Only decode spans carry a gate; prefill spans can have many tokens.
            rows = hidden.split(sizes)
            gate_input = torch.cat([rows[i] for i in checked])
        hazard = self.model.early_exit_gate(gate_input).float().sigmoid().view(-1)
        remaining = 1.0 - hazard
        if prior:
            previous = [prior[i].remaining if prior[i] is not None else None for i in checked]
            if any(p is not None for p in previous):
                one = remaining.new_ones(1) if any(p is None for p in previous) else None
                remaining = torch.cat([p if p is not None else one for p in previous]) * remaining
        thresholds = [
            spans[i].exit_threshold if spans[i].depth + 1 >= spans[i].min_loops else 2.0
            for i in checked
        ]
        threshold = thresholds[0] if len(set(thresholds)) == 1 else remaining.new_tensor(thresholds)
        reached = 1.0 - remaining >= threshold
        masses = dict(zip(checked, remaining.split(1), strict=True))
        if deferred is not None:
            mask = reached
            if len(checked) != len(spans):
                mask = torch.tensor([s.last_core for s in spans]).to(
                    hidden.device, non_blocking=True
                )
                mask.index_copy_(0, indices, reached)
            deferred.model_payload = _OuroGateReceipt(mask)
            return masses, set()
        return masses, {
            i for i, exit_now in zip(checked, reached.tolist(), strict=True) if exit_now
        }

    def _run_pass(self, positions, hidden, depth, *, capture_kv, prefill_sizes=()):
        kv = []
        projection_sizes = prefill_sizes
        # For 128-row prompts on H20-3e the 2048-input projections retain their
        # native BF16 reduction at these batch widths. The 5632-input down
        # projection uses split-K and must keep its per-prompt row count.
        if 1 < len(prefill_sizes) <= 32 and self._batch_prompt_projections:
            widths = []
            for full_prompt, consecutive in groupby(prefill_sizes, key=lambda n: n == 128):
                if full_prompt:
                    widths.append(sum(consecutive))
                else:
                    widths.extend(consecutive)
            projection_sizes = tuple(widths) if len(widths) > 1 else ()
        for layer in self.model.layers:
            hidden, key, value = layer(positions, hidden, depth, prefill_sizes, projection_sizes)
            if capture_kv:
                kv.append((key, value))
        return self.model.norm(hidden), kv
