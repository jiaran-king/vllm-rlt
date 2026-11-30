"""Finish a batch of decode tokens and deliver its depths with the sampler receipt."""

from dataclasses import dataclass

import torch
from vllm.forward_context import get_forward_context

from vllm_rlt.models.ouro.kv import _OuroDecodeKV


@dataclass(slots=True)
class DecodeTokenBatch:
    kv: _OuroDecodeKV
    depths_cpu: torch.Tensor | None = None
    samples_all = True

    def resolve_samples(self, step, output):
        # The sampler's host receipt follows the copy on the worker stream.
        if self.depths_cpu is not None:
            step.exit_depths.update(
                (s.request_id, d)
                for s, d in zip(step.ordered, self.depths_cpu.tolist(), strict=True)
            )

    def run(self, model, step, input_ids, positions):
        spans = step.ordered
        first = spans[0]
        steps = model.config.total_ut_steps
        gated = first.check_exit and first.min_loops < steps
        mass = None
        if first.depth:
            states = [step.state[s.request_id].pop(s.token_start) for s in spans]
            hidden = torch.cat([state.hidden for state in states])
            if gated:
                mass = torch.cat([state.remaining for state in states])
        else:
            hidden = model.model.embed_input_ids(input_ids)

        limits = None
        if gated:
            limits = torch.tensor([first.exit_threshold, first.min_loops], dtype=torch.float32).to(
                hidden.device, non_blocking=True
            )

        def one_pass(x, pos, depth):
            return model._run_pass(pos, x, depth, capture_kv=False)[0]

        if first.depth == 0 and gated:
            hidden, depths = step.graphs.run(
                ("decode_token",),
                step,
                lambda x, pos, lim: self._compute(model, x, pos, lim, 0, None, one_pass),
                hidden,
                positions,
                limits,
                stack_input_blocks=len(spans),
                stack_output_blocks=0,
                positions_index=1,
            )
        else:
            # Fixed tokens reuse the native single-pass graphs. A cohort that
            # joins ahead after prefill uses the same replays to finish its tail.
            def replay(x, pos, depth):
                kv = depth + 1 < steps
                out, _ = step.graphs.run(
                    ("core", depth, kv, ()),
                    step,
                    lambda h, p: model._run_pass(p, h, depth, capture_kv=kv),
                    x,
                    pos,
                    stack_input_blocks=len(spans),
                    stack_output_blocks=0,
                    positions_index=1,
                )
                return out

            hidden, depths = self._compute(
                model, hidden, positions, limits, first.depth, mass, replay
            )
        if gated:
            self.depths_cpu = self.kv.depths_cpu[: len(spans)]
            self.depths_cpu.copy_(depths, non_blocking=True)
        else:
            step.exit_depths.update((s.request_id, steps - 1) for s in spans)
        return hidden

    def _compute(self, model, hidden, positions, limits, start, mass, run_pass):
        steps = model.config.total_ut_steps
        if limits is None:
            for depth in range(start, steps):
                hidden = run_pass(hidden, positions, depth)
            return hidden, ()

        if mass is None:
            mass = hidden.new_ones(hidden.size(0), dtype=torch.float32)
        exits = hidden.new_full((hidden.size(0),), steps - 1, dtype=torch.int32)
        for depth in range(start, steps):

            def advance(x, remaining, depths, depth=depth):
                value = run_pass(x, positions, depth)
                active = depths == steps - 1
                if depth != start:
                    result = torch.where(active[:, None], value, x)
                elif start > 0 and depth + 1 < steps:
                    # A later per-pass replay can reuse this graph's output
                    # storage before the exit mask reads it.
                    result = value.clone()
                else:
                    result = value
                if depth + 1 == steps:
                    return result, remaining.clone(), depths.clone()
                hazard = model.model.early_exit_gate(value).float().sigmoid().view(-1)
                remaining = remaining * (1.0 - hazard)
                reached = active & (depth + 1 >= limits[1]) & (1.0 - remaining >= limits[0])
                return result, remaining, torch.where(reached, depth, depths)

            if depth == start or start > 0:
                hidden, mass, exits = advance(hidden, mass, exits)
            else:
                active = (exits == steps - 1).any()
                if torch.cuda.is_current_stream_capturing():
                    hidden, mass, exits = self.kv.if_else(
                        active, advance, lambda x, p, d: (x, p, d), (hidden, mass, exits)
                    )
                else:
                    # Eager warmup initializes every branch. An eager fallback
                    # uses the same exit masks without per-pass host reads.
                    hidden, mass, exits = advance(hidden, mass, exits)
        # Later passes may have overwritten the native slot of a finished row.
        # Restore skipped depths only after the last speculative write.
        name = model.model.layers[0].self_attn.attn.layer_name
        self.kv.stage_exit_slots(get_forward_context().slot_mapping[name], 0, exits + steps)
        return hidden, exits
