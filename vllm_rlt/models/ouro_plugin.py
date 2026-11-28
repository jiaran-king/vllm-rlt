"""Ouro's recurrent layer execution on vLLM's dense model components."""

from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl, TritonAttentionMetadata
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.models.base import ExecutionGroup
from vllm_rlt.worker.kv_updates import backfill_kv, mask_slot_mapping
from vllm_rlt.worker.loop_state import loop_execution, ordinary_capture_steps


@triton.jit
def _copy_exit_slots(
    Pointers,
    Slots,
    Rows,
    depth,
    layers: tl.constexpr,
    heads: tl.constexpr,
    block_size: tl.constexpr,
    width: tl.constexpr,
    block_stride: tl.constexpr,
    head_stride: tl.constexpr,
    token_stride: tl.constexpr,
    column_stride: tl.constexpr,
    select_rows: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    if select_rows:
        row = tl.load(Rows + row)
    slot = tl.load(Slots + row)
    if slot < 0:
        return
    layer = tl.program_id(1)
    target = depth + 1 + tl.program_id(2) // heads
    head = tl.program_id(2) % heads
    src = tl.load(Pointers + depth * layers + layer).to(tl.pointer_type(tl.uint16))
    dst = tl.load(Pointers + target * layers + layer).to(tl.pointer_type(tl.uint16))
    column = tl.arange(0, tile)
    offset = (
        (slot // block_size) * block_stride
        + head * head_stride
        + (slot % block_size) * token_stride
        + column * column_stride
    )
    kv = tl.load(src + offset, column < width, other=0)
    tl.store(dst + offset, kv, column < width)


class _OuroExitKV:
    """Copy the already-written BF16 KV slot to every skipped pass on the same stream."""

    def __init__(self, owners, layers):
        self.owners = owners
        self.layers = layers
        self.binding = None
        self.pointers = None

    def copy(self, depth, slots, rows, count):
        mapping = slots.get(self.owners[0].layer_name)
        if mapping is None or any(
            slots.get(owner.layer_name) is not mapping for owner in self.owners
        ):
            return False
        caches = tuple(owner.kv_cache for owner in self.owners)
        first = caches[0]
        binding = tuple(t.data_ptr() for t in caches), first.shape[1:], first.stride()
        if binding != self.binding:
            self.binding = binding
            self.pointers = None
            if first.ndim == 4 and all(
                t.dtype == torch.bfloat16
                and t.shape[1:] == first.shape[1:]
                and t.stride() == first.stride()
                for t in caches
            ):
                self.pointers = torch.tensor(binding[0], dtype=torch.int64, device=first.device)
        if self.pointers is None:
            return False
        heads, block_size, width = first.shape[1:]
        steps = len(caches) // self.layers - depth - 1
        select = len(rows) != count
        selected = torch.tensor(sorted(rows), device=mapping.device) if select else mapping
        _copy_exit_slots[(len(rows), self.layers, steps * heads)](
            self.pointers,
            mapping,
            selected,
            depth,
            self.layers,
            heads,
            block_size,
            width,
            *first.stride(),
            select,
            triton.next_power_of_2(width),
        )
        return True


class _OuroLayer(LlamaDecoderLayer):
    def __init__(self, vllm_config, prefix):
        super().__init__(vllm_config, prefix)
        config = vllm_config.model_config.hf_config
        options = LoopRuntimeConfig.from_additional_config(vllm_config.additional_config)
        if options.silu_and_mul:
            from vllm_rlt.ops.silu_and_mul import RltSiluAndMul

            self.mlp.act_fn = RltSiluAndMul()
        self.input_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm_2 = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        owner = self.self_attn.attn
        self.pass_caches = nn.ModuleList(
            Attention(
                owner.num_heads,
                owner.head_size,
                self.self_attn.scaling,
                num_kv_heads=owner.num_kv_heads,
                cache_config=vllm_config.cache_config,
                per_layer_sliding_window=owner.sliding_window,
                attn_backend=owner.get_attn_backend(),
                prefix=f"{owner.layer_name}.pass{depth}",
            )
            for depth in range(1, config.total_ut_steps)
        )

    @staticmethod
    def _linear(projection, hidden, prefill_sizes):
        if prefill_sizes:
            # A different GEMM row count can change BF16 rounding throughout
            # the recurrence, including the first greedy token after prefill.
            return torch.cat([projection(row)[0] for row in hidden.split(prefill_sizes)])
        return projection(hidden)[0]

    def _project(self, positions, hidden, prefill_sizes):
        attention = self.self_attn
        normalized = self.input_layernorm(hidden)
        qkv = self._linear(attention.qkv_proj, normalized, prefill_sizes)
        query, key, value = qkv.split(
            [attention.q_size, attention.kv_size, attention.kv_size], dim=-1
        )
        query, key = attention.rotary_emb(positions, query, key)
        return query, key, value

    def _finish(self, hidden, attention_output, prefill_sizes):
        projected = self._linear(self.self_attn.o_proj, attention_output, prefill_sizes)
        hidden = hidden + self.input_layernorm_2(projected)
        normalized = self.post_attention_layernorm(hidden)
        mlp = (
            torch.cat([self.mlp(row) for row in normalized.split(prefill_sizes)])
            if prefill_sizes
            else self.mlp(normalized)
        )
        return hidden + self.post_attention_layernorm_2(mlp)

    def _cache(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def forward(self, positions, hidden, depth, prefill_sizes=()):
        query, key, value = self._project(positions, hidden, prefill_sizes)
        hidden = self._finish(hidden, self._cache(depth)(query, key, value), prefill_sizes)
        return hidden, key, value


@dataclass(slots=True)
class _OuroState:
    hidden: torch.Tensor
    remaining: torch.Tensor | None = None


class _OuroModelState(DefaultModelState):
    @staticmethod
    def capture_recipes(runner, graphs, rows, depth, metadata):
        return ordinary_capture_steps(rows, depth, graphs, boundaries=False)

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._sm90 = device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)
        self._split_workspace = {}

    def _preserve_decode_reduction(self, metadata):
        # Triton uses split-KV at one request, but switches to its 2D reduction
        # above 128 / KV heads. Ouro's cumulative BF16 gate observes that change.
        for value in {id(v): v for v in metadata.values()}.values():
            if not isinstance(value, TritonAttentionMetadata) or value.max_query_len != 1:
                continue
            rows = value.seq_lens.numel()
            if rows <= value.seq_threshold_3D:
                continue
            value.seq_threshold_3D = rows
            for name in ("softmax_segm_output", "softmax_segm_max", "softmax_segm_expsum"):
                original = getattr(value, name)
                if rows > original.shape[0]:
                    # Keep the backend's segment/head layout and workspace ownership.
                    workspace = self._split_workspace.get(original)
                    if workspace is None:
                        workspace = self._split_workspace[original] = original.new_empty(
                            (self.max_num_reqs, *original.shape[1:])
                        )
                    setattr(value, name, workspace)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        step = loop_execution.get()
        batch = step.prepared_batch if step is not None else None
        reuse = (
            batch is not None
            and batch.inputs is input_batch
            and batch.attention is not None
            and batch.attention[0] is block_tables
            and batch.attention[1] is slot_mappings
            and not for_capture
            and not ubatch_idx
            and model_specific_attn_metadata is None
        )
        if reuse:
            if batch.metadata is not None:
                return batch.metadata
            # Whole-model capture is disabled in MRv2. Use the physical shape
            # selected by the per-depth graph when building padded decode metadata.
            cudagraph_mode = batch.descriptor.cg_mode
        metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
            model_specific_attn_metadata,
        )
        if self._sm90:
            self._preserve_decode_reduction(metadata)
        if reuse:
            batch.metadata = metadata
        return metadata


class LoopOuroForCausalLM(LlamaForCausalLM):
    rlt_loop_ops = True
    rlt_core_samples = True
    rlt_batch_core_by_depth = True
    rlt_graph_warmup = True

    @staticmethod
    def rlt_prefill_graph_rows(tokens, sizes, max_requests):
        # Also capture batches of the smallest requested prefill shape. Keep
        # one additional layout per bucket; other prompt lengths run directly.
        width = sizes[0]
        requests, tail = divmod(tokens, width)
        return (
            (width,) * requests if width > 1 and not tail and 1 < requests <= max_requests else ()
        )

    @staticmethod
    def execution_groups(runner, plan):
        # A physical attention pass has one depth and at most one span per
        # request. Prefill keeps its per-prompt dense reduction shape.
        groups = defaultdict(list)
        lanes = defaultdict(int)
        for span in plan.spans:
            key = span.depth, span.prefill, lanes[span.request_id]
            groups[key].append(span)
            lanes[span.request_id] += 1
        return [ExecutionGroup(tuple(spans)) for spans in groups.values()]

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
        self.model.early_exit_gate = nn.Linear(config.hidden_size, 1)
        owners = tuple(
            layer._cache(depth)
            for depth in range(config.total_ut_steps)
            for layer in self.model.layers
        )
        self._exit_kv = (
            _OuroExitKV(owners, len(self.model.layers))
            if all(isinstance(owner.impl, TritonAttentionImpl) for owner in owners)
            else None
        )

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
        depth = spans[0].depth
        sizes = [span.token_count for span in spans]
        real_tokens = sum(sizes)
        padding = positions.shape[0] - real_tokens
        prior = []
        if depth == 0:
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
        if graphs is None:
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
        remaining, exited = self._gate_exits(spans, live, sizes, prior)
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
                    step.exit_depths[span.request_id] = depth
                if can_skip and not span.prefill:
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

    def _gate_exits(self, spans, hidden, sizes, prior):
        checked = [i for i, span in enumerate(spans) if span.check_exit and not span.last_core]
        if not checked:
            return {}, set()
        if len(checked) == hidden.shape[0]:
            gate_input = hidden
        else:
            # Only decode spans carry a gate; prefill spans can have many tokens.
            rows = hidden.split(sizes)
            gate_input = torch.cat([rows[i] for i in checked])
        hazard = self.model.early_exit_gate(gate_input).float().sigmoid().view(-1)
        remaining = 1.0 - hazard
        if prior:
            remaining = torch.cat([prior[i].remaining for i in checked]) * remaining
        thresholds = [
            spans[i].exit_threshold if spans[i].depth + 1 >= spans[i].min_loops else 2.0
            for i in checked
        ]
        threshold = thresholds[0] if len(set(thresholds)) == 1 else remaining.new_tensor(thresholds)
        reached = (1.0 - remaining >= threshold).tolist()
        return dict(zip(checked, remaining.split(1), strict=True)), {
            i for i, exit_now in zip(checked, reached, strict=True) if exit_now
        }

    def _run_pass(self, positions, hidden, depth, *, capture_kv, prefill_sizes=()):
        kv = []
        for layer in self.model.layers:
            hidden, key, value = layer(positions, hidden, depth, prefill_sizes)
            if capture_kv:
                kv.append((key, value))
        return self.model.norm(hidden), kv
