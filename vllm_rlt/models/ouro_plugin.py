"""Ouro's recurrent layer execution on vLLM's dense model components."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import groupby

import numpy as np
import torch
from torch import nn
from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaDecoderLayer, LlamaForCausalLM
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl, TritonAttentionMetadata
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.config import LoopRuntimeConfig
from vllm_rlt.core.loop import LoopOp
from vllm_rlt.core.request import LoopRequestParams
from vllm_rlt.models.base import ExecutionGroup
from vllm_rlt.worker.kv_updates import backfill_kv, mask_slot_mapping
from vllm_rlt.worker.loop_state import LoopExecution, loop_execution, ordinary_capture_steps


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
    tagged_steps: tl.constexpr = 0,
):
    row = tl.program_id(0)
    if tagged_steps:
        tag = tl.load(Rows + row)
        if tag < tagged_steps:
            return
        depth = tag - tagged_steps
    elif select_rows:
        row = tl.load(Rows + row)
    slot = tl.load(Slots + row)
    if slot < 0:
        return
    layer = tl.program_id(1)
    target = depth + 1 + tl.program_id(2) // heads
    if tagged_steps and target >= tagged_steps:
        return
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

    @classmethod
    def bind(cls, config, model, device):
        if (
            config.parallel_config.world_size_across_dp != 1
            or config.model_config.dtype != torch.bfloat16
            or device.type != "cuda"
            or torch.cuda.get_device_capability(device) != (9, 0)
        ):
            return None
        layers = model.model.layers
        owners = tuple(
            layer._cache(depth) for depth in range(model.config.total_ut_steps) for layer in layers
        )
        if not all(
            isinstance(owner.impl, TritonAttentionImpl)
            and owner.kv_cache_torch_dtype == torch.bfloat16
            for owner in owners
        ):
            return None
        return cls(owners, len(layers))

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

    def _finish(self, hidden, attention_output, prefill_sizes, projection_sizes):
        projected = self._linear(self.self_attn.o_proj, attention_output, projection_sizes)
        hidden = hidden + self.input_layernorm_2(projected)
        normalized = self.post_attention_layernorm(hidden)
        if projection_sizes != prefill_sizes:
            up = self._linear(self.mlp.gate_up_proj, normalized, projection_sizes)
            mlp = self._linear(self.mlp.down_proj, self.mlp.act_fn(up), prefill_sizes)
        elif prefill_sizes:
            mlp = torch.cat([self.mlp(row) for row in normalized.split(prefill_sizes)])
        else:
            mlp = self.mlp(normalized)
        return hidden + self.post_attention_layernorm_2(mlp)

    def _cache(self, depth):
        return self.pass_caches[depth - 1] if depth else self.self_attn.attn

    def forward(self, positions, hidden, depth, prefill_sizes=(), projection_sizes=None):
        if projection_sizes is None:
            projection_sizes = prefill_sizes
        query, key, value = self._project(positions, hidden, projection_sizes)
        hidden = self._finish(
            hidden, self._cache(depth)(query, key, value), prefill_sizes, projection_sizes
        )
        return hidden, key, value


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


@dataclass(slots=True)
class _OuroDecodeKV:
    """Address each row's native recurrent cache using Triton's ordinary block table."""

    views: list[torch.Tensor]
    first_pages: torch.Tensor
    page_stride: int
    pointers: torch.Tensor
    sampler: object | None = None
    if_else: object | None = None

    @classmethod
    def bind(cls, layers):
        views, pointers = [], []
        layout = None
        for layer in layers:
            caches = [owner.kv_cache for owner in (layer.self_attn.attn, *layer.pass_caches)]
            first = caches[0]
            if first.ndim != 4 or first.dtype != torch.bfloat16:
                return None
            page = first[0].numel()
            base = min(c.storage_offset() for c in caches)
            offsets = [c.storage_offset() - base for c in caches]
            if first.stride(0) % page or any(offset % page for offset in offsets):
                return None
            if any(
                c.untyped_storage().data_ptr() != first.untyped_storage().data_ptr()
                or c.shape != first.shape
                or c.stride() != first.stride()
                or c.dtype != first.dtype
                for c in caches
            ):
                return None
            starts = tuple(offset // page for offset in offsets)
            stride = first.stride(0) // page
            geometry = starts, stride, first.shape[1:], first.stride()
            if layout is not None and layout != geometry:
                return None
            layout = geometry
            pointers.append([c.data_ptr() for c in caches])
            pages = max(starts) + (first.size(0) - 1) * stride + 1
            if pages > 2**31:
                return None
            views.append(
                first.as_strided((pages, *first.shape[1:]), (page, *first.stride()[1:]), base)
            )
        return cls(
            views,
            first.new_tensor(starts, dtype=torch.int32),
            stride,
            first.new_tensor(list(zip(*pointers, strict=True)), dtype=torch.int64),
        )

    def route_pages(self, block_table, slots, depths):
        block_size = self.views[0].size(2)
        base = self.first_pages[depths]
        table = block_table * self.page_stride + base[:, None]
        pages = (slots // block_size) * self.page_stride + base
        routed_slots = torch.where(slots >= 0, pages * block_size + slots % block_size, -1)
        return table, routed_slots

    def run(self, model, hidden, positions, tags):
        context = get_forward_context()
        name = model.layers[0].self_attn.attn.layer_name
        metadata = context.attn_metadata[name]
        slots = context.slot_mapping[name]
        steps = self.first_pages.numel()
        table, routed_slots = self.route_pages(metadata.block_table, slots, tags % steps)
        routed = replace(metadata, block_table=table)
        for layer, cache in zip(model.layers, self.views, strict=True):
            query, key, value = layer._project(positions, hidden, ())
            owner = layer.self_attn.attn
            q = query.view(-1, owner.num_heads, owner.head_size)
            k = key.view(-1, owner.num_kv_heads, owner.head_size)
            v = value.view(-1, owner.num_kv_heads, owner.head_size_v)
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            owner.impl.do_kv_cache_update(owner, k, v, cache, routed_slots)
            owner.impl.forward(owner, q, k, v, cache, routed, output=out)
            hidden = layer._finish(hidden, out.view_as(query), (), ())
        # A request cannot consume its next token before this CORE receipt. Stage
        # potential exits now. A continuing pass overwrites its own native slot
        # before reading attention, exactly as it would after a deferred copy.
        self.stage_exit_slots(slots, 0, tags)
        return model.norm(hidden)

    def stage_exit_slots(self, slots, depth, tags=None):
        view = self.views[0]
        heads, block_size, width = view.shape[1:]
        steps = self.first_pages.numel()
        rows = slots if tags is None else tags
        _copy_exit_slots[(rows.numel(), len(self.views), (steps - depth - 1) * heads)](
            self.pointers,
            slots,
            rows,
            depth,
            len(self.views),
            heads,
            block_size,
            width,
            self.page_stride * view.stride(0),
            *view.stride()[1:],
            False,
            triton.next_power_of_2(width),
            steps if tags is not None else 0,
        )


class _OuroModelState(DefaultModelState):
    @staticmethod
    def is_compact_variant(variant):
        return variant in (("decode_by_row",), ("singleton_token",))

    def prepare_capture(self, runner, graphs):
        self.decode_kv = None
        if self.batched_attention and graphs.mode.mixed_mode() is CUDAGraphMode.PIECEWISE:
            missing = runner.get_model()._prefill_layouts.keys() - set(graphs.prefill_sizes)
            if missing:
                raise ValueError(
                    f"Ouro prefill layout totals {sorted(missing)} need matching graph buckets"
                )
        if (
            self.batched_attention
            and graphs.mode.decode_mode() is CUDAGraphMode.FULL
            and runner._early_uva_release
            and runner.pcp_manager is None
            and runner.ubatch_runner is None
            and len(runner.kv_cache_config.kv_cache_groups) == 1
            and len(runner.attn_groups[0]) == 1
            and runner.sampler is not None
            and runner.get_model().config.total_ut_steps > 1
        ):
            self.decode_kv = _OuroDecodeKV.bind(runner.get_model().model.layers)
            if self.decode_kv is not None:
                self.decode_kv.sampler = runner.sampler
                if (
                    runner.vllm_config.max_concurrent_batches == 1
                    and torch.cuda.get_device_name(self.device) == "NVIDIA H20-3e"
                    and hasattr(torch.cuda.CUDAGraph, "begin_capture_to_if_node")
                ):
                    try:
                        from torch._higher_order_ops.cudagraph_conditional_nodes import if_else_node
                    except ImportError as exc:
                        if exc.name != "torch._higher_order_ops.cudagraph_conditional_nodes":
                            raise
                    else:
                        self.decode_kv.if_else = if_else_node

    def release_profile_capture(self):
        self.decode_kv = None
        self._split_workspace.clear()

    def capture_recipes(self, runner, graphs, rows, depth, metadata):
        if rows[0].prefill and len(rows) > 1:
            # PIECEWISE replays dense regions and runs attention against the live
            # query offsets. Its projection splits must match the serving batch.
            layout = runner.get_model()._prefill_layouts.get(sum(s.token_count for s in rows))
            if layout is not None and len(layout) == len(rows):
                rows = tuple(
                    replace(span, token_count=size) for span, size in zip(rows, layout, strict=True)
                )
        yield from ordinary_capture_steps(rows, depth, graphs, boundaries=False)
        if self.decode_kv is None or rows[0].prefill:
            return
        if len(rows) == 1:
            if self.decode_kv.if_else is None:
                return
            # Exercise every conditional body in the eager warmup. The real
            # request supplies both its threshold and minimum on each replay.
            rows = (replace(rows[0], exit_threshold=0.5, min_loops=depth),)
        step = LoopExecution(LoopOp.CORE, tuple(rows), {}, {}, graphs)
        step.ordered = step.spans
        step.model_payload = self.decode_kv
        yield step

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        model._exit_kv = _OuroExitKV.bind(vllm_config, model, device)
        self.batched_attention = model._exit_kv is not None
        model._batch_prompt_projections = (
            self.batched_attention
            and getattr(model.config, "hidden_size", None) == 2048
            and model.config.intermediate_size == 5632
            and model.config.num_attention_heads == model.config.num_key_value_heads == 16
            and getattr(model.config, "head_dim", None) == 128
            and vllm_config.quant_config is None
            and vllm_config.lora_config is None
            and not envs.VLLM_BATCH_INVARIANT
            and torch.cuda.get_device_name(device) == "NVIDIA H20-3e"
        )
        # Unqualified singleton requests use their native, unpadded attention geometry.
        model.rlt_graph_warmup = self.batched_attention
        self._split_workspace = {}
        self.decode_kv = None
        self.full_gate_requests = set()

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self.decode_kv is None or self.decode_kv.if_else is None:
            return
        sampling = new_req_data.sampling_params
        params = LoopRequestParams.from_extra_args(sampling.extra_args if sampling else None)
        steps = self.model.config.total_ut_steps
        if (
            params.exit_threshold is not None
            and 0.0 < params.exit_threshold < 1.0
            and (params.min_loops or 1) < steps
            and params.max_loops in (None, steps)
        ):
            self.full_gate_requests.add(new_req_data.req_id)

    def remove_request(self, req_id):
        self.full_gate_requests.discard(req_id)
        super().remove_request(req_id)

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
        if self.batched_attention:
            self._preserve_decode_reduction(metadata)
        if reuse:
            batch.metadata = metadata
        return metadata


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
