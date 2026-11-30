"""Prepare Ouro attention metadata and capture per-pass graph variants."""

from dataclasses import replace

import torch
from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_rlt.config import loop_capture_sizes, loop_graph_mode
from vllm_rlt.core.loop import LoopOp
from vllm_rlt.models.ouro.decode import DecodeTokenBatch
from vllm_rlt.models.ouro.kv import _OuroDecodeKV, _OuroExitKV
from vllm_rlt.worker.loop_state import LoopExecution, loop_execution, ordinary_capture_steps


class _OuroModelState(DefaultModelState):
    @staticmethod
    def is_compact_variant(variant):
        return variant[0] in ("decode_by_row", "decode_token")

    def prepare_capture(self, runner, graphs):
        self.decode_kv = None
        model = runner.get_model()
        for layer in model.model.layers:
            layer.hopper_decode = False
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
                for layer in model.model.layers:
                    impl = layer.self_attn.attn.impl
                    layer.hopper_decode = model._batch_prompt_projections and (
                        impl.sliding_window == (-1, -1)
                        and impl.alibi_slopes is None
                        and not impl.logits_soft_cap
                        and impl.sinks is None
                        and impl.chunk_lookback < 0
                        and not impl.use_td
                        and layer.self_attn.attn.kv_cache.stride(-1) == 1
                    )
                self.decode_kv.sampler = runner.sampler
                if (
                    not self._conditional_capture_failed
                    and runner.vllm_config.max_concurrent_batches == 1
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
                        self.decode_kv.depths_cpu = torch.empty(
                            runner.max_num_reqs, dtype=torch.int32, pin_memory=True
                        )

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
            return
        step = LoopExecution(LoopOp.CORE, tuple(rows), {}, {}, graphs)
        step.ordered = step.spans
        step.model_payload = self.decode_kv
        yield step

    def capture_optional_graphs(self, runner, graphs, depth):
        if self.decode_kv is None or self.decode_kv.if_else is None:
            return
        if not graphs.capture_optional_decode(
            runner, depth, ("decode_token",), self._token_capture_recipes, max_width=32
        ):
            self._conditional_capture_failed = True
            self.decode_kv.if_else = self.decode_kv.depths_cpu = None

    def _token_capture_recipes(self, runner, graphs, rows, depth, metadata):
        token_rows = tuple(replace(row, exit_threshold=0.5, min_loops=depth - 1) for row in rows)
        step = LoopExecution(LoopOp.CORE, token_rows, {}, {}, graphs)
        step.ordered = token_rows
        step.model_payload = DecodeTokenBatch(self.decode_kv)
        yield step

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        model._exit_kv = _OuroExitKV.bind(vllm_config, model, device)
        self.batched_attention = model._exit_kv is not None
        if model._prefill_layouts:
            mode = loop_graph_mode(vllm_config.compilation_config)
            if (
                not self.batched_attention
                or mode is None
                or mode.mixed_mode() is not CUDAGraphMode.PIECEWISE
                or vllm_config.lora_config is not None
            ):
                raise ValueError(
                    "ouro_prefill_graph_layouts requires batched Ouro PIECEWISE prefill"
                )
            sizes, _ = loop_capture_sizes(vllm_config, mode)
            missing = model._prefill_layouts.keys() - set(sizes)
            if missing:
                raise ValueError(
                    f"Ouro prefill layout totals {sorted(missing)} need matching graph buckets"
                )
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
        if model._batch_prompt_projections:
            for layer in model.model.layers:
                projection = layer.mlp.down_proj
                layer.batch_prompt_down = (
                    projection.bias is None and projection.weight.is_contiguous()
                )
        # The per-op warmup bypasses MRv2's dummy LoRA mappings. Use eager
        # passes with live mappings on LoRA-enabled workers.
        model.rlt_graph_warmup = self.batched_attention and vllm_config.lora_config is None
        self._split_workspace = {}
        self.decode_kv = None
        self._conditional_capture_failed = False

    def persistent_metadata_buffers(self, attn_groups):
        # These are scratch outputs. All passes use the same worker stream, and
        # the split-KV kernel initializes the active segments before reduction.
        yield from self._split_workspace.values()
        for groups in attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                if isinstance(builder, TritonAttentionMetadataBuilder):
                    yield builder.softmax_segm_output
                    yield builder.softmax_segm_max
                    yield builder.softmax_segm_expsum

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
