"""Resume Inkling's upstream layer loop at Prelude, CORE, and Coda boundaries."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from operator import attrgetter
from types import MethodType

import numpy as np
import torch
from vllm import envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
    sconv_seq_metadata,
)
from vllm.models.inkling2.nvidia.attention import (
    Inkling2AttentionMetadata,
    Inkling2AttentionMetadataBuilder,
)
from vllm.models.inkling2.nvidia.loop import Inkling2LoopForConditionalGeneration
from vllm.models.inkling2.nvidia.ops import use_sm100_kernels
from vllm.models.inkling2.nvidia.ops.attn_res import attn_res
from vllm.models.inkling2.nvidia.ops.linear import linear
from vllm.models.inkling2.nvidia.ops.sconv import _conv
from vllm.models.inkling2.nvidia.sconv import conv_metadata
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_rlt.core.loop import LoopLayout, LoopOp, LoopSpan
from vllm_rlt.models.inkling_compact_blend import compact_blend
from vllm_rlt.models.inkling_compact_decode import gather_decode_state
from vllm_rlt.models.inkling_core_routes import prepare_routes, route_live_rows
from vllm_rlt.models.inkling_hopper_recurrent import bind_recurrent_kernels, project_streams
from vllm_rlt.models.inkling_hopper_tuning import tune_humming_experts
from vllm_rlt.models.inkling_mixed_core import (
    _attention_metadata,
    execute_mixed_core,
)
from vllm_rlt.models.inkling_mixed_core import (
    execute_compact_core as _eager_compact_core,
)
from vllm_rlt.models.inkling_sm90_decode import balanced_cohort_floor, cohort_floor
from vllm_rlt.worker.loop_state import LoopExecution, loop_execution

_coda_tail_padding = ContextVar("rlt_coda_tail_padding", default=None)
_sconv_sequence_metadata = ContextVar("rlt_sconv_sequence_metadata", default=None)


def _share_sconv_sequence_metadata(builder):
    if type(builder) is not InklingSconvMetadataBuilder or getattr(
        builder, "_rlt_shared_sequence", False
    ):
        return
    native = builder.build

    def build(common_prefix_len, common_attn_metadata, fast_build=False):
        common = common_attn_metadata
        cache = _sconv_sequence_metadata.get()
        if cache is None:
            return native(common_prefix_len, common, fast_build)
        key = (id(common.query_start_loc), common.num_reqs, common.slot_mapping.shape[0])
        source = cache.get(key)
        if source is not None:
            return InklingSconvMetadata(
                block_table=common.block_table_tensor,
                slot_mapping=common.slot_mapping,
                seq_idx=source.seq_idx,
                query_start=source.query_start,
            )
        result = native(common_prefix_len, common, fast_build)
        cache[key] = result
        return result

    builder.build = build
    builder._rlt_shared_sequence = True


def _configure_metadata_builders(group):
    for builder in group.metadata_builders:
        if type(builder) is Inkling2AttentionMetadataBuilder:
            # Inkling's relative attention never reads FlashAttention's FA3
            # schedule. Its size can differ between FULL capture and replay.
            builder.aot_schedule = False
        else:
            _share_sconv_sequence_metadata(builder)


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


def _relative_geometry(offsets, seq_lens, query_lens_cpu, seq_lens_cpu, max_query, num_tokens):
    requests = len(query_lens_cpu)
    if max_query <= 1:
        decodes, decode_tokens = requests, num_tokens
    else:
        # MRv2 orders one-token queries before prefills within an Inkling group.
        prefill = np.flatnonzero(query_lens_cpu > 1)
        decodes = int(prefill[0]) if len(prefill) else requests
        decode_tokens = decodes if len(prefill) else num_tokens
    return dict(
        num_actual_tokens=num_tokens,
        max_query_len=max_query,
        query_start_loc=offsets,
        max_seq_len=int(seq_lens_cpu.max()),
        seq_lens=seq_lens,
        query_lens_cpu=query_lens_cpu,
        seq_lens_cpu=seq_lens_cpu,
        num_decode_reqs=decodes,
        num_prefill_reqs=requests - decodes,
        num_decode_tokens=decode_tokens,
        num_prefill_tokens=num_tokens - decode_tokens,
    )


def _bind_inkling_metadata(bindings, tables, slots, seq_idx, query_start, geometry):
    metadata = {}
    for index, names, is_conv in bindings:
        if is_conv:
            value = InklingSconvMetadata(tables[index], slots[index], seq_idx, query_start)
        else:
            value = Inkling2AttentionMetadata(
                block_table=tables[index], slot_mapping=slots[index], **geometry
            )
        metadata.update(dict.fromkeys(names, value))
    return metadata


class LoopInklingModelState(DefaultModelState):
    def bind_uniform_buffers(self, batch, inputs, tables):
        # OrdinaryInputBuilder and MRv2's gather write these same device buffers
        # on each submit. Retire cached views when the backing tables change.
        self._uniform_batch = batch
        owners = (inputs, tables.input_block_table_ptrs, tables.slot_mappings)
        previous = getattr(self, "_uniform_owners", ())
        if len(previous) != len(owners) or any(a is not b for a, b in zip(owners, previous)):
            self._uniform_owners = owners
            self._uniform_tables = tuple(tables.input_block_tables)
            self._decode_views = lru_cache(maxsize=4 * inputs.max_num_reqs)(self._make_decode_views)

    def _make_decode_views(self, depth, start, requests, real, width, num_tokens):
        inputs, _, mappings = self._uniform_owners
        req = slice(start, start + requests)
        token = slice(start, start + width)
        if depth is None:
            bindings = self._ordinary_bindings
            offsets = inputs.query_start_loc[: requests + 1]
            seq_idx = self._ordinary_conv.seq_idx_buffer[:width]
            query_start = self._ordinary_conv.query_start_buffer[:width]
        else:
            bindings = self._compact_layers[depth]
            offsets = self._compact_arange[: requests + 1]
            seq_idx = query_start = self._compact_arange[:width]
        query_lens = np.ones(requests, dtype=np.int32)
        query_lens[real:] = 0
        cpu_lens = np.zeros(requests, dtype=np.int32)
        geometry = _relative_geometry(
            offsets, inputs.seq_lens[req], query_lens, cpu_lens, 1, num_tokens
        )
        tables = {index: self._uniform_tables[index][req] for index, _, _ in bindings}
        slots = {index: mappings[index, token] for index, _, _ in bindings}
        metadata = _bind_inkling_metadata(bindings, tables, slots, seq_idx, query_start, geometry)
        relative = {id(v): v for v in metadata.values() if isinstance(v, Inkling2AttentionMetadata)}
        return metadata, cpu_lens, tuple(relative.values())

    def _uniform_metadata(self, depth, start, requests, real, width, num_tokens, upper):
        metadata, lengths, relative = self._decode_views(
            depth, start, requests, real, width, num_tokens
        )
        np.copyto(lengths, upper[start : start + requests])
        maximum = int(lengths.max())
        for value in relative:
            value.max_seq_len = maximum
        # FULL staging uses dictionary identity to recognize an unchanged batch.
        return metadata.copy() if depth is None else metadata

    def prepare_inputs(self, input_batch, req_states):
        model_inputs = super().prepare_inputs(input_batch, req_states)
        step = loop_execution.get()
        if step is not None and step.release_uva_inputs is not None:
            step.release_uva_inputs()
            step.release_uva_inputs = None
        return model_inputs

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
        if step is not None and step.compact_core:
            return self._prepare_compact_core(
                step, input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config
            )
        prepared = step.prepared_batch if step is not None else None
        if prepared is not None and step.padded_tokens is not None:
            cudagraph_mode = prepared.descriptor.cg_mode
        eligible = (
            prepared is not None
            and prepared.inputs is input_batch
            and prepared.descriptor.cg_mode is cudagraph_mode
            and prepared.attention is not None
            and prepared.attention[0] is block_tables
            and prepared.attention[1] is slot_mappings
            and not for_capture
            and not ubatch_idx
            and model_specific_attn_metadata is None
        )
        if eligible and prepared.metadata is not None:
            return prepared.metadata
        if prepared is not None:
            prepared.metadata = None
            prepared.metadata_layout = None

        if getattr(self, "_bound_attn_groups", None) is not attn_groups:
            for groups in attn_groups:
                for group in groups_with_metadata_builders(groups):
                    _configure_metadata_builders(group)
            self._bound_attn_groups = attn_groups
            if hasattr(self, "_decode_views"):
                self._decode_views.cache_clear()
            self._ordinary_bindings = []
            self._ordinary_conv = None
            self._uniform_sconv_shape = None
            for index, groups in enumerate(attn_groups):
                for group in groups_with_metadata_builders(groups):
                    builder = group.metadata_builders[0]
                    is_conv = type(builder) is InklingSconvMetadataBuilder
                    if is_conv and self._ordinary_conv is None:
                        self._ordinary_conv = builder
                    if not is_conv and type(builder) is not Inkling2AttentionMetadataBuilder:
                        self._ordinary_bindings = None
                        break
                    self._ordinary_bindings.append((index, group.layer_names, is_conv))
                if self._ordinary_bindings is None:
                    break

        if (
            eligible
            and self._ordinary_bindings
            and self._ordinary_conv is not None
            and self.vllm_config.parallel_config.world_size == 1
            and self.mm_prefix_ranges is None
            and input_batch.fast_prefill is None
        ):
            # Use the same persistent SConv buffers as capture. Only the KV views
            # differ across layers; relative attention shares one host/device plan.
            full = cudagraph_mode is CUDAGraphMode.FULL
            n = input_batch.num_reqs_after_padding if full else input_batch.num_reqs
            ntok = input_batch.num_tokens_after_padding if full else input_batch.num_tokens
            padded = slot_mappings.size(1)
            uniform = step.uniform_decode and getattr(self, "_uniform_batch", None) is input_batch
            if uniform:
                shape = (n, input_batch.num_tokens, padded)
                if shape != self._uniform_sconv_shape:
                    sconv_seq_metadata(
                        input_batch.query_start_loc,
                        n,
                        input_batch.num_tokens,
                        self._ordinary_conv.seq_idx_buffer,
                        self._ordinary_conv.query_start_buffer,
                        padded,
                    )
                self._uniform_sconv_shape = shape
                prepared.metadata = self._uniform_metadata(
                    None,
                    0,
                    n,
                    input_batch.num_reqs,
                    padded,
                    ntok,
                    input_batch.seq_lens_cpu_upper_bound.numpy(),
                )
                return prepared.metadata
            offsets = input_batch.query_start_loc[: n + 1]
            query_lens = (
                np.diff(input_batch.query_start_loc_np[: n + 1])
                if n > input_batch.num_reqs
                else input_batch.num_scheduled_tokens
            )
            max_query = input_batch.max_query_len or int(query_lens.max())
            idx = self._ordinary_conv.seq_idx_buffer[:padded]
            start = self._ordinary_conv.query_start_buffer[:padded]
            sconv_seq_metadata(offsets, n, input_batch.num_tokens, idx, start, padded)
            self._uniform_sconv_shape = None
            geometry = _relative_geometry(
                offsets,
                input_batch.seq_lens[:n],
                query_lens,
                input_batch.seq_lens_cpu_upper_bound.numpy()[:n],
                max_query,
                ntok,
            )
            metadata = _bind_inkling_metadata(
                self._ordinary_bindings, block_tables, slot_mappings.unbind(), idx, start, geometry
            )
            prepared.metadata = metadata
            return metadata

        # MRv2 already shares query geometry across KV groups. Compute the
        # short-conv row map once, keeping each group's own KV slots and table.
        self._uniform_sconv_shape = None
        sequence_cache = _sconv_sequence_metadata.set({} if ubatch_idx == 0 else None)
        try:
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
        finally:
            _sconv_sequence_metadata.reset(sequence_cache)
        if eligible:
            prepared.metadata = metadata
        return metadata

    def _prepare_compact_core(
        self, step, input_batch, block_tables, slot_mappings, attn_groups, kv_cache_config
    ):
        if step.compact_decode is not None:
            return step.compact_decode.metadata(step.padded_tokens)
        # A compact group only splits at whole requests. Sequence lengths and
        # physical cache tables are views of the original MRv2 batch.
        if not hasattr(self, "_compact_layers"):
            model = self.model.model
            self._compact_layers = []
            for depth in range(LoopLayout.from_model_config(self.model_config).num_loops):
                names = {
                    name
                    for i in model.loop_core
                    for name in (
                        model.layers[i].attn._pass_cache(depth)[0],
                        model.layers[i].conv_states[depth].prefix,
                    )
                }
                bindings = []
                for index, groups in enumerate(attn_groups):
                    for group in groups_with_metadata_builders(groups):
                        layers = tuple(name for name in group.layer_names if name in names)
                        if layers:
                            bindings.append(
                                (
                                    index,
                                    layers,
                                    isinstance(
                                        group.get_metadata_builder(), InklingSconvMetadataBuilder
                                    ),
                                )
                            )
                self._compact_layers.append(bindings)
            limit = self.vllm_config.scheduler_config.max_num_batched_tokens
            self._compact_arange = torch.arange(limit + 1, dtype=torch.int32, device=self.device)
            self._compact_seq_idx = torch.empty_like(self._compact_arange)
            self._compact_query_start = torch.empty_like(self._compact_arange)
            self._compact_offsets = torch.empty(
                2 * self.vllm_config.scheduler_config.max_num_seqs + 1,
                device=self.device,
                dtype=torch.int32,
            )

        req_start = 0
        group_metadata = []
        offsets = input_batch.query_start_loc_np
        seq_lens_cpu = input_batch.seq_lens_cpu_upper_bound.numpy()
        for group_index, ((depth, _), spans) in enumerate(
            groupby(step.ordered, attrgetter("depth", "last_core"))
        ):
            req_end = req_start + sum(1 for _ in spans)
            requests = slice(req_start, req_end)
            start, end = int(offsets[req_start]), int(offsets[req_end])
            tokens = slice(start, end)
            nreq, ntok = req_end - req_start, end - start
            if step.uniform_decode and getattr(self, "_uniform_batch", None) is input_batch:
                group_metadata.append(
                    self._uniform_metadata(depth, req_start, nreq, nreq, ntok, ntok, seq_lens_cpu)
                )
                req_start = req_end
                continue
            query_lens = input_batch.num_scheduled_tokens[requests]
            if nreq == ntok:
                query_offsets = self._compact_arange[: nreq + 1]
                seq_idx = query_start = self._compact_arange[:ntok]
                max_query = 1
            else:
                query_offsets = self._compact_offsets[
                    req_start + group_index : req_end + group_index + 1
                ]
                torch.sub(
                    input_batch.query_start_loc[req_start : req_end + 1], start, out=query_offsets
                )
                seq_idx = self._compact_seq_idx[tokens]
                query_start = self._compact_query_start[tokens]
                sconv_seq_metadata(query_offsets, nreq, ntok, seq_idx, query_start, ntok)
                max_query = int(query_lens.max())
            geometry = _relative_geometry(
                query_offsets,
                input_batch.seq_lens[requests],
                query_lens,
                seq_lens_cpu[requests],
                max_query,
                ntok,
            )
            # Select only groups used at this depth; the other KV groups need no views.
            selected = self._compact_layers[depth]
            tables = {index: block_tables[index][requests] for index, _, _ in selected}
            slots = {index: slot_mappings[index, tokens] for index, _, _ in selected}
            group_metadata.append(
                _bind_inkling_metadata(selected, tables, slots, seq_idx, query_start, geometry)
            )
            req_start = req_end
        step.core_group_metadata = tuple(group_metadata)
        return {}


@dataclass(slots=True)
class _InklingState:
    stack: torch.Tensor
    prelude: torch.Tensor
    inputs: torch.Tensor
    bank: torch.Tensor | None
    prelude_blocks: int
    num_blocks: int
    uses_graph_stack: bool = False
    frame: "_InklingState | None" = None
    frame_start: int = 0
    live_tokens: int | None = None

    def pad_rows(self, count):
        if count == 0:
            return
        self.stack = torch.nn.functional.pad(self.stack, (0, 0, 0, count))
        self.prelude = torch.nn.functional.pad(self.prelude, (0, 0, 0, count))
        self.inputs = torch.nn.functional.pad(self.inputs, (0, 0, 0, count))
        if self.bank is not None:
            self.bank = torch.nn.functional.pad(self.bank, (0, 0, 0, count))

    def rows(self, start, end, *, copy=True):
        stack = self.stack[:, start:end]
        prelude = self.prelude[start:end]
        inputs = self.inputs[:, start:end]
        bank = None if self.bank is None else self.bank[:, start:end]
        if copy:
            stack, prelude, inputs = stack.clone(), prelude.clone(), inputs.clone()
            bank = None if bank is None else bank.clone()
        return _InklingState(
            stack,
            prelude,
            inputs,
            bank,
            self.prelude_blocks,
            self.num_blocks,
        )

    def store_rows(self, spans, store, *, copy=True, keep_frame=False):
        start = 0
        for span in spans:
            end = start + span.token_count
            row = self.rows(start, end, copy=copy)
            if keep_frame:
                row.frame = self
                row.frame_start = start
            store.setdefault(span.request_id, {})[span.token_start] = row
            start = end
        if keep_frame:
            self.live_tokens = start

    def select_rows(self, indices):
        return _InklingState(
            self.stack.index_select(1, indices),
            self.prelude.index_select(0, indices),
            self.inputs.index_select(1, indices),
            None if self.bank is None else self.bank.index_select(1, indices),
            self.prelude_blocks,
            self.num_blocks,
        )

    @classmethod
    def concatenate(cls, states, padded_tokens=None, zero_storage=None):
        first = states[0]
        actual = sum(state.stack.shape[1] for state in states)
        tokens = actual if padded_tokens is None else padded_tokens
        padding = tokens - actual
        if len(states) == 1 and padding == 0:
            first.stack = first.stack.contiguous()
            first.inputs = first.inputs.contiguous()
            if first.bank is not None:
                first.bank = first.bank.contiguous()
            return first

        def join(tensors, dim, out=None):
            if padding:
                prototype = tensors[0]
                shape = list(prototype.shape)
                shape[dim] = padding
                size = prototype.numel() // prototype.shape[dim] * padding
                zeros = zero_storage.get(prototype.dtype)
                if zeros is None or zeros.numel() < size:
                    capacity = 1 << (size - 1).bit_length()
                    zeros = zero_storage[prototype.dtype] = prototype.new_zeros(capacity)
                tensors.append(zeros[:size].view(shape))
            return torch.cat(tensors, dim=dim, out=out)

        # The graph expects room for later blocks. Only the blocks produced by
        # the previous operation will be read by the next one.
        stack = first.stack.new_empty((first.stack.shape[0], tokens, first.stack.shape[2]))
        live = first.num_blocks + 1
        join([state.stack[:live] for state in states], 1, out=stack[:live])
        return cls(
            stack,
            join([state.prelude for state in states], 0),
            join([state.inputs for state in states], 1),
            None if first.bank is None else join([state.bank for state in states], 1),
            first.prelude_blocks,
            first.num_blocks,
        )


@dataclass(slots=True)
class _InklingStateSlot:
    state: _InklingState
    index: int


class _InklingDecodeStatePool:
    """Own decode rows at MRv2 request slots for each intermediate state layout."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.layouts = {}

    def store(self, source, spans, store, slots, indices):
        layout = (
            source.prelude_blocks,
            source.num_blocks,
            source.inputs.shape[0],
            source.inputs.dtype,
            None if source.bank is None else (source.bank.shape[0], source.bank.dtype),
        )
        entry = self.layouts.get(layout)
        if entry is None:
            target = _InklingState(
                source.stack.new_empty(
                    (source.stack.shape[0], self.capacity, source.stack.shape[2])
                ),
                source.prelude.new_empty((self.capacity, source.prelude.shape[1])),
                source.inputs.new_empty(
                    (source.inputs.shape[0], self.capacity, source.inputs.shape[2])
                ),
                None
                if source.bank is None
                else source.bank.new_empty(
                    (source.bank.shape[0], self.capacity, source.bank.shape[2])
                ),
                source.prelude_blocks,
                source.num_blocks,
            )
            entry = target, {}
            self.layouts[layout] = entry
        target, owners = entry
        for span, slot in zip(spans, slots, strict=True):
            key = (span.request_id, span.token_start)
            old = owners.get(slot)
            if old is not None and old != key:
                positions = store.get(old[0], {})
                existing = positions.get(old[1])
                if isinstance(existing, _InklingStateSlot) and existing.state is target:
                    # An older position can still be live with an async lookahead.
                    positions[old[1]] = target.rows(slot, slot + 1)
            owners[slot] = key
            store.setdefault(span.request_id, {})[span.token_start] = _InklingStateSlot(
                target, slot
            )
        count = len(spans)
        live = source.num_blocks + 1
        target.stack[:live].index_copy_(1, indices, source.stack[:live, :count])
        target.prelude.index_copy_(0, indices, source.prelude[:count])
        target.inputs.index_copy_(1, indices, source.inputs[:, :count])
        if target.bank is not None:
            target.bank.index_copy_(1, indices, source.bank[:, :count])


@dataclass(slots=True)
class _InklingBatchState:
    state: _InklingState
    spans: tuple[LoopSpan, ...]
    store: dict[str, dict[int, object]]
    pool: _InklingDecodeStatePool | None = None
    slots: tuple[int, ...] = ()
    indices: torch.Tensor | None = None
    move_rows: bool = False

    @torch.inference_mode()
    def unpack(self):
        # Use the physical order of the preceding op and exclude padding rows.
        if self.pool is None:
            if self.move_rows and self.state.uses_graph_stack:
                stack = torch.empty_like(self.state.stack)
                live = self.state.num_blocks + 1
                stack[:live].copy_(self.state.stack[:live])
                self.state.stack = stack
                self.state.inputs = self.state.inputs.clone()
                if self.state.bank is not None:
                    self.state.bank = self.state.bank.clone()
                self.state.uses_graph_stack = False
            self.state.store_rows(self.spans, self.store, copy=not self.move_rows)
        else:
            assert self.indices is not None
            self.pool.store(self.state, self.spans, self.store, self.slots, self.indices)


# The replay closures must look up this invocation's slices and KV metadata.
# Passing either through the break decorator would retain the capture batch.
_compact_groups = ContextVar("rlt_compact_groups")


@eager_break_during_capture
def _compact_attention(attn, positions, q, r, gate, sinks, k, v, kd, vd, tau, out):
    for depth, rows, metadata in _compact_groups.get():
        with _attention_metadata(metadata):
            attn._attention(
                positions[rows],
                q[rows],
                r[rows],
                gate[rows],
                sinks[rows],
                k[rows],
                v[rows],
                None if kd is None else kd[rows],
                None if vd is None else vd[rows],
                None if tau is None else tau[rows],
                out[rows],
                depth,
            )


@triton.jit
def _compact_conv_kernel(
    X,
    Positions,
    Weight,
    Out,
    RowGroup,
    Bindings,
    channels: tl.constexpr,
    width: tl.constexpr,
    offset: tl.constexpr,
    stream_width: tl.constexpr,
    stride_w0: tl.constexpr,
    stride_w1: tl.constexpr,
    tile: tl.constexpr,
):
    # One token per tile can select its own cache without branching on the
    # depth combination. _conv implements the native cache read/write order.
    row = tl.program_id(0)
    group = tl.load(RowGroup + row) >> 1
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    out = Out + row * channels + col
    if group < 0:
        tl.store(out, 0, col < channels)
        return
    binding = Bindings + group * 12
    start = tl.load(binding).to(tl.int32)
    cache = tl.load(binding + 1).to(tl.pointer_type(tl.bfloat16))
    block_stride = tl.load(binding + 2)
    head_stride = tl.load(binding + 3)
    token_stride = tl.load(binding + 4)
    block_size = tl.load(binding + 5).to(tl.int32)
    table = tl.load(binding + 6).to(tl.pointer_type(tl.int32))
    table_stride = tl.load(binding + 7)
    columns = tl.load(binding + 11).to(tl.int32)
    slots = tl.load(binding + 8).to(tl.pointer_type(tl.int64))
    seq_idx = tl.load(binding + 9).to(tl.pointer_type(tl.int32))
    query_start = tl.load(binding + 10).to(tl.pointer_type(tl.int32))
    local_row = row - start + tl.arange(0, 1)
    value = _conv(
        X + start * channels,
        channels,
        cache,
        (col // stream_width) * head_stride + offset + col % stream_width,
        block_stride,
        token_stride,
        block_size,
        Weight,
        stride_w0,
        stride_w1,
        Positions + start,
        seq_idx,
        slots,
        table,
        table_stride,
        columns,
        query_start,
        (width + 1) ** -0.5,
        local_row,
        col,
        local_row >= 0,
        col < channels,
        width,
    )
    tl.store(out, tl.reshape(value, (tile,)), col < channels)


def _compact_conv_bindings(model, groups, device):
    # Keep the actual cache and metadata pointers for
    # this forward; an extensible KV allocation can change between captures.
    variants = 2 * len(model.layers[model.loop_core.start].conv_states)
    bindings = np.zeros((len(model.loop_core), variants, 12), dtype=np.int64)
    for g, (depth, rows, metadata) in enumerate(groups):
        for j, i in enumerate(model.loop_core):
            owner = model.layers[i].conv_states[depth]
            cache = owner.kv_cache
            md = metadata[owner.prefix]
            bindings[j, g] = (
                rows.start,
                cache.data_ptr(),
                *cache.stride()[:3],
                cache.shape[2],
                md.block_table.data_ptr(),
                md.block_table.stride(0),
                md.slot_mapping.data_ptr(),
                md.seq_idx.data_ptr(),
                md.query_start.data_ptr(),
                md.block_table.shape[1],
            )
    return async_tensor_h2d(bindings, device=device)


def _compact_conv(conv, owner, x, positions, rows, bindings):
    weight = conv.conv_weight
    offset, stream_width = owner.stream_ranges[conv.stream]
    tokens, channels = x.shape
    out = torch.empty_like(x)
    tile = min(512, triton.next_power_of_2(channels))
    _compact_conv_kernel[(tokens, cdiv(channels, tile))](
        x,
        positions,
        weight,
        out,
        rows,
        bindings,
        channels,
        weight.shape[1],
        offset,
        stream_width,
        *weight.stride(),
        tile,
    )
    return out


class _CompactMix:
    """Apply the same AttnRes reduction as this device's native conv_mix."""

    def __init__(self, x, positions):
        self.positions = positions
        self.native = not current_platform.is_device_capability_family(120)
        if self.native:
            # With invalid slots the native convolution returns its input times
            # conv_scale. A unit scale keeps the already convolved bf16 row and
            # preserves native reduction order at the expert routing boundary.
            self.slots = torch.full_like(positions, -1)
            self.zeros = torch.zeros_like(positions, dtype=torch.int32)
            hidden = x.shape[-1]
            self.cache = x.new_zeros((1, 1, 1, hidden))
            self.weight = x.new_zeros((hidden, 4))
            self.scratch = torch.empty_like(x)

    def __call__(self, x, stack, last, query, norm):
        if not self.native:
            return attn_res(
                stack,
                x if last is None else last,
                None if last is None else x,
                query,
                None if norm is None else norm.weight,
                0.0 if norm is None else norm.eps,
                True,
            )
        output = x.new_empty(
            (query.size(0), *x.shape), dtype=torch.float32 if norm is None else x.dtype
        )
        torch.ops._C.inkling2_conv_mix(
            x,
            self.cache,
            self.weight,
            self.positions,
            self.zeros,
            self.slots,
            self.zeros[:1].view(1, 1),
            self.zeros,
            0,
            x.size(1),
            1.0,
            None,
            None,
            self.scratch,
            stack,
            last,
            query,
            None if norm is None else norm.weight,
            1e-6,
            0.0 if norm is None else norm.eps,
            output,
        )
        return output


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
    kv = step.compact_decode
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
    floor = step.compact_cohort_floor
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
    if step.compact_decode is not None:
        return _full_compact_core(adapter, step, positions, tau)
    if graphs is None or not graphs.can_run_compact(positions.numel()):
        return _eager_compact_core(adapter, step, positions, tau)

    groups, states = [], []
    offset = 0
    for index, ((depth, terminal), spans) in enumerate(
        groupby(step.ordered, attrgetter("depth", "last_core"))
    ):
        metadata = step.core_group_metadata[index]
        spans = tuple(spans)
        state = _InklingState.concatenate(
            [step.state[span.request_id].pop(span.token_start) for span in spans]
        )
        rows = slice(offset, offset + state.prelude.shape[0])
        groups.append((depth, rows, metadata))
        states.append((state, rows, spans, terminal))
        offset = rows.stop

    model = adapter.model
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
    bindings = _compact_conv_bindings(model, groups, stack.device)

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


class LoopInklingForConditionalGeneration(Inkling2LoopForConditionalGeneration):
    rlt_loop_ops = True
    rlt_graph_warmup = True
    rlt_partition_core_variants = True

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
            h20 = num_compute_units() == 78
            for layer in self.model.layers:
                tune_humming_experts(layer.mlp.experts, h20=h20)
            if h20:
                for i in self.model.loop_core:
                    bind_recurrent_kernels(self.model.layers[i])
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
            return execute_compact_core(self, step, positions, tau)
        if (
            step.op is LoopOp.CORE
            and not step.merged_core
            and len({(span.depth, span.last_core, span.propose_draft) for span in step.ordered}) > 1
        ):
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
                if step.merged_core and not step.decode_slot_capacity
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

    def _take_state(self, step):
        states = [
            (step.draft_state if span.draft_coda else step.state)[span.request_id].pop(
                span.token_start
            )
            for span in step.ordered
        ]
        prepared = step.prepared_batch
        first = states[0]
        if isinstance(first, _InklingState) and first.frame is not None:
            frame = first.frame
            expected = step.padded_tokens or sum(span.token_count for span in step.ordered)
            if frame.prelude.shape[0] == expected:
                offset = 0
                for row in states:
                    if (
                        not isinstance(row, _InklingState)
                        or row.frame is not frame
                        or row.frame_start != offset
                    ):
                        break
                    offset += row.prelude.shape[0]
                else:
                    if offset == frame.live_tokens:
                        return frame
        if (
            isinstance(first, _InklingStateSlot)
            and prepared is not None
            and all(
                isinstance(item, _InklingStateSlot)
                and item.state is first.state
                and item.index == row[1]
                for item, row in zip(states, prepared.rows, strict=True)
            )
        ):
            state = first.state.select_rows(prepared.inputs.idx_mapping)
            if step.padded_tokens is not None:
                state.pad_rows(step.padded_tokens - state.prelude.shape[0])
            return state
        zero_storage = getattr(self, "_state_padding", None)
        if step.padded_tokens is not None and zero_storage is None:
            zero_storage = self._state_padding = {}
        return _InklingState.concatenate(
            [
                item.state.rows(item.index, item.index + 1, copy=len(states) == 1)
                if isinstance(item, _InklingStateSlot)
                else item
                for item in states
            ],
            step.padded_tokens,
            zero_storage,
        )

    def _decode_pool_for(self, step):
        if not step.decode_slot_capacity or step.prepared_batch is None:
            return None
        pool = getattr(self, "_decode_state_pool", None)
        if pool is None:
            pool = self._decode_state_pool = _InklingDecodeStatePool(step.decode_slot_capacity)
        return pool

    def _continue_core(self, state, prelude_dests=None, *, borrow_bank=False):
        model = self.model
        blocks = state.prelude_blocks
        bank = state.stack[blocks + 1 : state.num_blocks + 1]
        # The next graph stages these blocks before it overwrites the shared
        # stack. Changing the batch detaches all borrowed state in unpack().
        state.bank = bank if borrow_bank else bank.clone()
        state.num_blocks = blocks
        # A block-aligned CORE starts a new residual block immediately, so its
        # layers preserve the prelude slot throughout the pass.
        if model.loop_core.start % model.block_size:
            state.stack[blocks].copy_(state.prelude)
        if prelude_dests is None:
            prelude_dests = attn_res(
                state.stack[:blocks],
                state.prelude,
                None,
                model.attn_res.attn_queries[model.loop_core.start - 1],
                None,
                0.0,
                True,
            )
        state.inputs = prelude_dests

    @staticmethod
    def _prepare_core_routes(step, device):
        continuing, terminal = [], []
        continuing_rows, terminal_rows = [], []
        offset = 0
        for index, span in enumerate(step.ordered):
            spans, rows = (
                (terminal, terminal_rows) if span.last_core else (continuing, continuing_rows)
            )
            spans.append(index)
            end = offset + span.token_count
            rows.extend(range(offset, end))
            offset = end
        # MRv2's pinned, nonblocking input transfer keeps the host ahead of replay.
        indices = async_tensor_h2d(continuing_rows + terminal_rows, device=device, dtype=torch.long)
        cutoff = len(continuing_rows)
        return ((continuing, indices[:cutoff]), (terminal, indices[cutoff:]))

    def _store_fused_core_routes(self, step, state, blocks, inputs, routes, seq_idx):
        continuing_rows = routes.lengths[0]
        continue_width = continuing_rows
        if step.graphs is not None:
            prefill = any(span.prefill for span in routes.spans[0])
            choose = (
                step.graphs.padded_piecewise_size if prefill else step.graphs.padded_decode_size
            )
            continue_width = choose(continuing_rows) or continuing_rows
        cont_stack, cont_prelude, cont_inputs, bank, term_stack, term_prelude, term_inputs = (
            route_live_rows(state, blocks, inputs, routes, seq_idx, continue_width)
        )
        prelude_blocks = state.prelude_blocks
        continuing = _InklingState(
            cont_stack,
            cont_prelude,
            cont_inputs,
            bank,
            prelude_blocks,
            prelude_blocks,
        )
        if continuing.inputs is None:
            model = self.model
            continuing.inputs = attn_res(
                cont_stack[:prelude_blocks, :continuing_rows],
                cont_prelude[:continuing_rows],
                None,
                model.attn_res.attn_queries[model.loop_core.start - 1],
                None,
                0.0,
                True,
            )
        terminal = _InklingState(
            term_stack,
            term_prelude,
            term_inputs,
            None,
            prelude_blocks,
            blocks,
        )
        if continuing.inputs.shape[1] < continue_width:
            continuing.inputs = torch.nn.functional.pad(
                continuing.inputs, (0, 0, 0, continue_width - continuing_rows)
            )
        continuing.store_rows(routes.spans[0], step.state, copy=False, keep_frame=True)
        terminal.store_rows(routes.spans[1], step.state, copy=False)

    def _store_merged_core(self, step, state, blocks, inputs, routes):
        # The last layer writes the same stack for both routes. Its Coda mix is
        # consumed by terminal rows; continuing rows re-mix the Prelude stack.
        pool = self._decode_pool_for(step)
        for final, (indices, rows) in zip((False, True), routes, strict=True):
            spans = tuple(step.ordered[i] for i in indices)
            child = _InklingState(
                state.stack.index_select(1, rows),
                state.prelude.index_select(0, rows),
                inputs.index_select(1, rows) if final else None,
                None,
                state.prelude_blocks,
                blocks,
            )
            if not final:
                prelude_dests = (
                    state.inputs.index_select(1, rows) if state.bank is not None else None
                )
                self._continue_core(child, prelude_dests)
            if pool is None:
                child.store_rows(spans, step.state, copy=False)
            else:
                prepared = step.prepared_batch
                assert prepared is not None
                pool.store(
                    child,
                    spans,
                    step.state,
                    (prepared.rows[i][1] for i in indices),
                    prepared.inputs.idx_mapping.index_select(0, rows),
                )

    def _coda_mlp_padding(self, step, positions):
        if (
            not step.coda_tail_moe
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
