"""Build and refresh Inkling attention and short-convolution metadata."""

from contextvars import ContextVar
from functools import lru_cache
from itertools import groupby
from operator import attrgetter

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
    sconv_seq_metadata,
)
from vllm.models.inkling2.nvidia.attention import (
    Inkling2AttentionMetadata,
    Inkling2AttentionMetadataBuilder,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.utils import groups_with_metadata_builders

from vllm_rlt.core.loop import LoopLayout
from vllm_rlt.models.inkling.graphs import InklingGraphState
from vllm_rlt.models.inkling.state import execution
from vllm_rlt.worker.loop_state import loop_execution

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


class LoopInklingModelState(InklingGraphState, DefaultModelState):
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
        if execution(step).compact_decode is not None:
            return execution(step).compact_decode.metadata(step.padded_tokens)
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
        execution(step).core_group_metadata = tuple(group_metadata)
        return {}
