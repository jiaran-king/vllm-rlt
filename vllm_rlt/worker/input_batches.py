"""Prepare MRv2 batches and refresh the live rows of returning decode cohorts."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import repeat

import numpy as np
import torch
from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import block_table
from vllm.v1.worker.gpu.input_batch import InputBatch

from vllm_rlt.core.loop import LoopOp
from vllm_rlt.worker.loop_state import PreparedBatch, loop_execution
from vllm_rlt.worker.ordinary_inputs import OrdinaryInputBuilder, prepare_rows


def supports_dirty_gather(tables):
    """Use MRv2's public gather when its private kernel or storage ABI differs."""
    required = (
        "_num_dirty_rows",
        "num_kv_cache_groups",
        "block_table_ptrs",
        "input_block_table_ptrs",
        "block_table_strides",
        "num_blocks",
        "sliding_window_reach",
        "block_sizes_tensor",
        "has_sliding_window_groups",
    )
    return (
        _GATHER_ABI
        and all(hasattr(tables, field) for field in required)
        and getattr(tables.num_blocks, "gpu", None) is not None
    )


_gather_block_tables_kernel = getattr(block_table, "_gather_block_tables_kernel", None)
_GATHER_ABI = tuple(getattr(_gather_block_tables_kernel, "arg_names", ())) == (
    "batch_idx_to_req_idx",
    "src_block_table_ptrs",
    "dst_block_table_ptrs",
    "block_table_strides",
    "num_blocks_ptr",
    "num_blocks_stride",
    "num_reqs",
    "num_computed_tokens_ptr",
    "sliding_window_reach_ptr",
    "block_sizes_ptr",
    "MASK_SLIDING_WINDOW",
    "BLOCK_SIZE",
)


def permute_rows(batch_req_state, order):
    return batch_req_state._replace(
        req_ids=[batch_req_state.req_ids[index] for index in order],
        num_scheduled_tokens=batch_req_state.num_scheduled_tokens[order],
        idx_mapping_np=batch_req_state.idx_mapping_np[order],
        prefill_len_np=batch_req_state.prefill_len_np[order],
        num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np[order],
        is_prefilling_np=batch_req_state.is_prefilling_np[order],
        prefill_runs_as_decode_np=(
            None
            if batch_req_state.prefill_runs_as_decode_np is None
            else batch_req_state.prefill_runs_as_decode_np[order]
        ),
    )


@dataclass(slots=True)
class _DecodeCohort:
    inputs: InputBatch

    def refresh_inputs(self, builder, state):
        # Row IDs and slot order match. Re-run the same ordinary-input kernel
        # on the current device token and KV state, using immutable GPU indices
        # and the one-token prefix sums already owned by the builder.
        batch = self.inputs
        req = builder.requests
        n, padded = batch.num_reqs, batch.num_tokens_after_padding
        prepare_rows(
            builder, batch.idx_mapping, builder.logit_counts, n, padded, n, max(1, padded - n), True
        )
        computed = req.num_computed_tokens_np[state.idx_mapping_np]
        lengths = np.zeros(batch.num_reqs_after_padding, dtype=np.int32)
        np.add(computed, 1, out=lengths[:n])
        return replace(
            batch,
            num_computed_tokens_np=computed,
            max_seq_len_np=state.max_seq_len_np,
            seq_lens_cpu_upper_bound=torch.from_numpy(lengths),
        )


class LoopInputBatches:
    _input_owners = None
    _ordinary_inputs = None

    def _bind_input_storage(self):
        tables = self.block_tables
        pointers = getattr(tables, "input_block_table_ptrs", None)
        slots = tables.slot_mappings
        previous = self._input_owners
        if previous is not None:
            same_graph_storage = (
                previous[0] is self.input_buffers
                and previous[2] is tables
                and previous[3] is pointers
                and previous[4] is slots
            )
            if same_graph_storage and previous[1] is self.req_states:
                return
            self._clear_prepared_batch()
            self._decode_cohorts.clear()
            if self._ordinary_inputs is not None:
                self._ordinary_inputs = OrdinaryInputBuilder(
                    self.input_buffers, self.req_states, tables
                )
            if not same_graph_storage and self._loop_graphs is not None:
                invalidate = getattr(self.model_state, "invalidate_input_storage", None)
                if invalidate is not None:
                    invalidate(self._loop_graphs)
        self._input_owners = self.input_buffers, self.req_states, tables, pointers, slots

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        self._bind_input_storage()
        step = loop_execution.get()
        if step is not None and step.compact_core:
            batch_req_state, batch_desc = self.model_state.prepare_compact_batch(
                step, batch_req_state, batch_desc, self._loop_graphs
            )
        rows = self._input_rows(step, batch_req_state, num_active_loras)
        if (
            rows is not None
            and not step.compact_core
            and self._loop_graphs is not None
            and self.parallel_config.tensor_parallel_size == 1
        ):
            real_tokens = batch_req_state.num_tokens
            uniform_decode = real_tokens == len(rows) and not any(
                span.prefill for span in step.spans
            )
            step.uniform_decode = uniform_decode
            graphs = self._loop_graphs
            mode = graphs.mode.decode_mode() if uniform_decode else graphs.mode.mixed_mode()
            if mode is CUDAGraphMode.FULL and uniform_decode and not batch_req_state.has_prefill:
                tokens = graphs.padded_decode_size(real_tokens)
            elif mode is CUDAGraphMode.PIECEWISE:
                tokens = graphs.padded_piecewise_size(real_tokens)
                if (
                    uniform_decode
                    and getattr(self.model, "rlt_core_samples", False)
                    and tokens not in graphs.decode_sizes
                ):
                    tokens = None
            else:
                tokens = None
            if tokens is not None and tokens > real_tokens and not uniform_decode:
                prefill_layout = getattr(
                    getattr(self, "model", None), "rlt_prefill_graph_rows", None
                )
                if prefill_layout is not None:
                    layout = prefill_layout(tokens, graphs.prefill_sizes, self.max_num_reqs)
                    # Padding cannot improve an eager fallback. Dense prefill
                    # projections require the exact captured request widths.
                    if tuple(span.token_count for span in step.spans) != layout[: len(step.spans)]:
                        tokens = None
            if tokens is not None and tokens > real_tokens:
                step.padded_tokens = tokens
                batch_desc = replace(
                    batch_desc,
                    cg_mode=mode,
                    num_reqs=tokens if mode is CUDAGraphMode.FULL else None,
                    num_tokens=tokens,
                    uniform_token_count=1 if mode is CUDAGraphMode.FULL else None,
                    max_query_len=1 if mode is CUDAGraphMode.FULL else None,
                )
        if rows is not None:
            by_id = {span.request_id: span for span in step.spans}
            step.ordered = tuple(by_id[row[0]] for row in rows)
        prepared = self._prepared_batch
        if (
            rows is not None
            and prepared is not None
            and (prepared.rows == rows and prepared.descriptor == batch_desc)
        ):
            if step.compact_core:
                # The compact graph loads individual span states while still
                # reusing MRv2 inputs and physical KV tables for identical rows.
                prepared.unpack_state()
            else:
                step.prepared_batch = prepared
            return prepared.inputs

        self._clear_prepared_batch()
        prepare_decode_slots = False
        cohort = cohort_key = None
        if (
            rows is not None
            and getattr(self, "_early_uva_release", False)
            and self.parallel_config.world_size == 1
            and self.fast_prefill is None
            and self.model_config.rswa_window is None
            and self.model_state.num_new_sampled_tokens_per_step == 1
            and self._ordinary_input_spans(rows, batch_req_state)
        ):
            builder = self._ordinary_inputs
            if builder is None:
                builder = self._ordinary_inputs = OrdinaryInputBuilder(
                    self.input_buffers, self.req_states, self.block_tables
                )
            prepare_decode_slots = (
                step.uniform_decode is True
                and not batch_req_state.has_prefill
                and self.pcp_manager is None
                and self.block_tables.cp_size == 1
                and self.block_tables.num_kv_cache_groups > 0
            )
            if prepare_decode_slots and not envs.VLLM_BATCH_INVARIANT:
                cohort_key = (tuple(batch_req_state.req_ids), batch_desc)
                cohort = self._decode_cohorts.get(cohort_key)
                if cohort is not None and not np.array_equal(
                    cohort.inputs.idx_mapping_np, batch_req_state.idx_mapping_np
                ):
                    cohort = None
            if cohort is not None:
                batch = cohort.refresh_inputs(builder, batch_req_state)
            else:
                batch = builder.prepare(
                    scheduler_output,
                    batch_req_state,
                    batch_desc,
                    prepare_decode_slots=prepare_decode_slots,
                )
        else:
            batch = super().prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            if step is not None and step.padded_tokens is not None:
                batch.input_ids[batch.num_tokens :].zero_()
                batch.positions[batch.num_tokens :].zero_()
        self._prepared_batch = (
            PreparedBatch(rows, batch_desc, batch, decode_slots_prepared=prepare_decode_slots)
            if rows is not None
            else None
        )
        if cohort_key is not None and cohort is None:
            # Cache immutable input rows. Model state owns the attention metadata.
            if len(self._decode_cohorts) >= self._cohort_limit:
                del self._decode_cohorts[next(iter(self._decode_cohorts))]
            self._decode_cohorts[cohort_key] = _DecodeCohort(batch)
        if step is not None:
            if not step.compact_core:
                step.prepared_batch = self._prepared_batch
            if rows is not None:
                return batch
            by_id = defaultdict(list)
            for span in step.spans:
                by_id[span.request_id].append(span)
            step.ordered = tuple(span for request_id in batch.req_ids for span in by_id[request_id])
            offset = 0
            for span in step.ordered:
                if span.input_token is not None:
                    batch.input_ids[offset] = span.input_token
                offset += span.token_count
        return batch

    @staticmethod
    def _ordinary_input_spans(rows, state):
        return all(
            start + count <= prompt_end if prefilling else count == 1
            for (_, _, start, count, prefilling), prompt_end in zip(
                rows, state.prefill_len_np, strict=True
            )
        )

    def _can_reuse_inputs(self, spans):
        return (
            not self._wavefront_prefill
            and not self._decode_pipeline
            and self.pcp_manager is None
            and self.dcp_size == 1
            and self.ubatch_runner is None
            and self.speculator is None
            and not any(
                span.input_token is not None or span.propose_draft or span.draft_coda
                for span in spans
            )
        )

    def _input_rows(self, step, batch_req_state, num_active_loras):
        if (
            step is None
            or num_active_loras
            or batch_req_state.num_draft_tokens_np is not None
            or (batch_req_state.has_prefill and self.fast_prefill is not None)
            or len(step.spans) != len(batch_req_state.req_ids)
            or not self._can_reuse_inputs(step.spans)
            or (
                step.op is LoopOp.CORE
                and not step.compact_core
                and not step.merged_core
                and len({(span.depth, span.last_core) for span in step.spans}) > 1
            )
        ):
            return None
        # MRv2 owns the positions, request-slot ordering and physical shape.
        # Match them before reusing both its input batch and downstream metadata.
        by_id = {span.request_id: span for span in step.spans}
        computed_tokens = self.req_states.num_computed_tokens_np
        ordered = tuple(by_id[request_id] for request_id in batch_req_state.req_ids)
        if (
            not batch_req_state.has_prefill
            and batch_req_state.num_tokens == len(ordered)
            and isinstance(computed_tokens, np.ndarray)
        ):
            slots = batch_req_state.idx_mapping_np
            starts = computed_tokens[slots].tolist()
            if any(
                span.token_start != start or span.token_count != 1
                for span, start in zip(ordered, starts)
            ):
                return None
            return tuple(
                zip(batch_req_state.req_ids, slots.tolist(), starts, repeat(1), repeat(False))
            )
        rows = []
        for span, slot, count, prefilling in zip(
            ordered,
            batch_req_state.idx_mapping_np,
            batch_req_state.num_scheduled_tokens,
            batch_req_state.is_prefilling_np,
            strict=True,
        ):
            if span.token_start != computed_tokens[slot] or span.token_count != count:
                return None
            rows.append(
                (span.request_id, int(slot), span.token_start, span.token_count, bool(prefilling))
            )
        return tuple(rows)

    def _gather_compact_decode_tables(self, batch):
        tables = self.block_tables
        rows = batch.num_reqs_after_padding
        tokens = batch.num_tokens_after_padding
        # MRv2 clears dirty trailing rows and masks freed sliding-window blocks.
        # Its default gather also creates a fresh view of every table on each
        # submit. Compact execution revisits the same physical shapes frequently.
        if getattr(self, "_gather_tables", None) is not tables:
            self._gather_tables = tables
            self._direct_gather = supports_dirty_gather(tables)
        if not self._direct_gather:
            return self._native_decode_tables(batch)
        n = max(rows, tables._num_dirty_rows)
        tables._num_dirty_rows = batch.num_reqs
        _gather_block_tables_kernel[(tables.num_kv_cache_groups, n)](
            batch.idx_mapping,
            tables.block_table_ptrs,
            tables.input_block_table_ptrs,
            tables.block_table_strides,
            tables.num_blocks.gpu,
            tables.num_blocks.gpu.stride(0),
            batch.num_reqs,
            self.req_states.num_computed_tokens.gpu,
            tables.sliding_window_reach,
            tables.block_sizes_tensor,
            MASK_SLIDING_WINDOW=tables.has_sliding_window_groups,
            BLOCK_SIZE=1024,
        )
        if (
            getattr(self, "_compact_table_owner", None) is not tables.input_block_table_ptrs
            or getattr(self, "_compact_slot_owner", None) is not tables.slot_mappings
        ):
            self._compact_table_owner = tables.input_block_table_ptrs
            self._compact_slot_owner = tables.slot_mappings
            self._compact_table_views = {}
        shape = rows, tokens
        views = self._compact_table_views.get(shape)
        if views is None:
            views = (
                tuple(t[:rows] for t in tables.input_block_tables),
                tables.slot_mappings[:, :tokens],
            )
            self._compact_table_views[shape] = views
        return views

    def prepare_attn(self, input_batch):
        prepared = self._prepared_batch
        if prepared is None or prepared.inputs is not input_batch:
            return super().prepare_attn(input_batch)
        if prepared.attention is None:
            if prepared.decode_slots_prepared:
                tables = self.block_tables
                if getattr(self, "_compact_mixed_core", False):
                    prepared.attention = self._gather_compact_decode_tables(input_batch)
                else:
                    prepared.attention = self._native_decode_tables(input_batch)
                bind = getattr(getattr(self, "model_state", None), "bind_uniform_buffers", None)
                if bind is not None:
                    bind(input_batch, self.input_buffers, tables)
            else:
                prepared.attention = super().prepare_attn(input_batch)
        return prepared.attention

    def _clear_prepared_batch(self):
        if self._prepared_batch is not None:
            self._prepared_batch.unpack_state()
            self._prepared_batch = None

    def _native_decode_tables(self, batch):
        tables = self.block_tables
        return (
            tables.gather_block_tables(
                batch.idx_mapping,
                num_reqs_padded=batch.num_reqs_after_padding,
                num_computed_tokens=self.req_states.num_computed_tokens.gpu,
            ),
            tables.slot_mappings[:, : batch.num_tokens_after_padding],
        )
