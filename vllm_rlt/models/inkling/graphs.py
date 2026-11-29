"""Inkling capture recipes, compact cache lifecycle and piecewise metadata."""

from collections import defaultdict
from dataclasses import replace
from functools import cache

import torch
from vllm import envs
from vllm.config.compilation import (
    CUDAGraphMode,
)
from vllm.models.inkling.nvidia.sconv_swa_attn import (
    InklingSconvMetadata,
    InklingSconvMetadataBuilder,
)

from vllm_rlt.core.loop import LoopOp
from vllm_rlt.models.inkling.core_routes import balanced_cohort_floor
from vllm_rlt.models.inkling.state import InklingExecution, execution
from vllm_rlt.worker.graph_staging import _same_view
from vllm_rlt.worker.input_batches import permute_rows
from vllm_rlt.worker.loop_state import LoopExecution, ordinary_capture_steps

_SCONV_TOKEN_FIELDS = ("slot_mapping", "seq_idx", "query_start")


@cache
def compact_core_forward():
    """Resolve optional kernel imports before committing a group to compact execution."""
    try:
        from vllm_rlt.models.inkling.compact_decode import execute_compact_core
    except ImportError:
        return None
    return execute_compact_core


class _PiecewiseGraphMetadata:
    """Stage the SConv inputs read by captured segments, keeping attention live."""

    def __init__(self, metadata, max_reqs, persistent_storage=frozenset()):
        aliases = defaultdict(list)
        for name, value in metadata.items():
            if isinstance(value, InklingSconvMetadata):
                aliases[id(value)].append(name)
        self.bindings = []
        self.borrowed = []
        self.max_reqs = max_reqs
        self.source = None
        self.staged = None
        for names in aliases.values():
            value = metadata[names[0]]
            if all(
                getattr(value, field).untyped_storage().data_ptr() in persistent_storage
                for field in ("block_table", *_SCONV_TOKEN_FIELDS)
            ):
                self.borrowed.append((tuple(names), value))
                continue
            target = InklingSconvMetadata(
                block_table=value.block_table.new_zeros((max_reqs, value.block_table.shape[1])),
                **{name: getattr(value, name).clone() for name in _SCONV_TOKEN_FIELDS},
            )
            self.bindings.append((tuple(names), target))

    def stage(self, metadata):
        if metadata is self.source:
            return self.staged
        for names, target in self.borrowed:
            source = metadata.get(names[0])
            if not isinstance(source, InklingSconvMetadata) or any(
                metadata.get(name) is not source for name in names[1:]
            ):
                return None
            table = source.block_table
            # SConv specializes on the column count and stride. Its runtime
            # token-to-request map chooses which rows of the MRv2 table to read.
            if (
                table.shape[0] > self.max_reqs
                or not _same_view(target.block_table[:1], table[:1])
                or any(
                    not _same_view(getattr(target, field), getattr(source, field))
                    for field in _SCONV_TOKEN_FIELDS
                )
            ):
                return None
        sources = []
        for names, target in self.bindings:
            source = metadata.get(names[0])
            if not isinstance(source, InklingSconvMetadata) or any(
                metadata.get(name) is not source for name in names[1:]
            ):
                return None
            rows, columns = source.block_table.shape
            if (
                rows > target.block_table.shape[0]
                or columns != target.block_table.shape[1]
                or source.block_table.dtype != target.block_table.dtype
                or any(
                    getattr(source, field).shape != getattr(target, field).shape
                    or getattr(source, field).dtype != getattr(target, field).dtype
                    for field in _SCONV_TOKEN_FIELDS
                )
            ):
                return None
            sources.append(source)

        # Eager attention reads the runtime batch offsets and decode/prefill split.
        staged = dict(metadata) if self.bindings else metadata
        for (names, target), source in zip(self.bindings, sources, strict=True):
            target.block_table[: source.block_table.shape[0]].copy_(source.block_table)
            for field in _SCONV_TOKEN_FIELDS:
                getattr(target, field).copy_(getattr(source, field))
            for name in names:
                staged[name] = target
        self.source = metadata
        self.staged = staged
        return staged


class InklingGraphState:
    compact_kv = None
    _tail_enabled = None

    def coda_tail_enabled(self, runner):
        if self._tail_enabled is None:
            self._tail_enabled = (
                envs.VLLM_MOE_SKIP_PADDING
                and runner._early_uva_release
                and not runner.vllm_config.cache_config.enable_prefix_caching
                and not getattr(runner.model_config, "enable_return_routed_experts", False)
                and not runner._wavefront_prefill
                and not runner._decode_pipeline
            )
        return self._tail_enabled

    def prepare_capture(self, runner, graphs):
        if (
            runner._compact_mixed_core
            and self.compact_widths(graphs)
            and graphs.mode.decode_mode() is CUDAGraphMode.FULL
            and runner.device.type == "cuda"
            and torch.cuda.get_device_capability(runner.device) == (9, 0)
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.ubatch_runner is None
        ):
            from vllm_rlt.models.inkling.compact_kv import CompactDecodeKV

            runner.get_model().initialize_loop_kernels()
            self.compact_kv = CompactDecodeKV.from_runner(runner)

    def prepare_compact_batch(self, step, batch_req_state, batch_desc, graphs):
        # Preserve MRv2's decode/prefill ordering within each variant. Its
        # native slot and block tables then have contiguous sub-batch views.
        variants = {span.request_id: (span.depth, span.last_core) for span in step.spans}
        order = sorted(
            range(len(batch_req_state.req_ids)),
            key=lambda index: variants[batch_req_state.req_ids[index]],
        )
        batch_req_state = permute_rows(batch_req_state, order)
        step.uniform_decode = batch_req_state.num_tokens == len(order) and not any(
            span.prefill for span in step.spans
        )
        if graphs is not None:
            full = (
                self.compact_kv is not None
                and step.uniform_decode
                and not batch_req_state.has_prefill
            )
            tokens = graphs.padded_compact_full_size(batch_req_state.num_tokens) if full else None
            full = tokens is not None
            if full:
                step.compact_full = True
                execution(step).compact_decode = self.compact_kv
            else:
                tokens = graphs.padded_compact_size(batch_req_state.num_tokens)
            if tokens is not None:
                step.padded_tokens = tokens
                batch_desc = replace(
                    batch_desc,
                    cg_mode=CUDAGraphMode.FULL if full else CUDAGraphMode.PIECEWISE,
                    num_reqs=tokens if full else None,
                    num_tokens=tokens,
                    uniform_token_count=1 if full else None,
                    max_query_len=1 if full else None,
                )
        return batch_req_state, batch_desc

    def invalidate_input_storage(self, graphs):
        if self.compact_kv is not None:
            self.compact_kv = None
            graphs.compact_full_sizes = ()
            for key in tuple(graphs.entries):
                if key[0] is CUDAGraphMode.FULL and key[1][0] == "compact_full":
                    del graphs.entries[key]

    def release_profile_capture(self):
        self.compact_kv = None

    def on_kv_committed(self, num_blocks):
        if self.compact_kv is not None:
            self.compact_kv.set_committed_blocks(num_blocks)

    @staticmethod
    def compact_widths(graphs):
        # Large controller GEMMs can change BF16 rounding and expert routing.
        if compact_core_forward() is None:
            return ()
        return tuple(n for n in graphs.decode_sizes if 2 <= n <= 64)

    @staticmethod
    def is_compact_variant(variant):
        return variant[0] in ("compact_core", "compact_full")

    @staticmethod
    def persistent_metadata_buffers(attn_groups):
        for groups in attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                if isinstance(builder, InklingSconvMetadataBuilder):
                    yield builder.seq_idx_buffer
                    yield builder.query_start_buffer

    stage_piecewise_metadata = staticmethod(_PiecewiseGraphMetadata)

    def capture_recipes(self, runner, graphs, rows, depth, metadata):
        # Continuing Inkling rows restart from PRELUDE. The final CORE mix
        # hands off to CODA, so a single depth sweep covers every legal exit.
        for step in ordinary_capture_steps(rows, depth, graphs, boundaries=True):
            step.model_payload = InklingExecution(
                coda_tail_moe=self.coda_tail_enabled(runner) if step.op is LoopOp.CODA else False
            )
            yield step
            if step.op is not LoopOp.PRELUDE or rows[0].prefill:
                continue
            spans, states = step.ordered, step.state
            tokens = len(rows)
            modes = []
            if tokens in graphs.compact_sizes:
                modes.append((None, None))
            if tokens in graphs.compact_full_sizes:
                kv = self.compact_kv
                modes.append((kv, 1))
                floor = balanced_cohort_floor(tokens, kv.plans.size(1))
                if floor > 1:
                    modes.append((kv, floor))
            for kv, floor in modes:
                compact_rows = tuple(replace(span, last_core=True) for span in spans)
                compact = LoopExecution(
                    LoopOp.CORE,
                    compact_rows,
                    {
                        k: {
                            pos: state.rows(0, state.prelude.size(0), copy=False)
                            for pos, state in values.items()
                        }
                        for k, values in states.items()
                    },
                    {},
                    graphs,
                )
                compact.compact_core = True
                compact.compact_full = kv is not None
                compact.model_payload = InklingExecution(
                    compact_decode=kv, compact_cohort_floor=floor, core_group_metadata=(metadata,)
                )
                compact.context_limit = step.context_limit
                compact.ordered = compact_rows
                yield compact
