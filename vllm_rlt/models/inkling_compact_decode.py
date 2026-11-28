"""Address Inkling's per-pass KV and convolution pages in one decode graph."""

import json
from copy import copy
from functools import reduce
from math import gcd

import numpy as np
import torch
from vllm.models.inkling.nvidia.sconv_swa_attn import InklingSconvMetadata
from vllm.models.inkling2.nvidia.attention import Inkling2AttentionMetadata
from vllm.triton_utils import tl, triton

from vllm_rlt.models.inkling_sm90_decode import bind_cohort_attention


def depth_cache_view(caches):
    """Return a parent view and the affine block address of each native view.

    MRv2 overlays cache groups in one allocation. A depth can occupy another
    layer region, an interleaved page, or the very same region with a different
    group's block IDs. Use the actual view geometry after backend binding.
    """
    first = caches[0]
    storage = first.untyped_storage().data_ptr()
    if not all(
        c.untyped_storage().data_ptr() == storage
        and c.dtype == first.dtype
        and c.shape[1:] == first.shape[1:]
        and c.stride()[1:] == first.stride()[1:]
        for c in caches
    ):
        return None
    base = min(c.storage_offset() for c in caches)
    offsets = [c.storage_offset() - base for c in caches]
    unit = reduce(gcd, offsets, reduce(gcd, (c.stride(0) for c in caches)))
    scales = tuple(c.stride(0) // unit for c in caches)
    starts = tuple(offset // unit for offset in offsets)
    last = max(start + (c.size(0) - 1) * scale for c, start, scale in zip(caches, starts, scales))
    if last >= 2**31:
        return None  # Upstream's block table stores signed int32 page IDs.
    view = first.as_strided((last + 1, *first.shape[1:]), (unit, *first.stride()[1:]), base)
    return view, starts, scales


@triton.jit
def _gather_decode_state(
    Rows,
    Stack,
    Inputs,
    Bank,
    tokens: tl.constexpr,
    hidden: tl.constexpr,
    blocks: tl.constexpr,
    queries: tl.constexpr,
    tile: tl.constexpr,
):
    row, plane = tl.program_id(0), tl.program_id(1)
    col = tl.program_id(2) * tile + tl.arange(0, tile)
    tag = tl.load(Rows + row)
    live = tag >= 0
    deep = (tag & 1) != 0
    dst = (plane * tokens + row) * hidden + col
    scalar: tl.constexpr = Stack.dtype.element_ty
    if plane < blocks:
        stack_ptr = tl.load(Rows + tokens + row).to(tl.pointer_type(scalar))
        stride = tl.load(Rows + 2 * tokens + row)
        stack_values = tl.load(stack_ptr + plane * stride + col, live & (col < hidden), 0)
        tl.store(Stack + dst, stack_values, col < hidden)
    elif plane < blocks + queries:
        input_ptr = tl.load(Rows + 3 * tokens + row)
        stride = tl.load(Rows + 4 * tokens + row)
        offset = (plane - blocks) * stride + col
        # A later pass has raw fp32 destinations. The first pass gets the
        # native normalized BF16 inputs saved by PRELUDE.
        if deep:
            input_values = tl.load(
                input_ptr.to(tl.pointer_type(tl.float32)) + offset, col < hidden, 0
            )
        else:
            input_values = tl.load(
                input_ptr.to(tl.pointer_type(scalar)) + offset, live & (col < hidden), 0
            ).to(tl.float32)
        tl.store(Inputs + dst - blocks * tokens * hidden, input_values, col < hidden)
    else:
        bank_ptr = tl.load(Rows + 5 * tokens + row).to(tl.pointer_type(scalar))
        stride = tl.load(Rows + 6 * tokens + row)
        offset = (plane - blocks - queries) * stride + col
        bank_values = tl.load(bank_ptr + offset, deep & (col < hidden), 0)
        tl.store(Bank + dst - (blocks + queries) * tokens * hidden, bank_values, col < hidden)


def gather_decode_state(rows, stack, inputs, bank, live_blocks):
    tokens, hidden = stack.shape[1:]
    tile = 512
    planes = live_blocks + inputs.size(0) + bank.size(0)
    _gather_decode_state[(tokens, planes, triton.cdiv(hidden, tile))](
        rows, stack, inputs, bank, tokens, hidden, live_blocks, inputs.size(0), tile
    )


@triton.jit
def _route_decode_pages(
    Tags,
    Lengths,
    Plans,
    Tables,
    Strides,
    Slots,
    OutTables,
    OutSlots,
    Cohorts,
    Previous,
    depths: tl.constexpr,
    slot_stride: tl.constexpr,
    width: tl.constexpr,
    row_capacity: tl.constexpr,
    tile: tl.constexpr,
):
    route, row = tl.program_id(0), tl.program_id(1)
    tag = tl.load(Tags + row)
    depth = (tag >> 1) % depths
    length = tl.load(Lengths + row)
    live = (tag >= 0) & (length > 0)
    desc = Plans + (route * depths + tl.where(live, depth, 0)) * 6
    gid = tl.load(desc)
    base = tl.load(desc + 1)
    scale = tl.load(desc + 2)
    count = tl.load(desc + 3)
    block_size = tl.load(desc + 4)
    columns = tl.load(desc + 5)
    src = tl.load(Tables + gid).to(tl.pointer_type(tl.int32))
    stride = tl.load(Strides + gid)
    target = route * row_capacity + row
    used = tl.where(live, tl.minimum(tl.cdiv(length, block_size), columns), 0)
    # Clear an earlier, longer request's suffix without walking the entire
    # max-model-length table for a short decode. One CTA owns each output row.
    previous = tl.load(Previous + target)
    for start in range(0, tl.maximum(used, previous), tile):
        col = start + tl.arange(0, tile)
        page = tl.load(src + row * stride + col, col < used, other=0)
        valid = (page > 0) & (page < count)
        tl.store(
            OutTables + target * width + col, tl.where(valid, base + scale * page, 0), col < width
        )
    tl.store(Previous + target, used)
    if route == 0:
        tl.store(Cohorts + row, tl.where(live, (tag >> 1) // depths, 0))
    slot = tl.load(Slots + gid * slot_stride + row)
    slot_page = slot // block_size
    valid_slot = live & (slot >= block_size) & (slot_page < count)
    shifted = (base + scale * slot_page) * block_size + slot % block_size
    tl.store(OutSlots + target, tl.where(valid_slot, shifted, -1))


def compact_mlp_64(mlp):
    """Use the stock 16-row Humming tile for a balanced 64-row compact CORE."""
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts

    experts = getattr(mlp, "experts", None)
    humming = getattr(experts, "humming", None)
    if type(humming) is not HummingExperts or experts.ep_size != 1:
        return mlp
    rows = 64 * experts.topk
    tuning = {}
    for name, table in humming.tunings.items():
        configs = [cfg for lo, hi, cfg in table if lo < rows <= hi or lo < 2 * rows <= hi]
        if len(configs) != 2:
            return mlp
        original, wide = configs
        if (
            original.get("mma_type") != "wgmma"
            or original["use_stream_k"]
            or original["use_f16_accum"]
        ):
            return mlp
        # Only the M tile may change. Preserve native N/K tiling, reduction
        # order, accumulation and all other backend schedule settings.
        same_schedule = wide.copy()
        for key in ("block_shape", "warp_shape"):
            shape = original[key]
            if shape[0] != 8 or tuple(wide[key]) != (16, *shape[1:]):
                return mlp
            same_schedule[key] = shape
        if same_schedule != original:
            return mlp
        tuning[name] = [(0, rows, wide)]

    backend = copy(humming)
    backend.tunings = tuning
    backend.tuning_strs = {name: json.dumps(plan) for name, plan in tuning.items()}
    expert_view = copy(experts)
    expert_view.humming = backend
    view = copy(mlp)
    view._modules = {**mlp._modules, "experts": expert_view}
    return view


class CompactDecodeKV:
    @classmethod
    def from_runner(cls, runner):
        tables = runner.block_tables
        groups = runner.kv_cache_config.kv_cache_groups
        group_ids = {name: i for i, group in enumerate(groups) for name in group.layer_names}
        model = runner.get_model().model
        bindings = {}
        routes = {}
        attention = {}
        for i in model.loop_core:
            layer = model.layers[i]
            # Only the cache attributes differ. Parameters and the attention
            # implementation remain shared with the homogeneous layer.
            attn = copy(layer.attn)
            conv = copy(layer.conv_states[0])
            owners = layer.conv_states
            for is_conv, named, target in (
                (False, [attn._pass_cache(d) for d in range(len(owners))], attn),
                (True, [(o.prefix, o.kv_cache) for o in owners], conv),
            ):
                caches = [c for _, c in named]
                stacked = depth_cache_view(caches)
                if stacked is None:
                    return None
                target.kv_cache, starts, scales = stacked
                descriptors = []
                for (name, cache), base, scale in zip(named, starts, scales, strict=True):
                    g = group_ids[name]
                    if cache.size(2) != groups[g].block_size:
                        return None  # Subdivided manager pages need a different mapping.
                    descriptors.append(
                        (
                            g,
                            base,
                            scale,
                            cache.size(0),
                            cache.size(2),
                            tables.input_block_tables[g].size(1),
                        )
                    )
                route = routes.setdefault(tuple(descriptors), len(routes))
                bindings[target.prefix] = route, is_conv
            attn.conv_states = (conv,)
            attention[i] = attn
        return cls(runner, attention, bindings, routes)

    def __init__(self, runner, attention, bindings, routes):
        self.attention = attention
        model = runner.get_model().model
        self.mlp_64 = {i: compact_mlp_64(model.layers[i].mlp) for i in model.loop_core}
        self.bindings = bindings
        self.tables = runner.block_tables
        self.lengths = runner.input_buffers.seq_lens
        self.context_limit = runner.max_model_len
        self.plans = torch.tensor(list(routes), dtype=torch.int64, device=runner.device)
        self.capacity = np.array([[record[3] for record in route] for route in routes])
        if runner.extensible_kv_cache is not None:
            self.set_committed_blocks(runner.extensible_kv_cache.num_committed_blocks)
        self.width = max(record[-1] for route in routes for record in route)
        capacity = min(64, runner.max_num_reqs)
        self.tables_out = torch.zeros(
            (len(routes), capacity, self.width), dtype=torch.int32, device=runner.device
        )
        self.slots_out = torch.empty(
            (len(routes), capacity), dtype=torch.int64, device=runner.device
        )
        self.previous = torch.zeros(self.slots_out.shape, device=runner.device, dtype=torch.int32)
        self.cohorts = torch.empty(capacity, dtype=torch.int32, device=runner.device)
        for i, view in self.attention.items():
            bind_cohort_attention(view, runner.get_model().model.layers[i].attn, self.cohorts)
        self.rows = torch.arange(capacity + 1, dtype=torch.int32, device=runner.device)
        self.by_size = {}

    @torch.inference_mode()
    def set_committed_blocks(self, count):
        # Extensible KV reserves the final addresses before graph capture and
        # maps their physical backing after warmup. Update the captured limits.
        self.plans[:, :, 3].copy_(torch.from_numpy(np.minimum(self.capacity, count)))

    def metadata(self, tokens):
        # Captured consumers only read device fields. Decode launch geometry is
        # fixed by the bucket and one query per row; no host length lookup.
        if tokens not in self.by_size:
            query_lens = np.ones(tokens, dtype=np.int32)
            context_lens = np.full(tokens, self.context_limit, dtype=np.int32)
            metadata = {}
            by_route = {}
            for name, key in self.bindings.items():
                if key not in by_route:
                    route, is_conv = key
                    table = self.tables_out[route, :tokens]
                    slots = self.slots_out[route, :tokens]
                    rows = self.rows[:tokens]
                    by_route[key] = (
                        InklingSconvMetadata(table, slots, rows, rows)
                        if is_conv
                        else Inkling2AttentionMetadata(
                            num_actual_tokens=tokens,
                            max_query_len=1,
                            query_start_loc=self.rows[: tokens + 1],
                            max_seq_len=self.context_limit,
                            seq_lens=self.lengths[:tokens],
                            block_table=table,
                            slot_mapping=slots,
                            query_lens_cpu=query_lens,
                            seq_lens_cpu=context_lens,
                            num_decode_reqs=tokens,
                            num_decode_tokens=tokens,
                        )
                    )
                metadata[name] = by_route[key]
            self.by_size[tokens] = metadata
        return self.by_size[tokens]

    def route(self, tags):
        tile = min(256, triton.next_power_of_2(self.width))
        _route_decode_pages[(self.plans.size(0), tags.numel())](
            tags,
            self.lengths,
            self.plans,
            self.tables.input_block_table_ptrs,
            self.tables.block_table_strides,
            self.tables.slot_mappings,
            self.tables_out,
            self.slots_out,
            self.cohorts,
            self.previous,
            self.plans.size(1),
            self.tables.slot_mappings.stride(0),
            self.width,
            self.tables_out.size(1),
            tile,
        )
