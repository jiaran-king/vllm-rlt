"""Ouro recurrent KV addressing, mixed-depth attention and exit backfill."""

from dataclasses import dataclass, replace

import torch
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl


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


@dataclass(slots=True)
class _OuroDecodeKV:
    """Address each row's native recurrent cache using Triton's ordinary block table."""

    views: list[torch.Tensor]
    first_pages: torch.Tensor
    page_stride: int
    pointers: torch.Tensor
    sampler: object | None = None
    if_else: object | None = None
    depths_cpu: torch.Tensor | None = None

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
