"""Stage borrowed metadata, tensor views and CUDA graph inputs."""

from dataclasses import fields, replace

import torch
from vllm.config.compilation import (
    CUDAGraphMode,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv


@triton.jit
def _copy_field(dst, src, index, n, tile: tl.constexpr):
    offset = index * tile + tl.arange(0, tile)
    data = tl.load(src + offset, offset < n, other=0)
    tl.store(dst + offset, data, offset < n)


@triton.jit
def _copy_graph_inputs(DstA, SrcA, DstB, SrcB, DstC, SrcC, a, b, c, tile: tl.constexpr):
    block = tl.program_id(0)
    end_a = tl.cdiv(a, tile)
    end_b = end_a + tl.cdiv(b, tile)
    if block < end_a:
        _copy_field(DstA, SrcA, block, a, tile)
    elif block < end_b:
        _copy_field(DstB, SrcB, block - end_a, b, tile)
    else:
        _copy_field(DstC, SrcC, block - end_b, c, tile)


def _tensor_layout(tensor):
    return tensor.shape, tensor.stride(), tensor.dtype


def _graph_input_layout(tensor):
    # Packing a single request out of a batch can leave arbitrary strides on
    # singleton axes. Staging copies logical elements into the captured inputs.
    shape = tensor.shape
    dtype = tensor.dtype
    if tensor.is_contiguous():
        return shape, None, dtype
    return shape, tuple(stride for size, stride in zip(shape, tensor.stride()) if size != 1), dtype


def _same_view(left, right):
    return (
        isinstance(right, torch.Tensor)
        and left.data_ptr() == right.data_ptr()
        and left.device == right.device
        and _tensor_layout(left) == _tensor_layout(right)
    )


def _persistent_metadata_storage(runner):
    # These buffers are written by MRv2 on the replay stream and live for the
    # lifetime of the worker. Leave any temporary backend tensors staged.
    inputs = runner.input_buffers
    tables = runner.block_tables
    owners = [inputs.query_start_loc, inputs.seq_lens, tables.slot_mappings]
    owners.extend(tables.input_block_tables)
    buffers = getattr(runner.model_state, "persistent_metadata_buffers", None)
    if buffers is not None:
        owners.extend(buffers(runner.attn_groups))
    return {tensor.untyped_storage().data_ptr() for tensor in owners}


def _metadata_fields(metadata):
    return {
        field.name: tensor
        for field in fields(metadata)
        if isinstance(tensor := getattr(metadata, field.name), torch.Tensor) and tensor.is_cuda
    }


def _metadata_layout(metadata):
    layout = {}
    for value in metadata.values():
        if id(value) not in layout:
            layout[id(value)] = (
                type(value),
                tuple(
                    (name, _tensor_layout(tensor))
                    for name, tensor in _metadata_fields(value).items()
                ),
            )
    return tuple(layout.values())


class _FullGraphMetadata:
    """Keep the same device metadata addresses in all op graphs of one shape."""

    def __init__(self, metadata, persistent_storage=frozenset()):
        self.metadata = {}
        self.bindings = []
        self.aliases = []
        by_source = {}
        for layer, value in metadata.items():
            if id(value) not in by_source:
                buffers = {}
                borrowed = {}
                for name, tensor in _metadata_fields(value).items():
                    if tensor.untyped_storage().data_ptr() in persistent_storage:
                        borrowed[name] = tensor
                    else:
                        buffers[name] = tensor.clone()
                by_source[id(value)] = layer, replace(value, **buffers) if buffers else value
                self.bindings.append((layer, tuple(buffers.items()), tuple(borrowed.items())))
            original_layer, self.metadata[layer] = by_source[id(value)]
            if layer != original_layer:
                self.aliases.append((layer, original_layer))
        self.source = metadata
        self.valid = True

    def stage(self, metadata):
        if metadata is not self.source:
            self.source = metadata
            self.valid = all(
                metadata.get(layer) is metadata.get(original) for layer, original in self.aliases
            ) and all(
                type(metadata.get(layer)) is type(self.metadata[layer])
                and all(
                    _same_view(target, getattr(metadata[layer], name)) for name, target in borrowed
                )
                for layer, _, borrowed in self.bindings
            )
            if self.valid:
                for layer, fields, _ in self.bindings:
                    value = metadata[layer]
                    for name, target in fields:
                        target.copy_(getattr(value, name))
        return self.metadata if self.valid else None


class _GraphEntry:
    def __init__(
        self,
        config,
        mode,
        function,
        inputs,
        full_metadata,
        piecewise_metadata,
        *,
        stack_input_blocks,
        padding,
        persistent_inputs,
        shared_stack=None,
        positions_index,
    ):
        self.positions_index = positions_index
        positions = inputs[positions_index]
        self.borrowed_positions = persistent_inputs is not None and _same_view(
            positions, persistent_inputs.positions[: positions.numel()]
        )
        self.borrowed_padding = (
            persistent_inputs is not None
            and padding is not None
            and _same_view(padding, persistent_inputs.is_padding[: padding.numel()])
        )
        self.inputs = (
            shared_stack if shared_stack is not None else inputs[0].clone(),
            *(
                tensor
                if tensor is None or (i == positions_index and self.borrowed_positions)
                else tensor.clone()
                for i, tensor in enumerate(inputs[1:], 1)
            ),
        )
        self.full_metadata = full_metadata
        self.piecewise_metadata = piecewise_metadata
        self.stack_input_blocks = stack_input_blocks
        self.padding = padding if self.borrowed_padding else None
        if mode is CUDAGraphMode.FULL:
            from vllm.compilation.cuda_graph import CUDAGraphOptions, CUDAGraphWrapper

            self.forward = CUDAGraphWrapper(
                function, config, mode, CUDAGraphOptions(gc_disable=True)
            )
        else:
            from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper

            self.forward = BreakableCUDAGraphWrapper(function, config, mode)

    def stage_metadata(self, metadata):
        if self.full_metadata is not None:
            return self.full_metadata.stage(metadata)
        if self.piecewise_metadata is not None:
            return self.piecewise_metadata.stage(metadata)
        # Compact attention reads live metadata and its graph stages convolution bindings.
        return metadata

    def stage_inputs(self, inputs):
        copies = []
        if self.stack_input_blocks and self.inputs[0] is not inputs[0]:
            blocks = self.stack_input_blocks
            copies.append((self.inputs[0][:blocks], inputs[0][:blocks]))
        for index, (buffer, source) in enumerate(zip(self.inputs[1:], inputs[1:], strict=True), 1):
            if (
                buffer is not None
                and buffer is not source
                and (not self.borrowed_positions or index != self.positions_index)
            ):
                copies.append((buffer, source))
        if 2 <= len(copies) <= 3 and all(
            dst.is_cuda and dst.is_contiguous() and src.is_contiguous() for dst, src in copies
        ):
            tile = 1024
            lengths = [dst.numel() for dst, _ in copies]
            grid = sum(cdiv(n, tile) for n in lengths)
            if len(copies) == 2:
                copies.append(copies[0])
                lengths.append(0)
            tensors = [tensor for pair in copies for tensor in pair]
            _copy_graph_inputs[(grid,)](*tensors, *lengths, tile)
        else:
            for target, source in copies:
                target.copy_(source)

    def matches_borrowed_inputs(self, inputs, padding):
        return (
            not self.borrowed_positions
            or _same_view(self.inputs[self.positions_index], inputs[self.positions_index])
        ) and (not self.borrowed_padding or _same_view(self.padding, padding))
