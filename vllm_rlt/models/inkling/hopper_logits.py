"""Softcap the H20 vocabulary projection in a single memory pass."""

from types import MethodType

import torch
from vllm.models.inkling2.nvidia.model import Inkling2LogitsProcessor
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _softcap_kernel(X, Y, row_stride, width: tl.constexpr, cap: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * block + tl.arange(0, block)
    raw = tl.load(X + row * row_stride + col, col < width, 0.0)
    # PyTorch divides FP32 logits by this scalar using its rounded reciprocal.
    value = tldevice.tanh(raw * (1.0 / cap)) * cap
    tl.store(Y + row * width + col, value, col < width)


def _forward(self, lm_head, hidden_states, embedding_bias=None, skip_gather=False):
    logits = self._get_logits(hidden_states, lm_head, embedding_bias, skip_gather)
    if logits is None or not logits.numel():
        return logits
    width = logits.shape[-1]
    rows = logits.reshape(-1, width)
    out = logits.new_empty(logits.shape)
    _softcap_kernel[(rows.shape[0], triton.cdiv(width, 512))](
        rows, out, rows.stride(0), width, self.soft_cap, 512, enable_fp_fusion=False
    )
    return out


def bind_logits_softcap(processor):
    if (
        type(processor) is Inkling2LogitsProcessor
        and processor.head_dtype == torch.float32
        and processor.soft_cap == 30.0
        and processor.scale == 1.0
        and not processor.logits_as_input
    ):
        processor.forward = MethodType(_forward, processor)
