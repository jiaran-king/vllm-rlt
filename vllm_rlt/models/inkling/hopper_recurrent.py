"""H20 recurrent sublayers for Inkling-2-Mini's BF16, rank-64 controllers."""

from types import MethodType

import torch
from vllm.models.inkling2.nvidia.lora import add_linear_lora
from vllm.models.inkling2.nvidia.ops.linear import linear
from vllm.models.inkling2.nvidia.ops.loop import pair_rms_norm
from vllm.models.inkling2.nvidia.ops.norm import rsqrt
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _up_mix_kernel(
    Hidden,
    Up,
    Dest,
    Message,
    Mixed,
    T,
    dest_stride,
    D: tl.constexpr,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    stream = tl.program_id(2)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rank = tl.arange(0, R)
    hidden = tl.load(
        Hidden + (stream * T + rows[:, None]) * R + rank[None, :], rows[:, None] < T, 0
    )
    weight = Up + stream * 2 * D * R + cols[None, :] * R + rank[:, None]
    gain = tl.dot(hidden, tl.load(weight, cols[None, :] < D, 0))
    forget = tl.dot(hidden, tl.load(weight + D * R, cols[None, :] < D, 0))
    offsets = rows[:, None] * D + cols[None, :]
    mask = (rows[:, None] < T) & (cols[None, :] < D)
    dest = tl.load(Dest + stream * dest_stride + offsets, mask, 0)
    message = tl.load(Message + stream * T * D + offsets, mask, 0)
    mixed = (1.0 - tldevice.tanh(forget)) * dest + tldevice.tanh(gain) * message
    tl.store(Mixed + stream * T * D + offsets, mixed, mask)


@triton.jit
def _stream_rms_kernel(
    Mixed, Weight, Out, T, weight_stride, eps, D: tl.constexpr, BLOCK: tl.constexpr
):
    stream = tl.program_id(0)
    row = stream * T + tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    x = tl.load(Mixed + row * D + cols, cols < D, 0)
    rstd = rsqrt(tl.div_rn(tl.sum(x * x), D) + eps)
    weight = tl.load(Weight + stream * weight_stride + cols, cols < D, 0).to(tl.float32)
    tl.store(Out + row * D + cols, x * rstd * weight, cols < D)


def hopper_blend(layer, streams, dest, message, norm_weight, norm_eps):
    """Consume both rank-64 Tensor Core results before spilling a single FP32 mix.

    A 16-row tile leaves enough column blocks to occupy H20 even at decode.
    Preserve the BF16 down projection, separate FP32 multiply/add rounding
    and native eight-warp RMS reduction across the entire hidden row.
    """
    if message.shape[1] > 1024:
        return type(layer).blend(layer, streams, dest, message, norm_weight, norm_eps)
    pair = pair_rms_norm(dest, message)
    hidden = torch.bmm(pair, layer.controller_down[streams].transpose(1, 2))
    up = layer.controller_gain_forget[streams]
    s, t, d = message.shape
    mixed = torch.empty_like(message)
    out = torch.empty_like(message, dtype=torch.bfloat16)
    if t:
        _up_mix_kernel[(triton.cdiv(t, 16), triton.cdiv(d, 32), s)](
            hidden,
            up,
            dest,
            message,
            mixed,
            t,
            dest.stride(0),
            d,
            hidden.shape[-1],
            16,
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _stream_rms_kernel[(s, t)](
            mixed,
            norm_weight,
            out,
            t,
            norm_weight.stride(0),
            norm_eps,
            d,
            triton.next_power_of_2(d),
            num_warps=8,
            enable_fp_fusion=False,
        )
    return out


def project_streams(attn, inputs):
    """Batch independent K/V products using the adjacent live rows of qkvr.

    The global layers also have two 32-column tap projections. Stacking
    their live weights keeps in-place checkpoint updates visible to graphs.
    The input already contains the K and V streams consecutively.
    """
    xq, xk, xv = inputs.unbind()
    if not getattr(attn, "_rlt_batched_kv", False) or xq.shape[0] > _kv_row_limit(attn):
        return (
            *attn._project(xq, xk, xv),
            attn.k_sconv.dynamic_taps(xk),
            attn.v_sconv.dynamic_taps(xv),
        )

    weight = attn.qkvr.weight
    q_width = sum(attn.split_sizes[:4])
    kv_width = attn.split_sizes[4]
    q_side = linear(xq, weight[: sum(attn.q_side_splits)])
    add_linear_lora(attn.qkvr, q_side, xq, range(4))
    kv_weight = weight.narrow(0, q_width, 2 * kv_width).view(2, kv_width, -1)
    k, v = torch.bmm(inputs[1:], kv_weight.transpose(1, 2)).unbind()
    add_linear_lora(attn.qkvr, k, xk, [4])
    add_linear_lora(attn.qkvr, v, xv, [5])
    kt = vt = None
    if not attn.is_local:
        taps = torch.stack((attn.k_sconv.weight_proj, attn.v_sconv.weight_proj))
        kt, vt = torch.bmm(inputs[1:], taps.transpose(1, 2)).unbind()
    return *q_side.split(attn.q_side_splits, dim=-1)[:4], k, v, kt, vt


def _kv_row_limit(attn):
    # Independent static K/V GEMMs fill the device at tall M. Global
    # attention still amortizes the two short tap projections at prefill.
    return 256 if attn.is_local else 1024


def _recurrent_attention(layer, positions, inputs, tau, out=None, pass_idx=0):
    if pass_idx == 0 or positions.numel() > _kv_row_limit(layer.attn):
        return type(layer).attention(layer, positions, inputs, tau, out, pass_idx)
    attn = layer.attn
    q, r, gate, sinks, k, v, kt, vt = project_streams(attn, inputs)
    output = torch.empty_like(gate, dtype=q.dtype, memory_format=torch.contiguous_format)
    attn._attention(
        positions,
        q,
        r,
        gate,
        sinks,
        k,
        v,
        kt,
        vt,
        None if layer.is_local else tau,
        output,
        pass_idx,
    )
    projected = linear(output, attn.wo_ud.weight, out)
    add_linear_lora(attn.wo_ud, projected, output)
    return projected


def bind_recurrent_kernels(layer):
    """Install before graph capture, for the checkpoint geometry measured on H20."""
    if (
        layer.controller_down.shape[1:] != (64, 4608)
        or layer.controller_down.dtype != torch.bfloat16
        or layer.attn.num_kv_heads != 8
    ):
        return
    layer.blend = MethodType(hopper_blend, layer)
    layer.attn._rlt_batched_kv = True
    layer.attention = MethodType(_recurrent_attention, layer)
