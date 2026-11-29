"""Native-reduction checks for the H20-3e Ouro kernels."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def ouro_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != "NVIDIA H20-3e":
        pytest.skip("the Ouro reduction kernels are qualified on H20-3e")


@pytest.mark.parametrize("length", [150, 513])
def test_decode_preserves_native_segment_partials_and_output(length):
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention

    from vllm_rlt.models.ouro.attention import decode_attention

    torch.manual_seed(824)
    rows, heads, dim, page = 32, 16, 128, 16
    pages = (length + page - 1) // page
    q = torch.randn((rows, heads, dim), device="cuda", dtype=torch.bfloat16)
    cache = torch.randn((rows * pages, heads, page, 2 * dim), device=q.device, dtype=q.dtype)
    k, v = cache.transpose(1, 2).split(dim, -1)
    table = torch.randperm(rows * pages, device=q.device).int().reshape(rows, pages)
    starts = torch.arange(rows + 1, dtype=torch.int32, device=q.device)
    lengths = length - starts[:-1] % 9
    out = torch.empty_like(q)
    scratch = torch.zeros((rows, heads, 16, dim), device=q.device)
    maxima = torch.zeros((rows, heads, 16), device=q.device)
    sums = torch.zeros_like(maxima)
    unified_attention(
        q,
        k,
        v,
        out,
        starts,
        1,
        lengths,
        length,
        dim**-0.5,
        True,
        (-1, -1),
        table,
        0.0,
        None,
        None,
        None,
        rows,
        16,
        scratch,
        maxima,
        sums,
    )
    expected = tuple(t.clone() for t in (out, scratch, maxima, sums))
    meta = SimpleNamespace(
        seq_lens=lengths,
        query_start_loc=starts,
        block_table=table,
        softmax_segm_output=scratch,
        softmax_segm_max=maxima,
        softmax_segm_expsum=sums,
    )
    for t in (out, scratch, maxima, sums):
        t.fill_(float("nan"))
    decode_attention(q, cache, meta, out, dim**-0.5)
    assert torch.equal(out.view(torch.int16), expected[0].view(torch.int16))
    tiles = (lengths + page - 1) // page
    per_segment = (tiles + 15) // 16
    active = torch.arange(16, device=q.device) < ((tiles + per_segment - 1) // per_segment)[:, None]
    for partial, reference in zip((scratch, maxima, sums), expected[1:], strict=True):
        assert torch.equal(partial.transpose(1, 2)[active], reference.transpose(1, 2)[active])


def test_grouped_down_preserves_native_prompt_rounding():
    from vllm_rlt.models.ouro.projection import batch_down

    torch.manual_seed(825)
    x = torch.randn((32, 128, 5632), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((2048, 5632), device=x.device, dtype=x.dtype)
    expected = torch.cat([torch.nn.functional.linear(row, weight) for row in x])
    result = batch_down(x.flatten(0, 1), weight)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))


def test_residual_norm_rounds_before_the_second_variance():
    from vllm import _custom_ops

    from vllm_rlt.models.ouro.norm import residual_norm

    torch.manual_seed(826)
    x = torch.randn((32, 2048), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    norm = SimpleNamespace(weight=torch.randn_like(x[0]), variance_epsilon=1e-6)
    following = SimpleNamespace(weight=torch.randn_like(x[0]), variance_epsilon=1e-5)
    branch = torch.empty_like(x)
    _custom_ops.rms_norm(branch, x, norm.weight, norm.variance_epsilon)
    expected = branch + residual
    normalized = torch.empty_like(x)
    _custom_ops.rms_norm(normalized, expected, following.weight, following.variance_epsilon)
    result, second = residual_norm(x, residual, norm, following)
    assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(second.view(torch.int16), normalized.view(torch.int16))
