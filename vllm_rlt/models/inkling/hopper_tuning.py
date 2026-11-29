"""Choose Humming indexed GEMM schedules before Inkling graph capture."""

import json

import torch
from vllm import envs
from vllm.utils.math_utils import cdiv


def _hopper_ranges(humming, name, tuning):
    # At one 64-row tile per expert, uneven routing often starts a nearly empty second tile.
    rows = 64 * humming.num_experts
    smaller = next((c for lo, hi, c in tuning if lo < rows // 2 <= hi), None)
    result = []
    for lo, hi, config in tuning:
        block, warp = config["block_shape"], config["warp_shape"]
        if not config["use_stream_k"] and config["num_ctas_per_sm"] > 2:
            # Each routed row can start at most one M tile. With no K split,
            # two resident CTAs per SM cover even the least concentrated route.
            n_tiles = cdiv(humming.configs[name].shape_n, block[1])
            end = min(hi, 2 * config["num_sms"] // n_tiles)
            if lo < end:
                result.append((lo, end, {**config, "num_ctas_per_sm": 2}))
                lo = end
        if (
            smaller is not None
            and not config["use_stream_k"]
            and not smaller["use_stream_k"]
            and not config["use_f16_accum"]
            and not smaller["use_f16_accum"]
            and lo < min(hi, rows)
            and block[0] == 64
            and smaller["block_shape"][0] < block[0]
            and smaller["block_shape"][1:] == block[1:]
            and smaller["warp_shape"][1:] == warp[1:]
            and smaller["mma_type"] == config["mma_type"]
        ):
            end = min(hi, rows)
            result.append((lo, end, smaller))
            lo = end
        if lo < hi:
            result.append((lo, hi, config))
    return result


def _h20_ranges(tuning, ranges, num_experts, topk, *, nvfp4):
    """Size indexed tiles for skewed routing on a single 78-SM H20.

    Low occupancy needs more column CTAs. Once the mean exceeds one
    assignment per expert, busy experts benefit from additional 8-row
    WGMMA quanta per weight fetch. Retain short tiles through intermediate
    prefill so sparsely visited experts do not round up to a full 64 rows.
    """
    # Bounds count routed assignments, including all eight slots of each token.
    bands = (
        (topk, None),
        (num_experts // 2, (8, 128, 32)),
        (num_experts, None),
        (4 * num_experts, (16, 256, 32)),
        (32 * num_experts, (24, 256, 32)),
        (64 * num_experts, (32, 256, 32)),
    )
    if not nvfp4:
        # Four MXFP8 CODA layers share these density bands. At 16 tokens the
        # faster aggregate tiles slowed individual layers. The middle prefill
        # bands also use the native choice where changing M did not win.
        bands = tuple(
            (tokens * topk, tile)
            for tokens, tile in (
                (1, None),
                (8, (8, 128, 32)),
                (16, None),
                (32, (16, 256, 32)),
                (64, (16, 256, 64)),
                (127, None),
                (192, (32, 256, 32)),
                (384, None),
                (1024, (32, 256, 32)),
            )
        )
    stock = {}
    for _, _, cfg in tuning:
        m, n, k = cfg["block_shape"]
        wm, wn, wk = cfg["warp_shape"]
        if m == wm and not cfg["use_stream_k"] and not cfg["use_f16_accum"]:
            stock[m, n, wn, k, wk, cfg["mma_type"]] = cfg

    result = []
    for lower, upper, original in ranges:
        for end, tile in bands:
            if lower >= end:
                continue
            config = original
            if tile and not original["use_stream_k"] and not original["use_f16_accum"]:
                k, wk = original["block_shape"][2], original["warp_shape"][2]
                candidate = stock.get((*tile, k, wk, original["mma_type"]))
                if candidate is not None:
                    config = candidate
                if (
                    nvfp4
                    and candidate is not None
                    and tile == (8, 128, 32)
                    and config["num_stages"] == 4
                ):
                    # Halving N leaves shared memory for one more weight
                    # prefetch without sacrificing the three resident CTAs.
                    config = {**config, "num_stages": 5}
            stop = min(upper, end)
            result.append((lower, stop, config))
            lower = stop
            if lower == upper:
                break
        if lower < upper:
            result.append((lower, upper, original))
    return result


def _supports_nvfp4_pipeline(humming):
    try:
        from humming.config import TuningConfig
    except ImportError:
        return False
    fields = getattr(TuningConfig, "__dataclass_fields__", {})
    if not {"use_warp_spec", "use_tma", "use_tma_bs2"} <= fields.keys():
        return False
    return torch.cuda.get_device_name(humming.locks.device) == "NVIDIA H20-3e" and all(
        getattr(c, "sm_version", None) == 90
        and getattr(getattr(c, "a_dtype", None), "dtype_str", None) == "bfloat16"
        and getattr(getattr(c, "b_dtype", None), "dtype_str", None) == "float4e2m1"
        for c in humming.configs.values()
    )


def _nvfp4_pipeline(config, lo, hi, num_experts, topk, width):
    block, warp = config["block_shape"], config["warp_shape"]
    m, n, k = block
    if (
        config["mma_type"] != "wgmma"
        or config["use_stream_k"]
        or config["use_f16_accum"]
        or k != 64
        or tuple(warp) != (m, 32, k)
        or config.get("num_sms") != 78
        or config.get("num_stages") != 4
        or config.get("use_tma_a") is not False
        or config.get("use_tma_c") is not False
    ):
        return config
    if hi == topk and (m, n) == (8, 128) and config.get("num_ctas_per_sm") == 2:
        # Eight distinct experts each need one M tile. Size the persistent grid
        # for exactly their 144 output tiles and prefetch a fifth weight stage.
        tiles = topk * cdiv(width, n)
        return {**config, "num_sms": cdiv(tiles, 4), "num_ctas_per_sm": 4, "num_stages": 5}
    if (
        lo < num_experts
        or hi > 1024 * topk
        or m not in (16, 24, 32)
        or n != 256
        or config.get("num_ctas_per_sm") != 3
    ):
        return config
    # A producer warpgroup stages packed weights while the consumers dequantize
    # and issue the same BF16 WGMMA sequence. Indexed A and C stay indirect.
    if m <= 24:
        return {**config, "use_warp_spec": True, "use_tma": True, "use_tma_bs2": False}
    return {**config, "use_warp_spec": True}


def tune_humming_experts(experts, *, h20):
    humming = getattr(experts, "humming", None)
    if envs.VLLM_BATCH_INVARIANT or humming is None:
        return False
    try:
        from vllm.models.inkling2.nvidia.ops.moe_sm90 import HummingExperts
    except ImportError:
        return False

    if not isinstance(humming, HummingExperts) or experts.ep_size != 1:
        return False
    tune_indexed = (
        h20
        and experts.topk == 8
        and humming.num_experts == 128
        and experts.shapes == ((2304, 2304), (2304, 1152))
    )
    pipeline = tune_indexed and experts.nvfp4 and _supports_nvfp4_pipeline(humming)
    for name, tuning in humming.tunings.items():
        ranges = _hopper_ranges(humming, name, tuning)
        if tune_indexed:
            ranges = _h20_ranges(
                tuning, ranges, humming.num_experts, experts.topk, nvfp4=experts.nvfp4
            )
        if pipeline:
            width = humming.configs[name].shape_n
            ranges = [
                (lo, hi, _nvfp4_pipeline(config, lo, hi, humming.num_experts, experts.topk, width))
                for lo, hi, config in ranges
            ]
        # The sorter and GEMM consume different representations of the same M tile.
        humming.tunings[name] = ranges
        humming.tuning_strs[name] = json.dumps(ranges)
    return tune_indexed
