"""CPU checkpoint schema for the supported recurrent models."""

from vllm_rlt.core.loop import LoopLayout


def model_layout(model_config) -> LoopLayout:
    text = model_config.hf_text_config
    if text.model_type == "ouro":
        return LoopLayout(text.total_ut_steps, False, False, True, early_exit=True)
    loop = getattr(text, "loop_config", None)
    if loop and hasattr(text, "num_loop_passes"):
        return LoopLayout(text.num_loop_passes, True, True, loop["is_varloop"])
    raise ValueError(f"the rlt scheduler does not support model type {text.model_type!r}")


def shares_pass_cache(model_config) -> bool:
    return getattr(model_config.hf_text_config, "loop_share_cache", False)


def layer_costs(model_config) -> tuple[int, int]:
    """Weight-bearing layers per recurrent pass and per combined boundary."""
    text = model_config.hf_text_config
    loop = text.loop_config
    core = loop["core_end"] - loop["core_start"]
    return core, text.num_hidden_layers - core


def validate_model_options(layout: LoopLayout, options) -> None:
    if options.silu_and_mul and not layout.early_exit:
        raise ValueError("rlt_silu_and_mul requires an Ouro model")
