"""Public vLLM registration and model-state imports for Inkling."""

from vllm_rlt.models.inkling.adapter import LoopInklingForConditionalGeneration
from vllm_rlt.models.inkling.metadata import LoopInklingModelState

__all__ = ["LoopInklingForConditionalGeneration", "LoopInklingModelState"]
