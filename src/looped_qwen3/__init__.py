"""Looped + CSA2 + Engram upcycling architecture built on Qwen/Qwen3-0.6B-Base."""

from .config import Qwen3LoopedCSAEngramConfig
from .model import LoopedCausalLMOutput, Qwen3LoopedCSAEngram

__all__ = [
    "LoopedCausalLMOutput",
    "Qwen3LoopedCSAEngram",
    "Qwen3LoopedCSAEngramConfig",
]
