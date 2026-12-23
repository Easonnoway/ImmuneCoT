"""Stage 01 clients. GPU dependencies load only when generating new traces."""

from .llm_client import LLMClient
from .vllm_target import CoTResult

__all__ = ["CoTResult", "LLMClient"]
