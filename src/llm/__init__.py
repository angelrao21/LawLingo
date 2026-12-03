"""
src/llm/ - LLM-Based Legal Search Pipeline for LawLingo.

Independent, parallel pipeline combining Hybrid Retrieval with Grounded LLM Generation.
Supports Gemini, OpenAI, Groq, Anthropic, and OpenAI-compatible endpoints with strict
anti-hallucination guardrails and automated fallback.
"""

from src.llm.client import LLMClient, LLMResponse, LLMProviderConfig
from src.llm.prompt_builder import LegalPromptBuilder
from src.llm.pipeline import LLMSearchPipeline

__all__ = [
    "LLMClient",
    "LLMResponse",
    "LLMProviderConfig",
    "LegalPromptBuilder",
    "LLMSearchPipeline",
]

