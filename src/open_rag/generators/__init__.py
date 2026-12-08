"""LLM Generator plugins (Phase 2A drafting; reused in Phase 2B playground & judge)."""

from __future__ import annotations

from open_rag.generators.ollama import OllamaGenerator
from open_rag.generators.openai import OpenAIGenerator, OpenRouterGenerator

__all__ = ["OllamaGenerator", "OpenAIGenerator", "OpenRouterGenerator"]
