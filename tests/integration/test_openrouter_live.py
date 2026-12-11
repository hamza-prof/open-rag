"""Opt-in live OpenRouter integration tests (Stage 3.2).

Validates ``OpenRouterEmbedder`` (``nvidia/nemotron-3.5-embed-1b:free``) and
``OpenRouterGenerator`` (``openrouter/free``) against OpenRouter's real API.

Run explicitly:
    pytest tests/integration/test_openrouter_live.py -m openrouter
"""

from __future__ import annotations

import pytest

from open_rag.config.models import OpenRouterEmbedderConfig, OpenRouterGeneratorConfig
from open_rag.embedders.base import resolve_api_key
from open_rag.embedders.openai import OpenRouterEmbedder
from open_rag.generators.openai import OpenRouterGenerator

pytestmark = [pytest.mark.openrouter, pytest.mark.integration]


def _require_openrouter_key() -> str:
    key = resolve_api_key(None, "OPENROUTER_API_KEY")
    if not key:
        pytest.skip("OPENROUTER_API_KEY not configured in environment or .env")
    return key


async def test_openrouter_embedder_live() -> None:
    _require_openrouter_key()
    emb = OpenRouterEmbedder(OpenRouterEmbedderConfig())
    vecs = await emb.embed(
        [
            "Qdrant stores high-dimensional embedding vectors with HNSW indexing.",
            "OpenRAG performs deterministic incremental ingestion.",
        ]
    )
    assert len(vecs) == 2
    assert all(v.embed_dims == 2048 and len(v.values) == 2048 for v in vecs)
    assert all(v.embed_model.startswith("openrouter:") for v in vecs)


async def test_openrouter_generator_live() -> None:
    _require_openrouter_key()
    gen = OpenRouterGenerator(OpenRouterGeneratorConfig(temperature=0.0))
    reply = await gen.generate("Reply with one word: READY", max_tokens=256)
    assert reply.strip()
