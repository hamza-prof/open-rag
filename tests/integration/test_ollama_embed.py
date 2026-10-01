"""Live-Ollama embedder integration (M8) — real ``/api/embed``, skippable without Ollama.

Proves the offline-mocked behaviors against real model weights: the stamped dims
(nomic-embed-text → 768), the seeded determinism that Decision C claims (edge 5.9 live),
and the server-side truncation that keeps oversize inputs to the token ceiling (edge 5.3
live). CI installs ``[dev]`` only and has no Ollama — every test skips cleanly instead
(``pytest -m "not ollama"`` count is unaffected).
"""

from __future__ import annotations

import pytest

from open_rag.config.models import OllamaEmbedderConfig
from open_rag.embedders.ollama import OllamaEmbedder

pytestmark = [pytest.mark.integration, pytest.mark.ollama]

_MODEL = "nomic-embed-text"  # the project's primary local embedding model


async def _live_embedder() -> OllamaEmbedder:
    """Default-config ``OllamaEmbedder`` — no injected client/cache — or a clean skip."""
    embedder = OllamaEmbedder(OllamaEmbedderConfig(model=_MODEL))
    try:
        await embedder.embed(["ping"])  # daemon up + model pulled, one real probe
    except Exception as exc:  # pragma: no cover — no daemon is the CI norm
        pytest.skip(f"Ollama unavailable: {exc}")
    return embedder


async def test_live_dims_and_stamps():
    embedder = await _live_embedder()
    out = await embedder.embed(["hello", "world"])
    assert len(out) == 2
    for vec in out:
        assert vec.embed_dims == embedder.dim  # edge 5.6 config-owner, live at 768
        assert vec.embed_model == f"ollama:{_MODEL}"


async def test_live_determinism_across_instances():
    # edge 5.9 live: fresh instances, same texts → byte-equal vectors (seed pinned)
    a = await (await _live_embedder()).embed(["determinism probe"])
    b = await (await _live_embedder()).embed(["determinism probe"])
    assert [v.values for v in a] == [v.values for v in b]


async def test_live_long_input_truncates():
    # edge 5.3 live: a >8191-token input must not error; truncation is server-side
    embedder = await _live_embedder()
    out = await embedder.embed(["word " * 20000])
    assert len(out) == 1
    assert out[0].embed_dims == embedder.dim
