"""OllamaEmbedder behavior (M8) — offline via MockTransport; live coverage in tests/integration."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from open_rag.config.models import OllamaEmbedderConfig
from open_rag.core import ids
from open_rag.embedders import EmbeddingDimensionError
from open_rag.embedders.ollama import _NUM_CTX, _SEED, OllamaEmbedder
from tests.unit.embedders._fakes import FakeCache, deterministic_values, mk_ollama_client

_TEXTS = ["alpha", "beta", "gamma"]


def _embedder(calls: list[dict[str, Any]], **kw: Any) -> OllamaEmbedder:
    cfg = OllamaEmbedderConfig(**{k: v for k, v in kw.items() if k not in ("cache",)})
    return OllamaEmbedder(cfg, cache=kw.get("cache"), client=mk_ollama_client(calls, dim=cfg.dim))


async def test_request_shape() -> None:
    calls: list[dict[str, Any]] = []
    embedder = _embedder(calls)
    await embedder.embed(_TEXTS)
    assert len(calls) == 1
    body = calls[0]
    assert body["model"] == "nomic-embed-text"
    assert body["input"] == _TEXTS
    assert body["truncate"] is True  # edge 5.3: oversize truncated server-side
    assert body["options"] == {"seed": _SEED, "num_ctx": _NUM_CTX}


async def test_vectors_deterministic_and_stamped() -> None:
    calls_a: list[dict[str, Any]] = []
    calls_b: list[dict[str, Any]] = []
    out_a = await _embedder(calls_a).embed(_TEXTS)
    out_b = await _embedder(calls_b).embed(_TEXTS)
    assert [v.values for v in out_a] == [v.values for v in out_b]  # edge 5.9
    for vec in out_a:
        assert vec.embed_dims == 768
        assert vec.embed_model == "ollama:nomic-embed-text"
        assert vec.chunk_id == ""


async def test_dim_mismatch_raises() -> None:
    def respond(_count: int, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200, json={"embeddings": [deterministic_values(t, 7) for t in body["input"]]}
        )

    calls: list[dict[str, Any]] = []
    cfg = OllamaEmbedderConfig(dim=8)
    embedder = OllamaEmbedder(cfg, client=mk_ollama_client(calls, dim=8, respond=respond))
    with pytest.raises(EmbeddingDimensionError):
        await embedder.embed(["one"])


async def test_batching_respects_max_inputs() -> None:
    calls: list[dict[str, Any]] = []
    texts = [f"t{i}" for i in range(200)]
    out = await _embedder(calls).embed(texts)
    assert len(calls) == 4  # ceil(200 / 64)
    assert out[199].values == deterministic_values("t199", 768)  # last position populated


async def test_empty_list_no_call() -> None:
    calls: list[dict[str, Any]] = []
    out = await _embedder(calls).embed([])
    assert out == []
    assert calls == []  # edge 5.1: no API call


async def test_empty_string_returns_vector() -> None:
    calls: list[dict[str, Any]] = []
    out = await _embedder(calls).embed([""])
    assert len(out) == 1  # edge 5.2: provider answer, no error
    assert out[0].embed_dims == 768


async def test_cache_hit_suppresses_call() -> None:
    calls: list[dict[str, Any]] = []
    cache = FakeCache()
    seeded = deterministic_values("alpha", 768)
    cache.seed("ollama:nomic-embed-text", ids.content_hash("alpha"), seeded)
    embedder = _embedder(calls, cache=cache)
    out = await embedder.embed(["alpha", "beta"])
    assert calls[0]["input"] == ["beta"]  # only the miss is sent (edge 5.8)
    assert out[0].values == seeded
    assert cache.hits == 1
