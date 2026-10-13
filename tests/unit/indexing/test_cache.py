"""Task M10: SQLite-backed ``EmbeddingCache`` (edge 5.8 backend)."""

from __future__ import annotations

import pytest

from open_rag.embedders.base import EmbeddingCache, _embed
from open_rag.indexing.state import SQLiteStateStore


@pytest.fixture
def store(tmp_path):
    s = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield s
    finally:
        s.close()


async def test_cache_roundtrip(store) -> None:
    cache = store.embedding_cache()
    await cache.put("fake:v1", "h1", [0.1, 0.2, 0.3])
    assert await cache.get("fake:v1", "h1") == [0.1, 0.2, 0.3]
    assert await cache.get("fake:v1", "unknown") is None


async def test_cache_key_collision_wrong_model(store) -> None:
    # Same content hash embedded under a different model_version must MISS (models differ).
    cache = store.embedding_cache()
    await cache.put("fake:v1", "h1", [0.1, 0.2])
    assert await cache.get("fake:v2", "h1") is None


async def test_cache_overwrite_same_key_takes_latest(store) -> None:
    cache = store.embedding_cache()
    await cache.put("fake:v1", "h1", [0.1, 0.2])
    await cache.put("fake:v1", "h1", [0.9, 0.9])
    assert await cache.get("fake:v1", "h1") == [0.9, 0.9]


async def test_cache_satisfies_embedding_cache_protocol(store) -> None:
    cache = store.embedding_cache()
    assert isinstance(cache, EmbeddingCache)  # runtime_checkable protocol check (M8's seam)


async def test_cache_used_by_shared_embed_machinery(store) -> None:
    # Edge 5.8 unit-level against the REAL machinery: identical texts send once (dedupe) and
    # repeated runs with the same model_version + text hit the cache, never the wire.
    sent: list[list[str]] = []

    async def send_batch(texts: list[str]) -> list[list[float]]:
        sent.append(list(texts))
        return [[0.5, 0.5] for _ in texts]

    cache = store.embedding_cache()
    first = await _embed(
        ["t1"], send_batch=send_batch, model_version="fake:v1", dim=2, batch_size=8, cache=cache
    )
    assert sent == [["t1"]]  # miss -> wire
    second = await _embed(
        ["t1"], send_batch=send_batch, model_version="fake:v1", dim=2, batch_size=8, cache=cache
    )
    assert sent == [["t1"]]  # cache hit -> no second call
    assert [vec.values for vec in first + second] == [[0.5, 0.5], [0.5, 0.5]]
