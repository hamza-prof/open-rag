"""Unit tests for SQLiteEvalCache and CachedEmbedder."""

from __future__ import annotations

from pathlib import Path

from open_rag.config.models import FakeEmbedderConfig
from open_rag.eval.cache import CachedEmbedder, SQLiteEvalCache
from open_rag.interfaces.embedder import EmbedderProtocol
from tests.contracts.fakes import FakeEmbedder


async def test_eval_cache_hits_misses_persistence_and_dim_isolation(tmp_path: Path) -> None:
    db_path = tmp_path / ".openrag" / "eval_cache.db"
    base_e8 = FakeEmbedder(FakeEmbedderConfig(dim=8, model_version="m:1"))

    with SQLiteEvalCache(db_path) as cache:
        wrapped = CachedEmbedder(base_e8, cache=cache)
        assert isinstance(wrapped, EmbedderProtocol)

        # First call: 2 unique texts -> 2 misses
        vecs1 = await wrapped.embed(["alpha", "beta", "alpha"])
        assert len(vecs1) == 3
        assert vecs1[0].values == vecs1[2].values
        assert wrapped.misses == 2
        assert wrapped.hits == 0

        # Second call in same session: 0 misses
        wrapped.reset_counts()
        vecs2 = await wrapped.embed(["alpha", "beta"])
        assert [v.values for v in vecs2] == [vecs1[0].values, vecs1[1].values]
        assert wrapped.misses == 0
        assert wrapped.hits == 2

    # Re-open from disk -> still hits, and state.db is never created
    assert not (tmp_path / ".openrag" / "state.db").exists()
    with SQLiteEvalCache(db_path) as cache2:
        wrapped2 = CachedEmbedder(base_e8, cache=cache2)
        vecs3 = await wrapped2.embed(["alpha", "beta"])
        assert [v.values for v in vecs3] == [vecs1[0].values, vecs1[1].values]
        assert wrapped2.misses == 0
        assert wrapped2.hits == 2

        # Different dim for same model_version must miss cleanly instead of colliding
        base_e4 = FakeEmbedder(FakeEmbedderConfig(dim=4, model_version="m:1"))
        wrapped_dim4 = CachedEmbedder(base_e4, cache=cache2)
        vecs4 = await wrapped_dim4.embed(["alpha"])
        assert len(vecs4[0].values) == 4
        assert wrapped_dim4.misses == 1
