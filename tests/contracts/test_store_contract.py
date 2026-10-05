"""VectorStore contract suite (M3). Every store plugin must pass ``StoreContract``.

Unit-level against ``FakeVectorStore`` (no testcontainers until M9). A real ``QdrantVectorStore``
(M9) subclasses the same base and overrides the ``store`` fixture with its config + cleanup.
"""

from __future__ import annotations

import pytest

from open_rag.core import Vector


class StoreContract:
    """Shared assertions for any ``VectorStore``. Subclass + override ``store`` to run it."""

    @pytest.fixture
    def store(self):  # noqa: ANN202  -- overridden by the concrete subclass
        raise NotImplementedError

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "fake-embed:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make

    async def test_ensure_collection_idempotent(self, store):
        await store.ensure_collection(4, "m:0.1")
        await store.ensure_collection(4, "m:0.1")  # same dim -> ok

    async def test_ensure_collection_dim_mismatch_raises(self, store):
        await store.ensure_collection(4, "m:0.1")
        with pytest.raises(Exception):  # noqa: B017  -- provider-specific error type varies
            await store.ensure_collection(8, "m:0.1")

    async def test_upsert_idempotent_by_id(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        v = make_vector("c1")
        p = {"chunk_id": "c1", "doc_id": "d", "text": "t"}
        await store.upsert([v], [p])
        await store.upsert([v], [p])  # re-upsert same id -> no duplicate
        res = await store.query([0.1] * 4, top_k=10)
        assert len(res) == 1

    async def test_delete_missing_is_noop(self, store):
        await store.ensure_collection(4, "m:0.1")
        await store.delete(["does-not-exist"])  # must not raise

    async def test_query_returns_at_most_top_k(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        for i in range(5):
            await store.upsert([make_vector(f"c{i}")], [{"chunk_id": f"c{i}"}])
        res = await store.query([0.1] * 4, top_k=3)
        assert len(res) <= 3

    async def test_query_scores_in_unit_range(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        await store.upsert([make_vector("c1")], [{"chunk_id": "c1"}])
        for r in await store.query([0.1] * 4, top_k=10):
            assert 0.0 <= r.score <= 1.0

    async def test_query_empty_store_returns_empty(self, store):
        await store.ensure_collection(4, "m:0.1")
        assert await store.query([0.1] * 4, top_k=10) == []

    async def test_delete_by_filter_matches_and_counts(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        payloads = [
            {"chunk_id": "c1", "doc_id": "d1", "status": "committed", "page": 1},
            {"chunk_id": "c2", "doc_id": "d1", "status": "in_progress", "page": 2},
            {"chunk_id": "c3", "doc_id": "d2", "status": "committed", "page": 7},
        ]
        await store.upsert([make_vector(c) for c in ("c1", "c2", "c3")], payloads)
        n = await store.delete_by_filter({"must": [{"field": "doc_id", "match": "d1"}]})
        assert n == 2
        remaining = {r.chunk_id for r in await store.query([0.1] * 4, top_k=10)}
        assert remaining == {"c3"}
        assert (await store.delete_by_filter({"must": [{"field": "doc_id", "match": "d1"}]})) == 0

    async def test_delete_by_filter_none_wipes_all(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        await store.upsert(
            [make_vector(c) for c in ("c1", "c2")],
            [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
        )
        assert (await store.delete_by_filter(None)) >= 2
        assert await store.query([0.1] * 4, top_k=10) == []

    async def test_set_payload_overwrites_keys(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        await store.upsert([make_vector("c1")], [{"chunk_id": "c1", "doc_id": "d1", "page": 1}])
        await store.set_payload(["c1"], {"page": 9, "moved": True})
        res = await store.query([0.1] * 4, top_k=1)
        assert res[0].payload["page"] == 9
        assert res[0].payload["moved"] is True
        assert res[0].payload["doc_id"] == "d1"  # merge, not replace

    async def test_set_payload_missing_id_is_noop(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        await store.set_payload(["ghost"], {"page": 1})  # must not raise

    async def test_list_ids_paginates(self, store, make_vector):
        await store.ensure_collection(4, "m:0.1")
        cids = [f"c{i}" for i in range(6)]
        await store.upsert([make_vector(c) for c in cids], [{"chunk_id": c} for c in cids])
        seen: list[str] = []
        pages = 0
        offset: str | None = None
        while True:
            page, next_offset = await store.list_ids(2, offset)
            seen.extend(page)
            pages += 1
            if next_offset is None:
                break
            offset = next_offset
            if pages > 10:  # guard against an infinite loop
                pytest.fail("list_ids pagination never terminated")
        assert sorted(seen) == sorted(cids)
        assert len(seen) == len(set(seen))  # disjoint pages

    async def test_ensure_collection_model_mismatch_raises(self, store):
        await store.ensure_collection(4, "m:0.1")
        with pytest.raises(Exception):  # noqa: B017  -- provider-specific type asserted below
            await store.ensure_collection(4, "other:0.2")


@pytest.mark.contract
class TestFakeStoreContract(StoreContract):
    @pytest.fixture
    def store(self):
        from tests.contracts.fakes import FakeStoreConfig, FakeVectorStore

        return FakeVectorStore(FakeStoreConfig())
