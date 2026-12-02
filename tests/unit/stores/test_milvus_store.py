"""Unit + ``StoreContract`` tests for ``MilvusVectorStore`` (offline stub client)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from open_rag.config.models import MilvusStoreConfig
from open_rag.core import Vector
from open_rag.stores._base import matches_filter
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores.milvus import MilvusVectorStore, transpile_filter
from tests.contracts.test_store_contract import StoreContract


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class _StubMilvusClient:
    """In-memory stub mimicking ``pymilvus.MilvusClient`` methods."""

    def __init__(self) -> None:
        self.cols: dict[str, dict[str, Any]] = {}
        self.fail_next = 0
        self._last_filter: dict[str, Any] | None = None

    def _tick(self) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise TimeoutError("stub milvus timeout")

    def has_collection(self, collection_name: str) -> bool:
        self._tick()
        return collection_name in self.cols

    def describe_collection(self, collection_name: str) -> dict[str, Any]:
        self._tick()
        col = self.cols[collection_name]
        return {
            "collection_name": collection_name,
            "description": col["description"],
            "fields": [
                {"name": "id", "type": "VARCHAR"},
                {"name": "vector", "type": "FLOAT_VECTOR", "params": {"dim": col["dim"]}},
            ],
        }

    def create_collection(
        self,
        *,
        collection_name: str,
        dimension: int,
        metric_type: str = "COSINE",
        id_type: str = "string",
        max_length: int = 64,
        description: str = "",
        consistency_level: str = "Strong",
        **kwargs: Any,
    ) -> None:
        self._tick()
        self.cols[collection_name] = {
            "dim": dimension,
            "metric_type": metric_type,
            "description": description,
            "rows": {},
        }

    def upsert(self, *, collection_name: str, data: list[dict[str, Any]]) -> dict[str, Any]:
        self._tick()
        rows = self.cols[collection_name]["rows"]
        for row in data:
            rows[str(row["id"])] = dict(row)
        return {"upsert_count": len(data)}

    def delete(
        self,
        *,
        collection_name: str,
        ids: list[str] | None = None,
        filter: str | None = None,
    ) -> dict[str, Any]:
        self._tick()
        rows = self.cols[collection_name]["rows"]
        if ids is not None:
            removed = 0
            for pid in ids:
                if pid in rows:
                    del rows[pid]
                    removed += 1
            return {"delete_count": removed}
        filt = self._last_filter
        doomed = [pid for pid, row in rows.items() if matches_filter(filt, row)]
        for pid in doomed:
            del rows[pid]
        return {"delete_count": len(doomed)}

    def get(self, *, collection_name: str, ids: list[str]) -> list[dict[str, Any]]:
        self._tick()
        rows = self.cols[collection_name]["rows"]
        return [dict(rows[pid]) for pid in ids if pid in rows]

    def query(
        self,
        *,
        collection_name: str,
        filter: str = "",
        output_fields: list[str] | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        self._tick()
        rows = self.cols[collection_name]["rows"]
        ordered = sorted(rows.items())
        if filter.startswith('id > "') and filter.endswith('"'):
            cursor = filter[len('id > "') : -1]
            ordered = [(pid, r) for pid, r in ordered if pid > cursor]
        elif filter and filter != 'id != ""':
            ordered = [(pid, r) for pid, r in ordered if matches_filter(self._last_filter, r)]
        return [dict(r) for _, r in ordered[:limit]]

    def search(
        self,
        *,
        collection_name: str,
        data: list[list[float]],
        limit: int,
        filter: str = "",
        output_fields: list[str] | None = None,
    ) -> list[list[dict[str, Any]]]:
        self._tick()
        rows = self.cols[collection_name]["rows"]
        q = data[0]
        filt = self._last_filter if filter else None
        scored = [
            (_cosine_similarity(q, row["vector"]), pid, row)
            for pid, row in rows.items()
            if matches_filter(filt, row)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            [
                {
                    "id": pid,
                    "distance": sim,
                    "entity": {k: v for k, v in row.items() if k not in ("id", "vector")},
                }
                for sim, pid, row in scored[:limit]
            ]
        ]


class _TestableMilvusStore(MilvusVectorStore):
    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        if isinstance(self._client, _StubMilvusClient):
            self._client._last_filter = filter
        return await super().delete_by_filter(filter)

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[Any]:
        if isinstance(self._client, _StubMilvusClient):
            self._client._last_filter = filter
        return await super().query(vector, top_k, filter=filter)


@pytest.mark.contract
class TestMilvusStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> MilvusVectorStore:
        return _TestableMilvusStore(
            MilvusStoreConfig(collection="contract"),
            client=_StubMilvusClient(),
        )

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


def test_milvus_transpile_filter():
    assert transpile_filter(None) == ""
    expr = transpile_filter(
        {
            "must": [
                {"field": "doc_id", "match": "d1"},
                {"field": "page", "range": {"gte": 2, "lte": 10}},
            ],
            "must_not": [{"field": "status", "match": ["deleted", "failed"]}],
            "should": [{"field": "section", "match": "intro"}],
        }
    )
    assert 'doc_id == "d1"' in expr
    assert "page >= 2" in expr and "page <= 10" in expr
    assert 'not (status in ["deleted", "failed"])' in expr
    assert 'section == "intro"' in expr

    with pytest.raises(ValueError):
        transpile_filter({"must": [{"field": "bad field!", "match": "x"}]})


async def test_milvus_gates_and_retry():
    client = _StubMilvusClient()
    store = _TestableMilvusStore(MilvusStoreConfig(collection="docs"), client=client)
    await store.ensure_collection(4, "m:1")
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, "m:1")
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, "m:2")

    client.fail_next = 1
    v = Vector(chunk_id="c1", values=[1.0, 0.0, 0.0, 0.0], embed_dims=4, embed_model="m:1")
    await store.upsert([v], [{"chunk_id": "c1", "doc_id": "d1"}])
    hits = await store.query([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1 and hits[0].score == pytest.approx(1.0)
