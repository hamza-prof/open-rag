"""Unit + ``StoreContract`` tests for ``PineconeVectorStore`` (offline stub client)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pytest
from pydantic import SecretStr

from open_rag.config.models import PineconeStoreConfig
from open_rag.core import Vector
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores.pinecone import SENTINEL_ID, PineconeVectorStore, transpile_filter
from tests.contracts.test_store_contract import StoreContract


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _eval_pc_filter(flt: dict[str, Any] | None, meta: dict[str, Any]) -> bool:
    if flt is None:
        return True
    if "$and" in flt:
        return all(_eval_pc_filter(sub, meta) for sub in flt["$and"])
    if "$or" in flt:
        return any(_eval_pc_filter(sub, meta) for sub in flt["$or"])
    for field, expr in flt.items():
        if field not in meta:
            if isinstance(expr, dict) and set(expr) <= {"$ne", "$nin"}:
                continue
            return False
        val = meta[field]
        if isinstance(expr, dict):
            for op, target in expr.items():
                if op == "$eq" and val != target:
                    return False
                if op == "$ne" and val == target:
                    return False
                if op == "$in" and val not in target:
                    return False
                if op == "$nin" and val in target:
                    return False
                if op == "$gt" and not (val > target):
                    return False
                if op == "$gte" and not (val >= target):
                    return False
                if op == "$lt" and not (val < target):
                    return False
                if op == "$lte" and not (val <= target):
                    return False
        elif val != expr:
            return False
    return True


@dataclass
class _StubIndexDesc:
    dimension: int
    host: str = "stub-index.pinecone.io"


@dataclass
class _StubVec:
    id: str
    values: list[float]
    metadata: dict[str, Any]


@dataclass
class _StubFetchResp:
    vectors: dict[str, _StubVec]


@dataclass
class _StubListVec:
    id: str


@dataclass
class _StubPagination:
    next: str | None


@dataclass
class _StubListResp:
    vectors: list[_StubListVec]
    pagination: _StubPagination | None


@dataclass
class _StubMatch:
    id: str
    score: float
    metadata: dict[str, Any]


@dataclass
class _StubQueryResp:
    matches: list[_StubMatch]


class _StubPineconeIndex:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.namespaces: dict[str, dict[str, tuple[list[float], dict[str, Any]]]] = {}
        self.fail_next = 0

    def _tick(self) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise TimeoutError("stub pinecone timeout")

    def _ns(self, namespace: str) -> dict[str, tuple[list[float], dict[str, Any]]]:
        return self.namespaces.setdefault(namespace, {})

    def upsert(self, *, vectors: list[dict[str, Any]], namespace: str = "") -> None:
        self._tick()
        ns = self._ns(namespace)
        for v in vectors:
            ns[str(v["id"])] = (list(v["values"]), dict(v.get("metadata") or {}))

    def fetch(self, *, ids: list[str], namespace: str = "") -> _StubFetchResp:
        self._tick()
        ns = self._ns(namespace)
        found = {
            pid: _StubVec(id=pid, values=list(ns[pid][0]), metadata=dict(ns[pid][1]))
            for pid in ids
            if pid in ns
        }
        return _StubFetchResp(vectors=found)

    def delete(self, *, ids: list[str] | None = None, namespace: str = "") -> None:
        self._tick()
        ns = self._ns(namespace)
        if ids is not None:
            for pid in ids:
                ns.pop(pid, None)

    def update(self, *, id: str, set_metadata: dict[str, Any], namespace: str = "") -> None:
        self._tick()
        ns = self._ns(namespace)
        vec, meta = ns[id]
        ns[id] = (vec, {**meta, **set_metadata})

    def list_paginated(
        self,
        *,
        limit: int = 100,
        pagination_token: str | None = None,
        namespace: str = "",
    ) -> _StubListResp:
        self._tick()
        ns = self._ns(namespace)
        ordered = sorted(ns)
        start = int(pagination_token) if pagination_token is not None else 0
        page = ordered[start : start + limit]
        nxt = str(start + limit) if start + limit < len(ordered) else None
        return _StubListResp(
            vectors=[_StubListVec(id=pid) for pid in page],
            pagination=_StubPagination(next=nxt) if nxt is not None else None,
        )

    def query(
        self,
        *,
        vector: list[float],
        top_k: int,
        namespace: str = "",
        filter: dict[str, Any] | None = None,
        include_metadata: bool = True,
    ) -> _StubQueryResp:
        self._tick()
        ns = self._ns(namespace)
        scored = [
            (_cosine_similarity(vector, vec), pid, meta)
            for pid, (vec, meta) in ns.items()
            if _eval_pc_filter(filter, meta)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return _StubQueryResp(
            matches=[
                _StubMatch(id=pid, score=sim, metadata=dict(meta))
                for sim, pid, meta in scored[:top_k]
            ]
        )


class _StubPineconeClient:
    def __init__(self) -> None:
        self.indexes: dict[str, _StubPineconeIndex] = {}

    def has_index(self, name: str) -> bool:
        return name in self.indexes

    def describe_index(self, name: str) -> _StubIndexDesc:
        return _StubIndexDesc(dimension=self.indexes[name].dimension)

    def create_index(
        self, *, name: str, dimension: int, metric: str = "cosine", spec: Any = None
    ) -> None:
        self.indexes[name] = _StubPineconeIndex(dimension=dimension)

    def Index(self, name: str | None = None, *, host: str | None = None) -> _StubPineconeIndex:
        assert name is not None
        return self.indexes[name]


@pytest.mark.contract
class TestPineconeStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> PineconeVectorStore:
        return PineconeVectorStore(
            PineconeStoreConfig(
                api_key=SecretStr("pc-test"),
                index_name="contract-idx",
                namespace="ns1",
            ),
            client=_StubPineconeClient(),
        )

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


def test_pinecone_transpile_filter():
    assert transpile_filter(None) is None
    assert transpile_filter({"must": [{"field": "doc_id", "match": "d1"}]}) == {
        "doc_id": {"$eq": "d1"}
    }
    assert transpile_filter({"must_not": [{"field": "status", "match": ["a", "b"]}]}) == {
        "status": {"$nin": ["a", "b"]}
    }
    assert transpile_filter({"must": [{"field": "page", "range": {"gte": 1, "lte": 5}}]}) == {
        "$and": [{"page": {"$gte": 1}}, {"page": {"$lte": 5}}]
    }
    with pytest.raises(ValueError):
        transpile_filter({"bad": []})


async def test_pinecone_sentinel_hidden_and_gates_and_retry():
    client = _StubPineconeClient()
    store = PineconeVectorStore(
        PineconeStoreConfig(api_key=SecretStr("pc-test"), index_name="docs", namespace="prod"),
        client=client,
    )
    await store.ensure_collection(4, "m:1")
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, "m:1")
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, "m:2")

    idx = client.indexes["docs"]
    assert SENTINEL_ID in idx.namespaces["prod"]
    # Sentinel is never returned by query or list_ids
    assert await store.query([1.0, 0.0, 0.0, 0.0], top_k=10) == []
    ids, nxt = await store.list_ids(10)
    assert ids == [] and nxt is None

    idx.fail_next = 1
    v = Vector(chunk_id="c1", values=[1.0, 0.0, 0.0, 0.0], embed_dims=4, embed_model="m:1")
    await store.upsert([v], [{"chunk_id": "c1", "doc_id": "d1", "tags": ["t1"]}])
    hits = await store.query([1.0, 0.0, 0.0, 0.0], top_k=5)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].payload["tags"] == ["t1"]
    # Sentinel survives delete_by_filter(None) so model gate remains enforced
    deleted = await store.delete_by_filter(None)
    assert deleted == 1
    assert SENTINEL_ID in idx.namespaces["prod"]
