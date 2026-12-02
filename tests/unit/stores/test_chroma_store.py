"""Unit + ``StoreContract`` tests for ``ChromaVectorStore`` (offline stub client)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from open_rag.config.models import ChromaStoreConfig
from open_rag.core import Vector
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores.chroma import ChromaVectorStore, transpile_filter
from tests.contracts.test_store_contract import StoreContract


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return 1.0 - (dot / (na * nb))


def _eval_where(where: dict[str, Any] | None, meta: dict[str, Any]) -> bool:
    if where is None:
        return True
    if "$and" in where:
        return all(_eval_where(sub, meta) for sub in where["$and"])
    if "$or" in where:
        return any(_eval_where(sub, meta) for sub in where["$or"])
    for field, expr in where.items():
        if field not in meta:
            # $ne / $nin match missing or unequal fields cleanly; others fail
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


class _StubChromaCollection:
    def __init__(self, name: str, metadata: dict[str, Any] | None) -> None:
        self.name = name
        self.metadata = dict(metadata) if metadata is not None else None
        self.records: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.calls: dict[str, int] = {}
        self.fail_next: dict[str, int] = {}

    def _note(self, op: str) -> None:
        if self.fail_next.get(op, 0) > 0:
            self.fail_next[op] -= 1
            raise TimeoutError(f"stub transient failure in {op}")
        self.calls[op] = self.calls.get(op, 0) + 1

    def modify(self, metadata: dict[str, Any] | None = None) -> None:
        self._note("modify")
        if metadata is not None:
            merged = dict(self.metadata or {})
            merged.update(metadata)
            self.metadata = merged

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self._note("upsert")
        for pid, emb, meta in zip(ids, embeddings, metadatas, strict=True):
            self.records[pid] = (list(emb), dict(meta))

    def delete(
        self,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> None:
        self._note("delete")
        if ids is not None:
            for pid in ids:
                self.records.pop(pid, None)
            return
        doomed = [pid for pid, (_, m) in self.records.items() if _eval_where(where, m)]
        for pid in doomed:
            self.records.pop(pid, None)

    def get(
        self,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
        limit: int | None = None,
        offset: int | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        self._note("get")
        if ids is not None:
            matched = [(pid, self.records[pid]) for pid in ids if pid in self.records]
        else:
            matched = [
                (pid, rec)
                for pid, rec in sorted(self.records.items())
                if _eval_where(where, rec[1])
            ]
        start = offset or 0
        if limit is not None:
            matched = matched[start : start + limit]
        elif start:
            matched = matched[start:]
        out: dict[str, Any] = {"ids": [pid for pid, _ in matched]}
        if include is None or "metadatas" in include:
            out["metadatas"] = [dict(rec[1]) for _, rec in matched]
        return out

    def update(self, ids: list[str], metadatas: list[dict[str, Any]]) -> None:
        self._note("update")
        for pid, meta in zip(ids, metadatas, strict=True):
            if pid not in self.records:
                raise KeyError(pid)
            emb, _ = self.records[pid]
            self.records[pid] = (emb, dict(meta))

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        self._note("query")
        q = query_embeddings[0]
        scored = [
            (_cosine_distance(q, emb), pid, meta)
            for pid, (emb, meta) in self.records.items()
            if _eval_where(where, meta)
        ]
        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "ids": [[pid for _, pid, _ in top]],
            "distances": [[dist for dist, _, _ in top]],
            "metadatas": [[dict(meta) for _, _, meta in top]],
        }


class _StubChromaClient:
    def __init__(self) -> None:
        self.collections: dict[str, _StubChromaCollection] = {}

    def list_collections(self) -> list[Any]:
        return list(self.collections.values())

    def get_collection(self, name: str) -> _StubChromaCollection:
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist")
        return self.collections[name]

    def create_collection(
        self, name: str, metadata: dict[str, Any] | None = None
    ) -> _StubChromaCollection:
        col = _StubChromaCollection(name, metadata)
        self.collections[name] = col
        return col


@pytest.mark.contract
class TestChromaStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> ChromaVectorStore:
        return ChromaVectorStore(
            ChromaStoreConfig(collection="contract", ephemeral=True),
            client=_StubChromaClient(),
        )

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


def test_chroma_transpile_filter():
    assert transpile_filter(None) is None
    assert transpile_filter({}) is None
    assert transpile_filter({"must": [{"field": "doc_id", "match": "d1"}]}) == {
        "doc_id": {"$eq": "d1"}
    }
    assert transpile_filter({"must": [{"field": "status", "match": ["a", "b"]}]}) == {
        "status": {"$in": ["a", "b"]}
    }
    assert transpile_filter({"must_not": [{"field": "status", "match": "deleted"}]}) == {
        "status": {"$ne": "deleted"}
    }
    assert transpile_filter({"must_not": [{"field": "status", "match": ["x", "y"]}]}) == {
        "status": {"$nin": ["x", "y"]}
    }
    assert transpile_filter({"must": [{"field": "page", "range": {"gte": 2, "lte": 10}}]}) == {
        "$and": [{"page": {"$gte": 2}}, {"page": {"$lte": 10}}]
    }
    with pytest.raises(ValueError):
        transpile_filter({"bogus": []})


async def test_chroma_dim_and_model_gates():
    client = _StubChromaClient()
    store = ChromaVectorStore(ChromaStoreConfig(collection="docs"), client=client)
    await store.ensure_collection(4, "ollama:nomic")
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, "ollama:nomic")
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, "openai:small")


async def test_chroma_nested_payload_roundtrip_and_retry():
    client = _StubChromaClient()
    store = ChromaVectorStore(ChromaStoreConfig(collection="docs"), client=client)
    await store.ensure_collection(4, "m:1")
    col = client.collections["docs"]
    col.fail_next["upsert"] = 1

    v = Vector(chunk_id="c1", values=[1.0, 0.0, 0.0, 0.0], embed_dims=4, embed_model="m:1")
    await store.upsert([v], [{"chunk_id": "c1", "tags": ["a", "b"], "empty": None}])
    assert col.calls["upsert"] == 1

    hits = await store.query([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk_id == "c1"
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].payload["tags"] == ["a", "b"]
