"""Unit + ``StoreContract`` tests for ``LanceDBVectorStore`` (offline async stub)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from open_rag.config.models import LanceDBStoreConfig
from open_rag.core import Vector
from open_rag.stores._base import matches_filter
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores.lancedb import LanceDBVectorStore, transpile_filter
from tests.contracts.test_store_contract import StoreContract


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return 1.0 - (dot / (na * nb))


class _StubSchema:
    def __init__(self, dim: int, metadata: dict[bytes, bytes]) -> None:
        self._dim = dim
        self.metadata = dict(metadata)

    def field(self, name: str) -> Any:
        if name == "vector":
            return type("_Field", (), {"type": type("_Type", (), {"list_size": self._dim})()})()
        return None


class _StubQueryBuilder:
    def __init__(self, table: _StubLanceTable, vector: list[float] | None = None) -> None:
        self._table = table
        self._vector = vector
        self._where: str | None = None
        self._limit: int | None = None

    def distance_type(self, metric: str) -> _StubQueryBuilder:
        return self

    def where(self, expr: str) -> _StubQueryBuilder:
        self._where = expr
        return self

    def limit(self, n: int) -> _StubQueryBuilder:
        self._limit = n
        return self

    def select(self, cols: list[str]) -> _StubQueryBuilder:
        return self

    async def to_list(self) -> list[dict[str, Any]]:
        self._table._tick()
        rows = list(self._table.rows.values())
        if self._vector is not None:
            filt = self._table._last_filter if self._where else None
            scored = [
                (_cosine_distance(self._vector, r["vector"]), r)
                for r in rows
                if matches_filter(filt, json.loads(r["payload_json"]))
            ]
            scored.sort(key=lambda item: item[0])
            top = scored[: self._limit] if self._limit is not None else scored
            return [{**r, "_distance": dist} for dist, r in top]

        rows.sort(key=lambda r: str(r["chunk_id"]))
        if self._where and self._where.startswith("chunk_id > '"):
            cursor = self._where[len("chunk_id > '") : -1].replace("''", "'")
            rows = [r for r in rows if str(r["chunk_id"]) > cursor]
        elif self._where and self._where.startswith("chunk_id IN ("):
            inner = self._where[len("chunk_id IN (") : -1]
            wanted = {part.strip().strip("'").replace("''", "'") for part in inner.split(",")}
            rows = [r for r in rows if str(r["chunk_id"]) in wanted]
        elif self._where:
            rows = [
                r
                for r in rows
                if matches_filter(self._table._last_filter, json.loads(r["payload_json"]))
            ]
        if self._limit is not None:
            rows = rows[: self._limit]
        return [dict(r) for r in rows]


class _StubMergeInsert:
    def __init__(self, table: _StubLanceTable, on: str) -> None:
        self._table = table
        self._on = on

    def when_matched_update_all(self) -> _StubMergeInsert:
        return self

    def when_not_matched_insert_all(self) -> _StubMergeInsert:
        return self

    async def execute(self, data: list[dict[str, Any]]) -> None:
        self._table._tick()
        for row in data:
            self._table.rows[str(row[self._on])] = dict(row)


class _StubLanceTable:
    def __init__(self, name: str, dim: int, metadata: dict[bytes, bytes]) -> None:
        self.name = name
        self._schema = _StubSchema(dim, metadata)
        self.rows: dict[str, dict[str, Any]] = {}
        self.fail_next = 0
        self._last_filter: dict[str, Any] | None = None

    def _tick(self) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise TimeoutError("stub lancedb timeout")

    async def schema(self) -> _StubSchema:
        self._tick()
        return self._schema

    def merge_insert(self, on: str) -> _StubMergeInsert:
        return _StubMergeInsert(self, on)

    async def delete(self, predicate: str) -> None:
        self._tick()
        if predicate == "true":
            self.rows.clear()
            return
        if predicate.startswith("chunk_id IN ("):
            inner = predicate[len("chunk_id IN (") : -1]
            wanted = {part.strip().strip("'").replace("''", "'") for part in inner.split(",")}
            for cid in wanted:
                self.rows.pop(cid, None)
            return
        doomed = [
            cid
            for cid, r in self.rows.items()
            if matches_filter(self._last_filter, json.loads(r["payload_json"]))
        ]
        for cid in doomed:
            self.rows.pop(cid, None)

    async def count_rows(self, filter: str | None = None) -> int:
        self._tick()
        if filter is None:
            return len(self.rows)
        return sum(
            1
            for r in self.rows.values()
            if matches_filter(self._last_filter, json.loads(r["payload_json"]))
        )

    def query(self) -> _StubQueryBuilder:
        return _StubQueryBuilder(self)

    def vector_search(self, vector: list[float]) -> _StubQueryBuilder:
        return _StubQueryBuilder(self, vector=list(vector))


class _StubLanceConn:
    def __init__(self) -> None:
        self.tables: dict[str, _StubLanceTable] = {}

    async def table_names(self) -> list[str]:
        return list(self.tables)

    async def open_table(self, name: str) -> _StubLanceTable:
        return self.tables[name]

    async def create_empty_table(
        self, name: str, *, schema: Any, mode: str = "create"
    ) -> _StubLanceTable:
        dim = int(schema.field("vector").type.list_size)
        tbl = _StubLanceTable(name, dim, dict(schema.metadata or {}))
        self.tables[name] = tbl
        return tbl


class _TestableLanceDBStore(LanceDBVectorStore):
    def _build_schema(self, dim: int, model_version: str) -> Any:
        return _StubSchema(
            dim,
            {
                b"openrag_embedding_model": model_version.encode("utf-8"),
                b"openrag_embedding_dimensions": str(dim).encode("utf-8"),
            },
        )

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        if isinstance(self._table, _StubLanceTable):
            self._table._last_filter = filter
        return await super().delete_by_filter(filter)

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[Any]:
        if isinstance(self._table, _StubLanceTable):
            self._table._last_filter = filter
        return await super().query(vector, top_k, filter=filter)


@pytest.mark.contract
class TestLanceDBStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> LanceDBVectorStore:
        return _TestableLanceDBStore(
            LanceDBStoreConfig(collection="contract"),
            client=_StubLanceConn(),
        )

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


def test_lancedb_transpile_filter():
    assert transpile_filter(None) is None
    sql = transpile_filter(
        {
            "must": [
                {"field": "doc_id", "match": "o'neil"},
                {"field": "page", "range": {"gte": 2, "lte": 10}},
            ],
            "must_not": [{"field": "status", "match": ["deleted", "failed"]}],
            "should": [{"field": "section", "match": "intro"}],
        }
    )
    assert sql is not None
    assert "doc_id = 'o''neil'" in sql
    assert "page >= 2" in sql and "page <= 10" in sql
    assert "NOT (status IN ('deleted', 'failed'))" in sql
    assert "section = 'intro'" in sql

    with pytest.raises(ValueError):
        transpile_filter({"must": [{"field": "bad;field", "match": "x"}]})


async def test_lancedb_gates_and_retry():
    conn = _StubLanceConn()
    store = _TestableLanceDBStore(LanceDBStoreConfig(collection="docs"), client=conn)
    await store.ensure_collection(4, "m:1")
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, "m:1")
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, "m:2")

    conn.tables["docs"].fail_next = 1
    v = Vector(chunk_id="c1", values=[1.0, 0.0, 0.0, 0.0], embed_dims=4, embed_model="m:1")
    await store.upsert([v], [{"chunk_id": "c1", "doc_id": "d1", "tags": ["x"]}])
    hits = await store.query([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].payload["tags"] == ["x"]
