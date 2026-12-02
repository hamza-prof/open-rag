"""Unit + ``StoreContract`` tests for ``PgVectorStore`` (offline async SQL stub)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import SecretStr

from open_rag.config.models import PgVectorStoreConfig
from open_rag.core import Vector
from open_rag.stores._base import matches_filter
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores.pgvector import PgVectorStore, transpile_filter
from tests.contracts.test_store_contract import StoreContract


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return 1.0 - (dot / (na * nb))


class _StubCursor:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None, rowcount: int = 0) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    async def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    async def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _StubPgConn:
    """In-memory async stub mimicking ``psycopg.AsyncConnection`` for PgVectorStore."""

    def __init__(self) -> None:
        self.meta: dict[str, tuple[str, int]] = {}  # collection -> (model, dim)
        self.rows: dict[str, tuple[list[float], dict[str, Any]]] = {}  # chunk_id -> (vec, payload)
        self.queries: list[tuple[str, Any]] = []
        self.fail_next = 0

    def _check_fail(self) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise TimeoutError("stub pg timeout")

    async def execute(self, sql: str, params: Any = None) -> _StubCursor:
        self._check_fail()
        self.queries.append((sql, params))
        s = " ".join(sql.split())

        if s.startswith(("CREATE EXTENSION", "CREATE TABLE", "CREATE INDEX")):
            return _StubCursor()

        if "FROM" in s and "_openrag_collections" in s and s.startswith("SELECT"):
            col = params[0]
            if col in self.meta:
                return _StubCursor([self.meta[col]])
            return _StubCursor([])

        if s.startswith("INSERT INTO") and "_openrag_collections" in s:
            col, model, dim = params
            self.meta[col] = (model, int(dim))
            return _StubCursor(rowcount=1)

        if s.startswith("INSERT INTO") and "ON CONFLICT" in s:
            cid, vec_str, payload_json = params
            vec = json.loads(vec_str)
            self.rows[cid] = (vec, json.loads(payload_json))
            return _StubCursor(rowcount=1)

        if s.startswith("DELETE FROM") and "chunk_id = ANY" in s:
            ids = params[0]
            removed = 0
            for cid in ids:
                if cid in self.rows:
                    del self.rows[cid]
                    removed += 1
            return _StubCursor(rowcount=removed)

        if s.startswith("DELETE FROM"):
            # Filter-based or full delete: use the canonical filter attached in _last_filter
            filt = self._last_filter
            doomed = [cid for cid, (_, p) in self.rows.items() if matches_filter(filt, p)]
            for cid in doomed:
                del self.rows[cid]
            return _StubCursor(rowcount=len(doomed))

        if s.startswith("UPDATE") and "payload = payload ||" in s:
            patch = json.loads(params[0])
            ids = params[1]
            updated = 0
            for cid in ids:
                if cid in self.rows:
                    vec, payload = self.rows[cid]
                    self.rows[cid] = (vec, {**payload, **patch})
                    updated += 1
            return _StubCursor(rowcount=updated)

        if s.startswith("SELECT chunk_id FROM") and "ORDER BY chunk_id" in s:
            ids = sorted(self.rows)
            if "WHERE chunk_id >" in s:
                after, lim = params
                ids = [i for i in ids if i > after][: int(lim)]
            else:
                (lim,) = params
                ids = ids[: int(lim)]
            return _StubCursor([(i,) for i in ids])

        if s.startswith("SELECT chunk_id, payload, embedding <=>") and "LIMIT" in s:
            q_vec = json.loads(params[0])
            top_k = int(params[-1])
            filt = self._last_filter
            scored = [
                (cid, dict(p), _cosine_distance(q_vec, vec))
                for cid, (vec, p) in self.rows.items()
                if matches_filter(filt, p)
            ]
            scored.sort(key=lambda item: item[2])
            return _StubCursor(scored[:top_k])

        raise AssertionError(f"unexpected SQL in stub: {s}")

    async def commit(self) -> None:
        pass


class _TestablePgVectorStore(PgVectorStore):
    """Test helper that records the canonical filter on the stub before SQL execution."""

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        if isinstance(self._client, _StubPgConn):
            self._client._last_filter = filter  # type: ignore[attr-defined]
        return await super().delete_by_filter(filter)

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[Any]:
        if isinstance(self._client, _StubPgConn):
            self._client._last_filter = filter  # type: ignore[attr-defined]
        return await super().query(vector, top_k, filter=filter)


@pytest.mark.contract
class TestPgVectorStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> PgVectorStore:
        return _TestablePgVectorStore(
            PgVectorStoreConfig(
                dsn=SecretStr("postgresql://u:p@localhost/test"),
                collection="contract",
            ),
            client=_StubPgConn(),
        )

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


def test_pgvector_transpile_filter_parameterized_and_safe():
    sql, params = transpile_filter(None)
    assert sql == "" and params == []

    sql, params = transpile_filter(
        {
            "must": [
                {"field": "doc_id", "match": "d1"},
                {"field": "page", "range": {"gte": 2, "lte": 10}},
            ],
            "must_not": [{"field": "status", "match": ["deleted", "failed"]}],
            "should": [{"field": "section", "match": "intro"}],
        }
    )
    assert "d1" not in sql  # parameterized, never interpolated
    assert "d1" in params
    assert 2 in params and 10 in params
    assert ["deleted", "failed"] in params
    assert "NOT" in sql and "OR" in sql or "AND" in sql

    with pytest.raises(ValueError):
        transpile_filter({"must": [{"field": "doc_id'; DROP TABLE x;--", "match": "a"}]})


async def test_pgvector_gates_and_retry():
    conn = _StubPgConn()
    store = _TestablePgVectorStore(
        PgVectorStoreConfig(dsn=SecretStr("postgresql://u:p@localhost/db"), collection="docs"),
        client=conn,
    )
    await store.ensure_collection(4, "m:1")
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, "m:1")
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, "m:2")

    conn.fail_next = 1
    v = Vector(chunk_id="c1", values=[1.0, 0.0, 0.0, 0.0], embed_dims=4, embed_model="m:1")
    await store.upsert([v], [{"chunk_id": "c1", "doc_id": "d1"}])
    hits = await store.query([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1 and hits[0].score == pytest.approx(1.0)
