"""``PgVectorStore`` — built-in ``store`` plugin backed by PostgreSQL + pgvector.

Uses ``psycopg`` async connections with parameterized SQL (zero user-value interpolation), a
dedicated ``_openrag_collections`` metadata table for strict dim/model gating, JSONB payload
merging for ``set_payload``, and keyset pagination for ``list_ids``. Self-registers as
``store: pgvector``; entry point ``openrag.stores:pgvector``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeVar

from open_rag.config.models import PgVectorStoreConfig
from open_rag.core import ScoredDoc, Vector
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import register
from open_rag.stores._base import (
    DEFAULT_UPSERT_BATCH,
    normalize_cosine_distance,
    require_sdk,
    run_with_retry,
    validate_field_name,
    validate_filter,
    validate_upsert_batch,
)
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError

__all__ = ["PgVectorStore", "transpile_filter"]

_T = TypeVar("_T")
_RANGE_SQL = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
_COLLECTION_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


def _safe_table_name(collection: str) -> str:
    if not _COLLECTION_RE.match(collection):
        raise ValueError(f"invalid pgvector collection name {collection!r}")
    return collection.replace("-", "_")


def _vector_literal(values: list[float]) -> str:
    return "[" + ",".join(str(float(v)) for v in values) + "]"


def _cond_to_sql(cond: Mapping[str, Any], params: list[Any]) -> str:
    field = validate_field_name(str(cond["field"]))
    if "match" in cond:
        val = cond["match"]
        if isinstance(val, list):
            params.append([str(v) for v in val])
            return f"(payload->>'{field}' = ANY(%s))"
        if isinstance(val, bool):
            params.append(val)
            return f"((payload->>'{field}')::boolean = %s)"
        if isinstance(val, (int, float)):
            params.append(val)
            return f"((payload->>'{field}')::double precision = %s)"
        params.append(str(val))
        return f"(payload->>'{field}' = %s)"

    rng = cond["range"]
    parts: list[str] = []
    for op, bound in rng.items():
        sql_op = _RANGE_SQL[op]
        if isinstance(bound, (int, float)) and not isinstance(bound, bool):
            params.append(bound)
            parts.append(f"((payload->>'{field}')::double precision {sql_op} %s)")
        else:
            params.append(str(bound))
            parts.append(f"(payload->>'{field}' {sql_op} %s)")
    return "(" + " AND ".join(parts) + ")"


def transpile_filter(filter: Mapping[str, Any] | None) -> tuple[str, list[Any]]:
    """Compile the canonical filter DSL to a parameterized SQL ``WHERE`` clause."""
    norm = validate_filter(filter)
    if norm is None:
        return "", []

    params: list[Any] = []
    clauses: list[str] = []
    for c in norm.get("must", []):
        clauses.append(_cond_to_sql(c, params))
    for c in norm.get("must_not", []):
        clauses.append(f"(NOT {_cond_to_sql(c, params)})")
    if "should" in norm:
        or_parts = [_cond_to_sql(c, params) for c in norm["should"]]
        clauses.append("(" + " OR ".join(or_parts) + ")")
    return " AND ".join(clauses), params


@register("store", "pgvector", config_model=PgVectorStoreConfig)
class PgVectorStore(VectorStore):
    """``VectorStore`` backed by PostgreSQL + pgvector."""

    __config_model__: Any = PgVectorStoreConfig

    def __init__(self, cfg: PgVectorStoreConfig, *, client: Any = None) -> None:  # noqa: ANN401
        self._cfg = cfg
        self._schema = validate_field_name(cfg.schema_name)
        self._table = _safe_table_name(cfg.collection)
        self._client: Any = client
        self._gate: tuple[int, str] | None = None

    @property
    def _fq_table(self) -> str:
        return f'"{self._schema}"."{self._table}"'

    @property
    def _fq_meta(self) -> str:
        return f'"{self._schema}"."_openrag_collections"'

    async def _get_client(self) -> Any:  # noqa: ANN401
        if self._client is None:
            psycopg = require_sdk("psycopg", "pgvector")
            self._client = await psycopg.AsyncConnection.connect(
                self._cfg.dsn.get_secret_value(), autocommit=False
            )
        return self._client

    async def _run(self, op: Callable[[Any], Awaitable[_T]]) -> _T:
        async def _call() -> _T:
            conn = await self._get_client()
            return await op(conn)

        return await run_with_retry(_call)

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        name = self._cfg.collection

        async def _ensure(conn: Any) -> None:  # noqa: ANN401
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self._fq_meta} ("
                "collection TEXT PRIMARY KEY, "
                "embedding_model TEXT NOT NULL, "
                "embedding_dimensions INTEGER NOT NULL)"
            )
            cur = await conn.execute(
                f"SELECT embedding_model, embedding_dimensions FROM {self._fq_meta} "
                "WHERE collection = %s",
                (name,),
            )
            row = await cur.fetchone()
            if row is not None:
                rec_model, rec_dim = str(row[0]), int(row[1])
                if rec_dim != dim:
                    raise StoreDimensionError(
                        f"collection '{name}' has vector size {rec_dim}, requested {dim}"
                    )
                if rec_model != model_version:
                    raise StoreMetadataError(
                        f"collection '{name}' was built with model {rec_model!r}, "
                        f"requested {model_version!r}"
                    )
            else:
                await conn.execute(
                    f"CREATE TABLE IF NOT EXISTS {self._fq_table} ("
                    "chunk_id TEXT PRIMARY KEY, "
                    f"embedding vector({int(dim)}) NOT NULL, "
                    "payload JSONB NOT NULL DEFAULT '{}'::jsonb)"
                )
                await conn.execute(
                    f"CREATE INDEX IF NOT EXISTS {self._table}_embedding_hnsw "
                    f"ON {self._fq_table} USING hnsw (embedding vector_cosine_ops) "
                    f"WITH (m = {int(self._cfg.hnsw_m)}, "
                    f"ef_construction = {int(self._cfg.hnsw_ef_construction)})"
                )
                await conn.execute(
                    f"CREATE INDEX IF NOT EXISTS {self._table}_payload_gin "
                    f"ON {self._fq_table} USING gin (payload)"
                )
                await conn.execute(
                    f"INSERT INTO {self._fq_meta} "
                    "(collection, embedding_model, embedding_dimensions) "
                    "VALUES (%s, %s, %s)",
                    (name, model_version, int(dim)),
                )
            await conn.commit()

        await self._run(_ensure)
        self._gate = (dim, model_version)

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not validate_upsert_batch(vectors, payloads, self._gate):
            return

        sql = (
            f"INSERT INTO {self._fq_table} (chunk_id, embedding, payload) "
            "VALUES (%s, %s::vector, %s::jsonb) "
            "ON CONFLICT (chunk_id) DO UPDATE "
            "SET embedding = EXCLUDED.embedding, payload = EXCLUDED.payload"
        )
        for i in range(0, len(vectors), DEFAULT_UPSERT_BATCH):
            batch_v = vectors[i : i + DEFAULT_UPSERT_BATCH]
            batch_p = payloads[i : i + DEFAULT_UPSERT_BATCH]

            async def _write(
                conn: Any,  # noqa: ANN401
                bv: list[Vector] = batch_v,
                bp: list[dict[str, Any]] = batch_p,
            ) -> None:
                for v, p in zip(bv, bp, strict=True):
                    payload = {"chunk_id": v.chunk_id, **p}
                    await conn.execute(
                        sql, (v.chunk_id, _vector_literal(v.values), json.dumps(payload))
                    )
                await conn.commit()

            await self._run(_write)

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return

        async def _del(conn: Any) -> None:  # noqa: ANN401
            await conn.execute(f"DELETE FROM {self._fq_table} WHERE chunk_id = ANY(%s)", (ids,))
            await conn.commit()

        await self._run(_del)

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        where_sql, params = transpile_filter(filter)
        sql = f"DELETE FROM {self._fq_table}" + (f" WHERE {where_sql}" if where_sql else "")

        async def _del(conn: Any) -> int:  # noqa: ANN401
            cur = await conn.execute(sql, tuple(params) if params else None)
            await conn.commit()
            return int(cur.rowcount or 0)

        return await self._run(_del)

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        if not ids:
            return
        patch_json = json.dumps(payload)

        async def _upd(conn: Any) -> None:  # noqa: ANN401
            await conn.execute(
                f"UPDATE {self._fq_table} SET payload = payload || %s::jsonb "
                "WHERE chunk_id = ANY(%s)",
                (patch_json, ids),
            )
            await conn.commit()

        await self._run(_upd)

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        async def _scan(conn: Any) -> tuple[list[str], str | None]:  # noqa: ANN401
            if offset is not None:
                cur = await conn.execute(
                    f"SELECT chunk_id FROM {self._fq_table} "
                    "WHERE chunk_id > %s ORDER BY chunk_id LIMIT %s",
                    (offset, limit + 1),
                )
            else:
                cur = await conn.execute(
                    f"SELECT chunk_id FROM {self._fq_table} ORDER BY chunk_id LIMIT %s",
                    (limit + 1,),
                )
            rows = await cur.fetchall()
            ids = [str(r[0]) for r in rows]
            has_more = len(ids) > limit
            page = ids[:limit]
            return page, (page[-1] if has_more and page else None)

        return await self._run(_scan)

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        if top_k <= 0:
            return []
        where_sql, filter_params = transpile_filter(filter)
        vec_lit = _vector_literal(vector)
        sql = (
            f"SELECT chunk_id, payload, embedding <=> %s::vector AS dist "
            f"FROM {self._fq_table}"
            + (f" WHERE {where_sql}" if where_sql else "")
            + " ORDER BY dist ASC LIMIT %s"
        )
        params: tuple[Any, ...] = (vec_lit, *filter_params, top_k)

        async def _qry(conn: Any) -> list[ScoredDoc]:  # noqa: ANN401
            cur = await conn.execute(sql, params)
            rows = await cur.fetchall()
            out: list[ScoredDoc] = []
            for cid, raw_payload, dist in rows:
                payload = (
                    json.loads(raw_payload)
                    if isinstance(raw_payload, str)
                    else dict(raw_payload or {})
                )
                out.append(
                    ScoredDoc(
                        chunk_id=str(payload.get("chunk_id") or cid),
                        score=normalize_cosine_distance(float(dist)),
                        payload=payload,
                        distance=float(dist),
                    )
                )
            return out

        return await self._run(_qry)
