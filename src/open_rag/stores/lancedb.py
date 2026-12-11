"""``LanceDBVectorStore`` — built-in ``store`` plugin backed by LanceDB (async API).

Supports embedded local directories (default) and LanceDB Cloud URIs. Stores collection
provenance in Arrow schema metadata, supports lossless JSON payloads alongside indexed scalar
columns, and uses ``merge_insert`` for idempotent upserts. Self-registers as ``store: lancedb``;
entry point ``openrag.stores:lancedb``.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeVar

from open_rag.config.models import LanceDBStoreConfig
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

__all__ = ["LanceDBVectorStore", "transpile_filter"]

_T = TypeVar("_T")
_RANGE_SQL = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}
_META_MODEL_KEY = b"openrag_embedding_model"
_META_DIM_KEY = b"openrag_embedding_dimensions"
_SCALAR_STR_COLS = ("doc_id", "source", "content_hash", "section", "status", "created_at")


def _sql_lit(val: Any) -> str:  # noqa: ANN401
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    escaped = str(val).replace("'", "''")
    return f"'{escaped}'"


def _cond_to_sql(cond: Mapping[str, Any]) -> str:
    field = validate_field_name(str(cond["field"]))
    if "match" in cond:
        val = cond["match"]
        if isinstance(val, list):
            items = ", ".join(_sql_lit(v) for v in val)
            return f"({field} IN ({items}))"
        return f"({field} = {_sql_lit(val)})"
    rng = cond["range"]
    parts = [f"({field} {_RANGE_SQL[op]} {_sql_lit(bound)})" for op, bound in rng.items()]
    return "(" + " AND ".join(parts) + ")"


def transpile_filter(filter: Mapping[str, Any] | None) -> str | None:
    """Compile the canonical filter DSL into a LanceDB SQL predicate."""
    norm = validate_filter(filter)
    if norm is None:
        return None
    clauses: list[str] = []
    for c in norm.get("must", []):
        clauses.append(_cond_to_sql(c))
    for c in norm.get("must_not", []):
        clauses.append(f"(NOT {_cond_to_sql(c)})")
    if "should" in norm:
        or_parts = [_cond_to_sql(c) for c in norm["should"]]
        clauses.append("(" + " OR ".join(or_parts) + ")")
    return " AND ".join(clauses)


def _row_from_payload(
    chunk_id: str, values: list[float], payload: dict[str, Any]
) -> dict[str, Any]:
    full = {"chunk_id": chunk_id, **payload}
    row: dict[str, Any] = {
        "chunk_id": chunk_id,
        "vector": [float(x) for x in values],
        "payload_json": json.dumps(full, sort_keys=True),
        "page": int(full["page"]) if isinstance(full.get("page"), int) else -1,
    }
    for col in _SCALAR_STR_COLS:
        val = full.get(col)
        row[col] = str(val) if val is not None else ""
    return row


@register("store", "lancedb", config_model=LanceDBStoreConfig)
class LanceDBVectorStore(VectorStore):
    """``VectorStore`` backed by LanceDB."""

    __config_model__: Any = LanceDBStoreConfig

    def __init__(self, cfg: LanceDBStoreConfig, *, client: Any = None) -> None:  # noqa: ANN401
        self._cfg = cfg
        self._client: Any = client
        self._table: Any = None
        self._gate: tuple[int, str] | None = None

    async def _get_client(self) -> Any:  # noqa: ANN401
        if self._client is None:
            lancedb = require_sdk("lancedb", "lancedb")
            kwargs: dict[str, Any] = {}
            if self._cfg.api_key is not None:
                kwargs["api_key"] = self._cfg.api_key.get_secret_value()
            if self._cfg.region is not None:
                kwargs["region"] = self._cfg.region
            self._client = await lancedb.connect_async(self._cfg.uri, **kwargs)
        return self._client

    def _build_schema(self, dim: int, model_version: str) -> Any:  # noqa: ANN401
        pa = require_sdk("pyarrow", "lancedb")
        fields = [
            pa.field("chunk_id", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), int(dim))),
            pa.field("payload_json", pa.string()),
            pa.field("page", pa.int64()),
            *[pa.field(col, pa.string()) for col in _SCALAR_STR_COLS],
        ]
        meta = {
            _META_MODEL_KEY: model_version.encode("utf-8"),
            _META_DIM_KEY: str(int(dim)).encode("utf-8"),
        }
        return pa.schema(fields, metadata=meta)

    async def _run(self, op: Callable[[], Awaitable[_T]]) -> _T:
        return await run_with_retry(op)

    async def _require_table(self) -> Any:  # noqa: ANN401
        if self._table is None:
            conn = await self._get_client()
            self._table = await conn.open_table(self._cfg.collection)
        return self._table

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        name = self._cfg.collection

        async def _ensure() -> None:
            conn = await self._get_client()
            list_tables = getattr(conn, "list_tables", None)
            if callable(list_tables):
                listed = await list_tables()
                names = list(getattr(listed, "tables", listed))
            else:
                names = await conn.table_names()
            if name not in names:
                schema = self._build_schema(dim, model_version)
                create_empty = getattr(conn, "create_empty_table", None)
                if callable(create_empty):
                    self._table = await create_empty(name, schema=schema)
                else:
                    self._table = await conn.create_table(name, schema=schema)
                return

            tbl = await conn.open_table(name)
            schema = await tbl.schema()
            vec_field = schema.field("vector")
            rec_dim = getattr(getattr(vec_field, "type", None), "list_size", None)
            if rec_dim is not None and int(rec_dim) != dim:
                raise StoreDimensionError(
                    f"collection '{name}' has vector size {rec_dim}, requested {dim}"
                )
            meta = dict(getattr(schema, "metadata", None) or {})
            if _META_DIM_KEY in meta:
                meta_dim = int(meta[_META_DIM_KEY].decode("utf-8"))
                if meta_dim != dim:
                    raise StoreDimensionError(
                        f"collection '{name}' metadata claims dimensions {meta_dim}, "
                        f"requested {dim}"
                    )
            if _META_MODEL_KEY in meta:
                rec_model = meta[_META_MODEL_KEY].decode("utf-8")
                if rec_model != model_version:
                    raise StoreMetadataError(
                        f"collection '{name}' was built with model {rec_model!r}, "
                        f"requested {model_version!r}"
                    )
            self._table = tbl

        await self._run(_ensure)
        self._gate = (dim, model_version)

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not validate_upsert_batch(vectors, payloads, self._gate):
            return
        tbl = await self._require_table()
        for i in range(0, len(vectors), DEFAULT_UPSERT_BATCH):
            batch_v = vectors[i : i + DEFAULT_UPSERT_BATCH]
            batch_p = payloads[i : i + DEFAULT_UPSERT_BATCH]
            rows = [
                _row_from_payload(v.chunk_id, v.values, p)
                for v, p in zip(batch_v, batch_p, strict=True)
            ]

            async def _write(rows: list[dict[str, Any]] = rows) -> None:
                await (
                    tbl.merge_insert("chunk_id")
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .execute(rows)
                )

            await self._run(_write)

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        tbl = await self._require_table()
        pred = "chunk_id IN (" + ", ".join(_sql_lit(cid) for cid in ids) + ")"
        await self._run(lambda: tbl.delete(pred))

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        tbl = await self._require_table()
        pred = transpile_filter(filter)
        count = int(await self._run(lambda: tbl.count_rows(filter=pred)))
        if count == 0:
            return 0
        await self._run(lambda: tbl.delete(pred if pred is not None else "true"))
        return count

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        if not ids:
            return
        tbl = await self._require_table()
        pred = "chunk_id IN (" + ", ".join(_sql_lit(cid) for cid in ids) + ")"
        existing = await self._run(lambda: tbl.query().where(pred).to_list())
        if not existing:
            return
        updated_rows = []
        for row in existing:
            old_payload = json.loads(row["payload_json"])
            merged = {**old_payload, **payload}
            updated_rows.append(_row_from_payload(str(row["chunk_id"]), row["vector"], merged))

        await self._run(
            lambda: (
                tbl.merge_insert("chunk_id")
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute(updated_rows)
            )
        )

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        tbl = await self._require_table()

        async def _scan() -> tuple[list[str], str | None]:
            q = tbl.query().select(["chunk_id"])
            if offset is not None:
                q = q.where(f"chunk_id > {_sql_lit(offset)}")
            rows = await q.limit(limit + 1).to_list()
            cids = sorted(str(r["chunk_id"]) for r in rows)
            has_more = len(cids) > limit
            page = cids[:limit]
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
        tbl = await self._require_table()
        pred = transpile_filter(filter)

        async def _qry() -> list[ScoredDoc]:
            q = tbl.vector_search(list(vector)).distance_type("cosine")
            if pred is not None:
                q = q.where(pred)
            rows = await q.limit(top_k).to_list()
            out: list[ScoredDoc] = []
            for row in rows:
                payload = json.loads(row["payload_json"])
                dist = float(row.get("_distance", 0.0))
                cid = str(payload.get("chunk_id") or row["chunk_id"])
                out.append(
                    ScoredDoc(
                        chunk_id=cid,
                        score=normalize_cosine_distance(dist),
                        payload=payload,
                        distance=dist,
                    )
                )
            return out

        return await self._run(_qry)
