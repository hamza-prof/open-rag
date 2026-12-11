"""``MilvusVectorStore`` — built-in ``store`` plugin backed by Milvus / Milvus Lite.

Works with both local Milvus Lite ``.db`` files and remote Milvus servers via ``MilvusClient``.
Blocking SDK calls run via ``asyncio.to_thread`` under the shared retry policy. Self-registers
as ``store: milvus``; entry point ``openrag.stores:milvus``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from open_rag.config.models import MilvusStoreConfig
from open_rag.core import ScoredDoc, Vector
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import register
from open_rag.stores._base import (
    DEFAULT_UPSERT_BATCH,
    normalize_cosine_similarity,
    point_id,
    require_sdk,
    run_with_retry,
    validate_field_name,
    validate_filter,
    validate_upsert_batch,
)
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError

__all__ = ["MilvusVectorStore", "transpile_filter"]

_T = TypeVar("_T")
_RANGE_EXPR = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}


def _lit(val: Any) -> str:  # noqa: ANN401
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    return json.dumps(str(val))


def _cond_to_expr(cond: Mapping[str, Any]) -> str:
    field = validate_field_name(str(cond["field"]))
    if "match" in cond:
        val = cond["match"]
        if isinstance(val, list):
            items = ", ".join(_lit(v) for v in val)
            return f"({field} in [{items}])"
        return f"({field} == {_lit(val)})"
    rng = cond["range"]
    parts = [f"({field} {_RANGE_EXPR[op]} {_lit(bound)})" for op, bound in rng.items()]
    return "(" + " and ".join(parts) + ")"


def transpile_filter(filter: Mapping[str, Any] | None) -> str:
    """Compile the canonical filter DSL into a Milvus boolean filter expression."""
    norm = validate_filter(filter)
    if norm is None:
        return ""
    clauses: list[str] = []
    for c in norm.get("must", []):
        clauses.append(_cond_to_expr(c))
    for c in norm.get("must_not", []):
        clauses.append(f"(not {_cond_to_expr(c)})")
    if "should" in norm:
        or_parts = [_cond_to_expr(c) for c in norm["should"]]
        clauses.append("(" + " or ".join(or_parts) + ")")
    return " and ".join(clauses)


def _extract_dim(desc: Mapping[str, Any]) -> int | None:
    for fld in desc.get("fields") or []:
        params = fld.get("params") or {}
        if "dim" in params:
            return int(params["dim"])
    return None


def _parse_desc_meta(description: str | None) -> dict[str, Any] | None:
    if not description:
        return None
    try:
        parsed = json.loads(description)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


@register("store", "milvus", config_model=MilvusStoreConfig)
class MilvusVectorStore(VectorStore):
    """``VectorStore`` backed by Milvus / Milvus Lite."""

    __config_model__: Any = MilvusStoreConfig

    def __init__(self, cfg: MilvusStoreConfig, *, client: Any = None) -> None:  # noqa: ANN401
        self._cfg = cfg
        self._client: Any = client
        self._gate: tuple[int, str] | None = None

    def _get_client(self) -> Any:  # noqa: ANN401
        if self._client is None:
            pymilvus = require_sdk("pymilvus", "milvus")
            kwargs: dict[str, Any] = {"uri": self._cfg.uri}
            if self._cfg.token is not None:
                kwargs["token"] = self._cfg.token.get_secret_value()
            self._client = pymilvus.MilvusClient(**kwargs)
        return self._client

    async def _run(self, fn: Callable[[], _T]) -> _T:
        return await run_with_retry(lambda: asyncio.to_thread(fn))

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        name = self._cfg.collection
        client = self._get_client()
        exists = await self._run(lambda: bool(client.has_collection(name)))
        if not exists:
            desc = json.dumps(
                {"embedding_model": model_version, "embedding_dimensions": int(dim)}, sort_keys=True
            )
            create_schema = getattr(client, "create_schema", None)
            prepare_index = getattr(client, "prepare_index_params", None)
            if callable(create_schema) and callable(prepare_index):
                pymilvus = require_sdk("pymilvus", "milvus")

                def _create_with_schema() -> None:
                    schema = create_schema(
                        auto_id=False,
                        enable_dynamic_field=True,
                        description=desc,
                    )
                    schema.add_field(
                        field_name="id",
                        datatype=pymilvus.DataType.VARCHAR,
                        max_length=64,
                        is_primary=True,
                    )
                    schema.add_field(
                        field_name="vector",
                        datatype=pymilvus.DataType.FLOAT_VECTOR,
                        dim=int(dim),
                    )
                    idx = prepare_index()
                    idx.add_index(
                        field_name="vector",
                        index_type="AUTOINDEX",
                        metric_type="COSINE",
                    )
                    client.create_collection(
                        collection_name=name,
                        schema=schema,
                        index_params=idx,
                        consistency_level=self._cfg.consistency_level,
                        properties={"openrag_meta": desc},
                    )

                await self._run(_create_with_schema)
            else:
                await self._run(
                    lambda: client.create_collection(
                        collection_name=name,
                        dimension=int(dim),
                        metric_type="COSINE",
                        id_type="string",
                        max_length=64,
                        description=desc,
                        consistency_level=self._cfg.consistency_level,
                    )
                )
            self._gate = (dim, model_version)
            return

        desc_info = await self._run(lambda: client.describe_collection(name))
        rec_dim = _extract_dim(desc_info)
        if rec_dim is not None and rec_dim != dim:
            raise StoreDimensionError(
                f"collection '{name}' has vector size {rec_dim}, requested {dim}"
            )
        props = desc_info.get("properties")
        raw_meta = desc_info.get("description") or (
            props.get("openrag_meta") if isinstance(props, dict) else None
        )
        meta = _parse_desc_meta(raw_meta)
        if meta is not None:
            meta_dim = meta.get("embedding_dimensions")
            if meta_dim is not None and int(meta_dim) != dim:
                raise StoreDimensionError(
                    f"collection '{name}' metadata claims dimensions {meta_dim}, requested {dim}"
                )
            rec_model = meta.get("embedding_model")
            if rec_model is not None and rec_model != model_version:
                raise StoreMetadataError(
                    f"collection '{name}' was built with model {rec_model!r}, "
                    f"requested {model_version!r}"
                )
        elif self._gate is not None:
            gate_dim, gate_model = self._gate
            if gate_dim != dim:
                raise StoreDimensionError(
                    f"collection '{name}' has vector size {gate_dim}, requested {dim}"
                )
            if gate_model != model_version:
                raise StoreMetadataError(
                    f"collection '{name}' was built with model {gate_model!r}, "
                    f"requested {model_version!r}"
                )
        self._gate = (dim, model_version)

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not validate_upsert_batch(vectors, payloads, self._gate):
            return
        client = self._get_client()
        name = self._cfg.collection
        for i in range(0, len(vectors), DEFAULT_UPSERT_BATCH):
            batch_v = vectors[i : i + DEFAULT_UPSERT_BATCH]
            batch_p = payloads[i : i + DEFAULT_UPSERT_BATCH]
            rows = [
                {
                    **p,
                    "id": point_id(v.chunk_id),
                    "chunk_id": v.chunk_id,
                    "vector": list(v.values),
                }
                for v, p in zip(batch_v, batch_p, strict=True)
            ]
            await self._run(
                lambda rows=rows: client.upsert(collection_name=name, data=rows)  # type: ignore[misc]
            )

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        client = self._get_client()
        name = self._cfg.collection
        pids = [point_id(cid) for cid in ids]
        await self._run(lambda: client.delete(collection_name=name, ids=pids))

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        client = self._get_client()
        name = self._cfg.collection
        expr = transpile_filter(filter) or 'id != ""'
        rows = await self._run(
            lambda: client.query(
                collection_name=name,
                filter=expr,
                output_fields=["id"],
                limit=16384,
            )
        )
        if not rows:
            return 0
        pids = [str(r["id"]) for r in rows]
        await self._run(lambda: client.delete(collection_name=name, ids=pids))
        return len(pids)

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        if not ids:
            return
        client = self._get_client()
        name = self._cfg.collection
        pids = [point_id(cid) for cid in ids]
        existing = await self._run(lambda: client.get(collection_name=name, ids=pids))
        if not existing:
            return
        merged = [{**row, **payload} for row in existing]
        await self._run(lambda: client.upsert(collection_name=name, data=merged))

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        client = self._get_client()
        name = self._cfg.collection
        flt = f"id > {json.dumps(offset)}" if offset is not None else 'id != ""'
        rows = await self._run(
            lambda: client.query(
                collection_name=name,
                filter=flt,
                output_fields=["id", "chunk_id"],
                limit=max(limit + 1, 16384),
            )
        )
        ordered = sorted(rows, key=lambda r: str(r["id"]))
        has_more = len(ordered) > limit
        page = ordered[:limit]
        cids = [str(r.get("chunk_id") or r["id"]) for r in page]
        next_cursor = str(page[-1]["id"]) if has_more and page else None
        return cids, next_cursor

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        if top_k <= 0:
            return []
        client = self._get_client()
        name = self._cfg.collection
        expr = transpile_filter(filter)
        res = await self._run(
            lambda: client.search(
                collection_name=name,
                data=[list(vector)],
                limit=top_k,
                filter=expr,
                output_fields=["*"],
            )
        )
        hits = res[0] if res else []
        out: list[ScoredDoc] = []
        for hit in hits:
            entity = dict(hit.get("entity") or {})
            entity.pop("vector", None)
            entity.pop("id", None)
            cid = str(entity.get("chunk_id") or hit.get("id"))
            raw_sim = float(hit.get("distance", 0.0))
            out.append(
                ScoredDoc(
                    chunk_id=cid,
                    score=normalize_cosine_similarity(raw_sim),
                    payload=entity,
                    distance=raw_sim,
                )
            )
        return out
