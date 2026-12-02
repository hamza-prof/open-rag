"""``ChromaVectorStore`` — built-in ``store`` plugin backed by ChromaDB.

Supports persistent local directories (default), ephemeral in-memory mode, and remote HTTP
servers. All blocking ``chromadb`` calls run via ``asyncio.to_thread`` under the shared retry
policy. Self-registers as ``store: chroma``; entry point ``openrag.stores:chroma``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from open_rag.config.models import ChromaStoreConfig
from open_rag.core import ScoredDoc, Vector
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import register
from open_rag.stores._base import (
    DEFAULT_UPSERT_BATCH,
    decode_primitive_payload,
    encode_primitive_payload,
    normalize_cosine_distance,
    point_id,
    require_sdk,
    run_with_retry,
    validate_filter,
    validate_upsert_batch,
)
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError

__all__ = ["ChromaVectorStore", "transpile_filter"]

_T = TypeVar("_T")

_RANGE_OP = {"gt": "$gt", "gte": "$gte", "lt": "$lt", "lte": "$lte"}
_NEG_RANGE_OP = {"gt": "$lte", "gte": "$lt", "lt": "$gte", "lte": "$gt"}


def _combine(op: str, clauses: list[dict[str, Any]]) -> dict[str, Any]:
    if len(clauses) == 1:
        return clauses[0]
    return {op: clauses}


def _cond_to_where(cond: Mapping[str, Any], *, negate: bool = False) -> dict[str, Any]:
    field = str(cond["field"])
    if "match" in cond:
        val = cond["match"]
        if isinstance(val, list):
            return {field: {"$nin" if negate else "$in": list(val)}}
        return {field: {"$ne" if negate else "$eq": val}}
    rng = cond["range"]
    ops = _NEG_RANGE_OP if negate else _RANGE_OP
    parts = [{field: {ops[k]: v}} for k, v in rng.items()]
    return _combine("$or" if negate else "$and", parts)


def transpile_filter(filter: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Translate the canonical OpenRAG filter DSL to a Chroma ``where`` dict."""
    norm = validate_filter(filter)
    if norm is None:
        return None
    clauses: list[dict[str, Any]] = []
    for c in norm.get("must", []):
        clauses.append(_cond_to_where(c, negate=False))
    for c in norm.get("must_not", []):
        clauses.append(_cond_to_where(c, negate=True))
    if "should" in norm:
        clauses.append(_combine("$or", [_cond_to_where(c, negate=False) for c in norm["should"]]))
    return _combine("$and", clauses)


@register("store", "chroma", config_model=ChromaStoreConfig)
class ChromaVectorStore(VectorStore):
    """``VectorStore`` backed by ChromaDB (embedded or HTTP server)."""

    __config_model__: Any = ChromaStoreConfig

    def __init__(self, cfg: ChromaStoreConfig, *, client: Any = None) -> None:  # noqa: ANN401
        self._cfg = cfg
        self._client: Any = client
        self._col: Any = None
        self._gate: tuple[int, str] | None = None

    def _get_client(self) -> Any:  # noqa: ANN401
        if self._client is None:
            chromadb = require_sdk("chromadb", "chroma")
            if self._cfg.ephemeral:
                self._client = chromadb.EphemeralClient()
            elif self._cfg.host:
                self._client = chromadb.HttpClient(
                    host=self._cfg.host, port=self._cfg.port, ssl=self._cfg.ssl
                )
            else:
                self._client = chromadb.PersistentClient(path=self._cfg.path or ".openrag/chroma")
        return self._client

    async def _run(self, fn: Callable[[], _T]) -> _T:
        return await run_with_retry(lambda: asyncio.to_thread(fn))

    def _get_existing_collection(self) -> Any:  # noqa: ANN401
        client = self._get_client()
        existing = client.list_collections()
        for item in existing:
            item_name = item if isinstance(item, str) else getattr(item, "name", None)
            if item_name == self._cfg.collection:
                return client.get_collection(self._cfg.collection)
        return None

    def _require_collection(self) -> Any:  # noqa: ANN401
        if self._col is None:
            col = self._get_existing_collection()
            if col is None:
                raise RuntimeError(
                    f"collection '{self._cfg.collection}' not initialized; "
                    "call ensure_collection first"
                )
            self._col = col
        return self._col

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        name = self._cfg.collection
        gate_meta: dict[str, Any] = {
            "hnsw:space": "cosine",
            "embedding_model": model_version,
            "embedding_dimensions": dim,
        }
        col = await self._run(self._get_existing_collection)
        if col is None:
            client = self._get_client()
            col = await self._run(lambda: client.create_collection(name=name, metadata=gate_meta))
            self._col = col
            self._gate = (dim, model_version)
            return

        meta = dict(getattr(col, "metadata", None) or {})
        recorded_dim = meta.get("embedding_dimensions")
        if recorded_dim is not None and int(recorded_dim) != dim:
            raise StoreDimensionError(
                f"collection '{name}' has vector size {recorded_dim}, requested {dim}"
            )
        recorded_model = meta.get("embedding_model")
        if recorded_model is not None and recorded_model != model_version:
            raise StoreMetadataError(
                f"collection '{name}' was built with model {recorded_model!r}, "
                f"requested {model_version!r}"
            )
        if recorded_dim is None or recorded_model is None:
            await self._run(lambda: col.modify(metadata=gate_meta))
        self._col = col
        self._gate = (dim, model_version)

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not validate_upsert_batch(vectors, payloads, self._gate):
            return
        col = self._require_collection()
        for i in range(0, len(vectors), DEFAULT_UPSERT_BATCH):
            batch_v = vectors[i : i + DEFAULT_UPSERT_BATCH]
            batch_p = payloads[i : i + DEFAULT_UPSERT_BATCH]
            ids = [point_id(v.chunk_id) for v in batch_v]
            embs = [list(v.values) for v in batch_v]
            metas = [
                encode_primitive_payload({"chunk_id": v.chunk_id, **p})
                for v, p in zip(batch_v, batch_p, strict=True)
            ]
            await self._run(
                lambda ids=ids, embs=embs, metas=metas: col.upsert(  # type: ignore[misc]
                    ids=ids, embeddings=embs, metadatas=metas
                )
            )

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        col = self._require_collection()
        pids = [point_id(cid) for cid in ids]
        await self._run(lambda: col.delete(ids=pids))

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        col = self._require_collection()
        where = transpile_filter(filter)
        found = await self._run(lambda: col.get(where=where, include=[]))
        pids: list[str] = list(found.get("ids") or [])
        if not pids:
            return 0
        await self._run(lambda: col.delete(ids=pids))
        return len(pids)

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        if not ids:
            return
        col = self._require_collection()
        pids = [point_id(cid) for cid in ids]
        existing = await self._run(lambda: col.get(ids=pids, include=["metadatas"]))
        found_ids: list[str] = list(existing.get("ids") or [])
        if not found_ids:
            return
        found_metas: list[dict[str, Any]] = list(existing.get("metadatas") or [])
        encoded_patch = encode_primitive_payload(payload)
        merged = [{**(m or {}), **encoded_patch} for m in found_metas]
        await self._run(lambda: col.update(ids=found_ids, metadatas=merged))

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        col = self._require_collection()
        start = int(offset) if offset is not None else 0
        res = await self._run(lambda: col.get(limit=limit + 1, offset=start, include=["metadatas"]))
        raw_ids: list[str] = list(res.get("ids") or [])
        raw_metas: list[dict[str, Any]] = list(res.get("metadatas") or [])
        has_more = len(raw_ids) > limit
        page_ids = raw_ids[:limit]
        page_metas = raw_metas[:limit]
        cids = [
            str((m or {}).get("chunk_id") or pid)
            for pid, m in zip(page_ids, page_metas, strict=True)
        ]
        next_offset = str(start + limit) if has_more else None
        return cids, next_offset

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        if top_k <= 0:
            return []
        col = self._require_collection()
        where = transpile_filter(filter)
        res = await self._run(
            lambda: col.query(
                query_embeddings=[list(vector)],
                n_results=top_k,
                where=where,
                include=["metadatas", "distances"],
            )
        )
        ids_lists = res.get("ids") or [[]]
        dist_lists = res.get("distances") or [[]]
        meta_lists = res.get("metadatas") or [[]]
        ids = ids_lists[0] if ids_lists else []
        dists = dist_lists[0] if dist_lists else []
        metas = meta_lists[0] if meta_lists else []

        out: list[ScoredDoc] = []
        for pid, dist, raw_meta in zip(ids, dists, metas, strict=True):
            payload = decode_primitive_payload(raw_meta or {})
            cid = str(payload.get("chunk_id") or pid)
            out.append(
                ScoredDoc(
                    chunk_id=cid,
                    score=normalize_cosine_distance(float(dist)),
                    payload=payload,
                    distance=float(dist),
                )
            )
        return out
