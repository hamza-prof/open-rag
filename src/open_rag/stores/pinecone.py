"""``PineconeVectorStore`` — built-in ``store`` plugin backed by Pinecone Serverless.

Pinecone indexes validate vector dimensions natively via ``describe_index``; model provenance
is stored in a reserved sentinel record (``__openrag_meta__``) inside the configured namespace
and automatically excluded from ``query``, ``list_ids``, and ``delete_by_filter``. Blocking SDK
calls run via ``asyncio.to_thread`` under the shared retry policy. Self-registers as
``store: pinecone``; entry point ``openrag.stores:pinecone``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from open_rag.config.models import PineconeStoreConfig
from open_rag.core import ScoredDoc, Vector
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import register
from open_rag.stores._base import (
    DEFAULT_UPSERT_BATCH,
    decode_primitive_payload,
    encode_primitive_payload,
    matches_filter,
    normalize_cosine_similarity,
    point_id,
    require_sdk,
    run_with_retry,
    validate_filter,
    validate_upsert_batch,
)
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError

__all__ = ["SENTINEL_ID", "PineconeVectorStore", "transpile_filter"]

_T = TypeVar("_T")
SENTINEL_ID = "__openrag_meta__"
_SENTINEL_FLAG = "__openrag_meta__"
_RANGE_OP = {"gt": "$gt", "gte": "$gte", "lt": "$lt", "lte": "$lte"}
_NEG_RANGE_OP = {"gt": "$lte", "gte": "$lt", "lt": "$gte", "lte": "$gt"}


def _combine(op: str, clauses: list[dict[str, Any]]) -> dict[str, Any]:
    if len(clauses) == 1:
        return clauses[0]
    return {op: clauses}


def _cond_to_filter(cond: Mapping[str, Any], *, negate: bool = False) -> dict[str, Any]:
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
    """Translate canonical OpenRAG filter DSL to a Pinecone metadata filter dict."""
    norm = validate_filter(filter)
    if norm is None:
        return None
    clauses: list[dict[str, Any]] = []
    for c in norm.get("must", []):
        clauses.append(_cond_to_filter(c, negate=False))
    for c in norm.get("must_not", []):
        clauses.append(_cond_to_filter(c, negate=True))
    if "should" in norm:
        clauses.append(_combine("$or", [_cond_to_filter(c, negate=False) for c in norm["should"]]))
    return _combine("$and", clauses)


@register("store", "pinecone", config_model=PineconeStoreConfig)
class PineconeVectorStore(VectorStore):
    """``VectorStore`` backed by Pinecone Serverless."""

    __config_model__: Any = PineconeStoreConfig

    def __init__(self, cfg: PineconeStoreConfig, *, client: Any = None) -> None:  # noqa: ANN401
        self._cfg = cfg
        self._client: Any = client
        self._index: Any = None
        self._gate: tuple[int, str] | None = None

    def _get_client(self) -> Any:  # noqa: ANN401
        if self._client is None:
            pc_mod = require_sdk("pinecone", "pinecone")
            self._client = pc_mod.Pinecone(api_key=self._cfg.api_key.get_secret_value())
        return self._client

    def _get_index(self) -> Any:  # noqa: ANN401
        if self._index is None:
            client = self._get_client()
            if self._cfg.host:
                self._index = client.Index(name=self._cfg.index_name, host=self._cfg.host)
            else:
                self._index = client.Index(self._cfg.index_name)
        return self._index

    async def _run(self, fn: Callable[[], _T]) -> _T:
        return await run_with_retry(lambda: asyncio.to_thread(fn))

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        client = self._get_client()
        name = self._cfg.index_name
        ns = self._cfg.namespace

        exists = await self._run(lambda: bool(client.has_index(name)))
        if not exists:
            spec: Any = None
            try:
                pc_mod = require_sdk("pinecone", "pinecone")
                spec = pc_mod.ServerlessSpec(cloud=self._cfg.cloud, region=self._cfg.region)
            except ImportError:
                pass
            await self._run(
                lambda: client.create_index(
                    name=name, dimension=int(dim), metric="cosine", spec=spec
                )
            )
        else:
            desc = await self._run(lambda: client.describe_index(name))
            rec_dim = getattr(desc, "dimension", None)
            if rec_dim is not None and int(rec_dim) != dim:
                raise StoreDimensionError(
                    f"collection '{self._cfg.collection}' has vector size {rec_dim}, "
                    f"requested {dim}"
                )

        index = self._get_index()
        fetched = await self._run(lambda: index.fetch(ids=[SENTINEL_ID], namespace=ns))
        vectors_map = getattr(fetched, "vectors", None) or {}
        sentinel = vectors_map.get(SENTINEL_ID)
        if sentinel is None:
            unit = [1.0] + [0.0] * (int(dim) - 1)
            meta = {
                _SENTINEL_FLAG: True,
                "embedding_model": model_version,
                "embedding_dimensions": int(dim),
            }
            await self._run(
                lambda: index.upsert(
                    vectors=[{"id": SENTINEL_ID, "values": unit, "metadata": meta}],
                    namespace=ns,
                )
            )
        else:
            stored_meta: dict[str, Any] = dict(getattr(sentinel, "metadata", None) or {})
            meta_dim = stored_meta.get("embedding_dimensions")
            if meta_dim is not None and int(meta_dim) != dim:
                raise StoreDimensionError(
                    f"collection '{self._cfg.collection}' metadata claims dimensions {meta_dim}, "
                    f"requested {dim}"
                )
            rec_model = stored_meta.get("embedding_model")
            if rec_model is not None and rec_model != model_version:
                raise StoreMetadataError(
                    f"collection '{self._cfg.collection}' was built with model {rec_model!r}, "
                    f"requested {model_version!r}"
                )

        self._gate = (dim, model_version)

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not validate_upsert_batch(vectors, payloads, self._gate):
            return
        index = self._get_index()
        ns = self._cfg.namespace
        for i in range(0, len(vectors), DEFAULT_UPSERT_BATCH):
            batch_v = vectors[i : i + DEFAULT_UPSERT_BATCH]
            batch_p = payloads[i : i + DEFAULT_UPSERT_BATCH]
            records = [
                {
                    "id": point_id(v.chunk_id),
                    "values": list(v.values),
                    "metadata": encode_primitive_payload({"chunk_id": v.chunk_id, **p}),
                }
                for v, p in zip(batch_v, batch_p, strict=True)
            ]
            await self._run(
                lambda records=records: index.upsert(vectors=records, namespace=ns)  # type: ignore[misc]
            )

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        index = self._get_index()
        ns = self._cfg.namespace
        pids = [point_id(cid) for cid in ids]
        await self._run(lambda: index.delete(ids=pids, namespace=ns))

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        # Validate filter eagerly (loud ValueError on bad DSL)
        validate_filter(filter)
        index = self._get_index()
        ns = self._cfg.namespace

        doomed_pids: list[str] = []
        token: str | None = None
        while True:
            resp = await self._run(
                lambda token=token: index.list_paginated(  # type: ignore[misc]
                    limit=DEFAULT_UPSERT_BATCH, pagination_token=token, namespace=ns
                )
            )
            page_pids = [
                str(v.id)
                for v in (getattr(resp, "vectors", None) or [])
                if str(v.id) != SENTINEL_ID
            ]
            if page_pids:
                if filter is None:
                    doomed_pids.extend(page_pids)
                else:
                    fetched = await self._run(
                        lambda page_pids=page_pids: index.fetch(  # type: ignore[misc]
                            ids=page_pids, namespace=ns
                        )
                    )
                    vecs = getattr(fetched, "vectors", None) or {}
                    for pid, rec in vecs.items():
                        payload = decode_primitive_payload(getattr(rec, "metadata", None) or {})
                        if matches_filter(filter, payload):
                            doomed_pids.append(str(pid))
            pag = getattr(resp, "pagination", None)
            token = getattr(pag, "next", None) if pag is not None else None
            if token is None:
                break

        if not doomed_pids:
            return 0
        for i in range(0, len(doomed_pids), DEFAULT_UPSERT_BATCH):
            chunk = doomed_pids[i : i + DEFAULT_UPSERT_BATCH]
            await self._run(
                lambda chunk=chunk: index.delete(ids=chunk, namespace=ns)  # type: ignore[misc]
            )
        return len(doomed_pids)

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        if not ids:
            return
        index = self._get_index()
        ns = self._cfg.namespace
        pids = [point_id(cid) for cid in ids]
        fetched = await self._run(lambda: index.fetch(ids=pids, namespace=ns))
        found = getattr(fetched, "vectors", None) or {}
        if not found:
            return
        patch = encode_primitive_payload(payload)
        for pid in found:
            await self._run(
                lambda pid=pid: index.update(  # type: ignore[misc]
                    id=pid, set_metadata=patch, namespace=ns
                )
            )

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        index = self._get_index()
        ns = self._cfg.namespace
        token = offset
        while True:
            resp = await self._run(
                lambda token=token: index.list_paginated(  # type: ignore[misc]
                    limit=limit, pagination_token=token, namespace=ns
                )
            )
            raw_pids = [str(v.id) for v in (getattr(resp, "vectors", None) or [])]
            user_pids = [pid for pid in raw_pids if pid != SENTINEL_ID]
            pag = getattr(resp, "pagination", None)
            next_token = getattr(pag, "next", None) if pag is not None else None
            if user_pids or next_token is None:
                break
            token = next_token

        if not user_pids:
            return [], None

        fetched = await self._run(lambda: index.fetch(ids=user_pids, namespace=ns))
        vecs = getattr(fetched, "vectors", None) or {}
        cids: list[str] = []
        for pid in user_pids:
            rec = vecs.get(pid)
            meta = decode_primitive_payload(getattr(rec, "metadata", None) or {}) if rec else {}
            cids.append(str(meta.get("chunk_id") or pid))
        return cids, next_token

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        if top_k <= 0:
            return []
        index = self._get_index()
        ns = self._cfg.namespace
        user_flt = transpile_filter(filter)
        not_sentinel = {_SENTINEL_FLAG: {"$ne": True}}
        effective_flt = not_sentinel if user_flt is None else {"$and": [not_sentinel, user_flt]}

        resp = await self._run(
            lambda: index.query(
                vector=list(vector),
                top_k=top_k,
                namespace=ns,
                filter=effective_flt,
                include_metadata=True,
            )
        )
        out: list[ScoredDoc] = []
        for match in getattr(resp, "matches", None) or []:
            pid = str(match.id)
            if pid == SENTINEL_ID:
                continue
            payload = decode_primitive_payload(getattr(match, "metadata", None) or {})
            raw_sim = float(getattr(match, "score", 0.0))
            out.append(
                ScoredDoc(
                    chunk_id=str(payload.get("chunk_id") or pid),
                    score=normalize_cosine_similarity(raw_sim),
                    payload=payload,
                    distance=raw_sim,
                )
            )
        return out
