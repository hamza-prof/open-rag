"""``WeaviateVectorStore`` — built-in ``store`` plugin backed by Weaviate v4 (async client).

Uses deterministic UUIDv5 point IDs, JSON metadata stored in the collection description for
dim/model gating, native Weaviate v4 ``Filter`` algebra, and cursor pagination for ``list_ids``.
Self-registers as ``store: weaviate``; entry point ``openrag.stores:weaviate``.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, TypeVar
from urllib.parse import urlparse

from open_rag.config.models import WeaviateStoreConfig
from open_rag.core import ScoredDoc, Vector
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import register
from open_rag.stores._base import (
    DEFAULT_UPSERT_BATCH,
    normalize_cosine_distance,
    point_id,
    require_sdk,
    run_with_retry,
    validate_filter,
    validate_upsert_batch,
)
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError

__all__ = ["WeaviateVectorStore", "transpile_filter"]

_T = TypeVar("_T")


def _cond_to_filter(cond: Mapping[str, Any], filter_cls: Any) -> Any:  # noqa: ANN401
    prop = filter_cls.by_property(str(cond["field"]))
    if "match" in cond:
        val = cond["match"]
        if isinstance(val, list):
            return prop.contains_any(list(val))
        return prop.equal(val)

    rng = cond["range"]
    parts: list[Any] = []
    if "gt" in rng:
        parts.append(prop.greater_than(rng["gt"]))
    if "gte" in rng:
        parts.append(prop.greater_or_equal(rng["gte"]))
    if "lt" in rng:
        parts.append(prop.less_than(rng["lt"]))
    if "lte" in rng:
        parts.append(prop.less_or_equal(rng["lte"]))
    return parts[0] if len(parts) == 1 else filter_cls.all_of(parts)


def transpile_filter(
    filter: Mapping[str, Any] | None,
    *,
    filter_cls: Any = None,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    """Translate canonical OpenRAG filter DSL to a Weaviate v4 ``Filter``."""
    norm = validate_filter(filter)
    if norm is None:
        return None
    if filter_cls is None:
        wq = require_sdk("weaviate.classes.query", "weaviate")
        filter_cls = wq.Filter

    clauses: list[Any] = []
    for c in norm.get("must", []):
        clauses.append(_cond_to_filter(c, filter_cls))
    for c in norm.get("must_not", []):
        clauses.append(filter_cls.not_(_cond_to_filter(c, filter_cls)))
    if "should" in norm:
        or_parts = [_cond_to_filter(c, filter_cls) for c in norm["should"]]
        clauses.append(or_parts[0] if len(or_parts) == 1 else filter_cls.any_of(or_parts))
    return clauses[0] if len(clauses) == 1 else filter_cls.all_of(clauses)


def _parse_desc_meta(description: str | None) -> dict[str, Any] | None:
    if not description:
        return None
    try:
        parsed = json.loads(description)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


@register("store", "weaviate", config_model=WeaviateStoreConfig)
class WeaviateVectorStore(VectorStore):
    """``VectorStore`` backed by Weaviate v4."""

    __config_model__: Any = WeaviateStoreConfig

    def __init__(
        self,
        cfg: WeaviateStoreConfig,
        *,
        client: Any = None,  # noqa: ANN401
        filter_cls: Any = None,  # noqa: ANN401
    ) -> None:
        self._cfg = cfg
        self._client: Any = client
        self._filter_cls: Any = filter_cls
        self._gate: tuple[int, str] | None = None

    async def _get_client(self) -> Any:  # noqa: ANN401
        if self._client is None:
            weaviate = require_sdk("weaviate", "weaviate")
            w_init = require_sdk("weaviate.classes.init", "weaviate")
            auth = (
                w_init.Auth.api_key(self._cfg.api_key.get_secret_value())
                if self._cfg.api_key is not None
                else None
            )
            parsed = urlparse(self._cfg.url)
            host = parsed.hostname or "localhost"
            port = parsed.port or (443 if parsed.scheme == "https" else 8080)
            secure = parsed.scheme == "https"
            client = weaviate.use_async_with_custom(
                http_host=host,
                http_port=port,
                http_secure=secure,
                grpc_host=host,
                grpc_port=self._cfg.grpc_port,
                grpc_secure=secure,
                auth_credentials=auth,
            )
            await client.connect()
            self._client = client
        return self._client

    async def _run(self, op: Callable[[Any], Awaitable[_T]]) -> _T:
        async def _call() -> _T:
            client = await self._get_client()
            return await op(client)

        return await run_with_retry(_call)

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        name = self._cfg.collection
        desc = json.dumps(
            {"embedding_model": model_version, "embedding_dimensions": int(dim)}, sort_keys=True
        )

        async def _ensure(client: Any) -> None:  # noqa: ANN401
            exists = await client.collections.exists(name)
            if not exists:
                create_kwargs: dict[str, Any] = {"name": name, "description": desc}
                try:
                    wcfg = require_sdk("weaviate.classes.config", "weaviate")
                    create_kwargs["properties"] = [
                        wcfg.Property(name="chunk_id", data_type=wcfg.DataType.TEXT)
                    ]
                    vectors_cfg = getattr(wcfg.Configure, "Vectors", None)
                    if vectors_cfg is not None and hasattr(vectors_cfg, "self_provided"):
                        create_kwargs["vector_config"] = vectors_cfg.self_provided(
                            vector_index_config=wcfg.Configure.VectorIndex.hnsw(
                                distance_metric=wcfg.VectorDistances.COSINE
                            )
                        )
                    else:
                        create_kwargs["vectorizer_config"] = wcfg.Configure.Vectorizer.none()
                        create_kwargs["vector_index_config"] = wcfg.Configure.VectorIndex.hnsw(
                            distance_metric=wcfg.VectorDistances.COSINE
                        )
                except ImportError:
                    pass
                await client.collections.create(**create_kwargs)
                return

            col = client.collections.get(name)
            cfg = await col.config.get()
            meta = _parse_desc_meta(getattr(cfg, "description", None))
            if meta is None:
                await col.config.update(description=desc)
                return
            rec_dim = meta.get("embedding_dimensions")
            if rec_dim is not None and int(rec_dim) != dim:
                raise StoreDimensionError(
                    f"collection '{name}' has vector size {rec_dim}, requested {dim}"
                )
            rec_model = meta.get("embedding_model")
            if rec_model is not None and rec_model != model_version:
                raise StoreMetadataError(
                    f"collection '{name}' was built with model {rec_model!r}, "
                    f"requested {model_version!r}"
                )

        await self._run(_ensure)
        self._gate = (dim, model_version)

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not validate_upsert_batch(vectors, payloads, self._gate):
            return
        name = self._cfg.collection
        for i in range(0, len(vectors), DEFAULT_UPSERT_BATCH):
            batch_v = vectors[i : i + DEFAULT_UPSERT_BATCH]
            batch_p = payloads[i : i + DEFAULT_UPSERT_BATCH]

            async def _write(
                client: Any,  # noqa: ANN401
                bv: list[Vector] = batch_v,
                bp: list[dict[str, Any]] = batch_p,
            ) -> None:
                col = client.collections.get(name)
                for v, p in zip(bv, bp, strict=True):
                    uid = point_id(v.chunk_id)
                    props = {"chunk_id": v.chunk_id, **p}
                    if await col.data.exists(uid):
                        await col.data.replace(uuid=uid, properties=props, vector=list(v.values))
                    else:
                        await col.data.insert(uuid=uid, properties=props, vector=list(v.values))

            await self._run(_write)

    async def delete(self, ids: list[str]) -> None:
        if not ids:
            return
        name = self._cfg.collection

        async def _del(client: Any) -> None:  # noqa: ANN401
            col = client.collections.get(name)
            for cid in ids:
                await col.data.delete_by_id(point_id(cid))

        await self._run(_del)

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        name = self._cfg.collection
        where = transpile_filter(filter, filter_cls=self._filter_cls)
        if where is None:
            # Match-all filter for delete_many
            if self._filter_cls is not None:
                where = self._filter_cls.by_property("chunk_id").not_equal("__never__")
            else:
                wq = require_sdk("weaviate.classes.query", "weaviate")
                where = wq.Filter.by_property("chunk_id").not_equal("__never__")

        async def _del(client: Any) -> int:  # noqa: ANN401
            col = client.collections.get(name)
            res = await col.data.delete_many(where=where)
            return int(getattr(res, "successful", 0))

        return await self._run(_del)

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        if not ids:
            return
        name = self._cfg.collection

        async def _upd(client: Any) -> None:  # noqa: ANN401
            col = client.collections.get(name)
            for cid in ids:
                uid = point_id(cid)
                existing = await col.query.fetch_object_by_id(uid)
                if existing is None:
                    continue
                merged = {**dict(getattr(existing, "properties", None) or {}), **payload}
                await col.data.update(uuid=uid, properties=merged)

        await self._run(_upd)

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        name = self._cfg.collection

        async def _scan(client: Any) -> tuple[list[str], str | None]:  # noqa: ANN401
            col = client.collections.get(name)
            resp = await col.query.fetch_objects(
                limit=limit + 1, after=offset, return_properties=["chunk_id"]
            )
            objs = list(getattr(resp, "objects", None) or [])
            has_more = len(objs) > limit
            page = objs[:limit]
            cids = [
                str((getattr(o, "properties", None) or {}).get("chunk_id") or o.uuid) for o in page
            ]
            next_cursor = str(page[-1].uuid) if has_more and page else None
            return cids, next_cursor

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
        name = self._cfg.collection
        where = transpile_filter(filter, filter_cls=self._filter_cls)

        async def _qry(client: Any) -> list[ScoredDoc]:  # noqa: ANN401
            col = client.collections.get(name)
            kwargs: dict[str, Any] = {
                "near_vector": list(vector),
                "limit": top_k,
                "filters": where,
            }
            try:
                wq = require_sdk("weaviate.classes.query", "weaviate")
                kwargs["return_metadata"] = wq.MetadataQuery(distance=True)
            except ImportError:
                pass
            resp = await col.query.near_vector(**kwargs)
            out: list[ScoredDoc] = []
            for obj in list(getattr(resp, "objects", None) or []):
                props = dict(getattr(obj, "properties", None) or {})
                meta = getattr(obj, "metadata", None)
                dist = float(getattr(meta, "distance", 0.0) or 0.0)
                cid = str(props.get("chunk_id") or obj.uuid)
                out.append(
                    ScoredDoc(
                        chunk_id=cid,
                        score=normalize_cosine_distance(dist),
                        payload=props,
                        distance=dist,
                    )
                )
            return out

        return await self._run(_qry)
