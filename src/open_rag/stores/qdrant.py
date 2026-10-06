"""``QdrantVectorStore`` (M9) — the primary/built-in ``store`` plugin.

Point ids are ``uuid5(OPENRAG_NAMESPACE, chunk_id)`` (D2 — reorder-stable, idempotent
upsert; mapping in ``_qdrant_internal``). The collection gate is native Qdrant v1.16
collection metadata (D5): ``embedding_model``/``embedding_dimensions`` stored on the
collection, checked client-side (D6) — size FIRST, before any backfill/index write —
so a mismatched collection is rejected with a typed error and left untouched instead
of surfacing an unstable server error. ``delete_by_filter`` is count-then-delete (D7:
qdrant-client has no delete-by-filter and ``UpdateResult`` carries no count). Scores
are normalized ``(s + 1) / 2`` with the raw cosine kept in ``ScoredDoc.distance`` (D10).
Every client op runs through a tenacity retry (D8) covering connection/transport
failures and gRPC UNAVAILABLE/DEADLINE_EXCEEDED; anything else (a bad filter, a dim
error) fails immediately.

Self-registers as ``store: qdrant``; entry point ``openrag.stores.qdrant``.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, TypeVar

from open_rag.config.models import QdrantStoreConfig
from open_rag.core import ScoredDoc, Vector
from open_rag.registry.registry import register
from open_rag.stores import _qdrant_internal as _qi
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores._qdrant_internal import _PAYLOAD_INDEXES, point_id, transpile_filter

if TYPE_CHECKING:
    from qdrant_client import AsyncQdrantClient

__all__ = ["QdrantVectorStore"]

_T = TypeVar("_T")

logger = logging.getLogger(__name__)

_MAX_ATTEMPTS = 3
_WAIT_BASE = 0.25  # seconds; exponential backoff base
_FULL_SCAN_THRESHOLD = 10_000  # HNSW default; exact search below it — leave the default


def _is_retryable(exc: BaseException) -> bool:
    """Retry connection/transport failures and gRPC UNAVAILABLE/DEADLINE_EXCEEDED only.

    A bad filter (``ValueError``), a dim/model gate error, or any other program fault is
    permanent — retrying it would loop. REST mode wraps transport faults in the client's
    ``ResponseHandlingException`` (its ``source`` carries the real cause — verified live:
    a dead port surfaces as ``ResponseHandlingException(httpx.ConnectError)``).
    """
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    if isinstance(exc, ResponseHandlingException):
        cause = exc.__cause__ or exc.source
        return isinstance(cause, (ConnectionError, TimeoutError, httpx.TransportError))
    if isinstance(exc, (ConnectionError, TimeoutError, httpx.TransportError)):
        return True
    try:
        import grpc
        from grpc import aio as grpc_aio
    except ImportError:  # pragma: no cover - grpc ships with qdrant-client
        return False
    if isinstance(exc, grpc_aio.AioRpcError):
        return exc.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
    return False


def _meta_as_dict(metadata: object) -> dict[str, Any] | None:
    """Collection metadata arrives as a JSON value (dict) — normalize, never crash."""
    if metadata is None:
        return None
    if isinstance(metadata, dict):
        return metadata
    model_dump = getattr(metadata, "model_dump", None)
    dumped = model_dump() if model_dump is not None else metadata
    return dict(dumped) if isinstance(dumped, dict) else None


def _point_size(vectors: object) -> int | None:
    """Vector size of an existing collection, or ``None`` if unknown (named-vectors dict)."""
    if vectors is None or isinstance(vectors, dict):
        return None  # named vectors: no single size — do not guess, do not crash
    size = getattr(vectors, "size", None)
    return size if isinstance(size, int) else None


async def _ensure_indexes(client: AsyncQdrantClient, name: str) -> None:
    """Create missing payload indexes (D4) — idempotent, index-before-ingest is valid.

    # ponytail: assumes payload_schema is a dict of field -> index (this client version);
    # widen the branch if a named-vectors/list form appears.
    """
    import qdrant_client.models as qdrant_models

    info = await client.get_collection(name)
    existing = set(map(str, info.payload_schema or {}))
    for field, schema in _PAYLOAD_INDEXES:
        if field not in existing:
            await client.create_payload_index(
                name, field_name=field, field_schema=qdrant_models.PayloadSchemaType(schema)
            )


@register("store", "qdrant", config_model=QdrantStoreConfig)
class QdrantVectorStore:
    """``VectorStore`` backed by Qdrant. ``client`` is a test DI seam; production builds
    its own ``AsyncQdrantClient`` lazily on first use so the module imports offline.

    # ponytail: production client never closes — module-lifetime process; the caller
    # (tests) closes the client it injected via the DI seam.
    """

    __config_model__: Any = QdrantStoreConfig

    def __init__(self, cfg: QdrantStoreConfig, *, client: AsyncQdrantClient | None = None) -> None:
        self._cfg = cfg
        self._client = client
        self._gate: tuple[int, str] | None = None  # cached by ensure_collection

    def _get_client(self) -> AsyncQdrantClient:
        if self._client is None:
            from qdrant_client import AsyncQdrantClient

            # host may carry a scheme ("http://...") — AsyncQdrantClient wants that as url
            kwargs: dict[str, Any] = (
                {"url": self._cfg.host} if "://" in self._cfg.host else {"host": self._cfg.host}
            )
            self._client = AsyncQdrantClient(
                grpc_port=self._cfg.grpc_port,
                prefer_grpc=self._cfg.prefer_grpc,
                **kwargs,
            )
        return self._client

    async def _run(self, op: Callable[[AsyncQdrantClient], Awaitable[_T]]) -> _T:
        """Run one client op under the retry policy (D8). Success exits the loop; a
        retryable failure schedules the next attempt; anything else, or exhaustion,
        re-raises as-is."""
        from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

        client = self._get_client()
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(_MAX_ATTEMPTS),
            retry=retry_if_exception(_is_retryable),
            wait=wait_exponential(multiplier=_WAIT_BASE, exp_base=2),
            reraise=True,
        ):
            with attempt:
                return await op(client)
        raise AssertionError("unreachable")  # reraise=True: exhaustion raises, never arrives

    # -- collection gate (D5/D6) -----------------------------------------

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        """Create the collection (with the metadata gate) or gate the existing one.

        Order matters (D6): the size check comes FIRST — a bare collection with the wrong
        dimension raises ``StoreDimensionError`` before any metadata backfill or payload
        index lands, leaving the collection untouched.
        """
        import qdrant_client.models as m

        name = self._cfg.collection
        gate_meta = {"embedding_model": model_version, "embedding_dimensions": dim}

        exists = await self._run(lambda cl: cl.collection_exists(name))
        if not exists:
            hnsw = m.HnswConfigDiff(
                m=self._cfg.hnsw_m,
                ef_construct=self._cfg.hnsw_ef_construct,
                full_scan_threshold=_FULL_SCAN_THRESHOLD,
            )
            quantization: m.ScalarQuantization | None = (
                m.ScalarQuantization(
                    scalar=m.ScalarQuantizationConfig(
                        type=m.ScalarType.INT8, quantile=0.99, always_ram=True
                    )
                )
                if self._cfg.quantization == "scalar"
                else None
            )
            await self._run(
                lambda cl: cl.create_collection(
                    name,
                    vectors_config=m.VectorParams(size=dim, distance=m.Distance.COSINE),
                    hnsw_config=hnsw,
                    quantization_config=quantization,
                    metadata=gate_meta,
                )
            )
            await self._run(lambda cl: _ensure_indexes(cl, name))
            self._gate = (dim, model_version)
            return

        info = await self._run(lambda cl: cl.get_collection(name))
        # --- size gate FIRST: nothing may be written to a rejected collection
        size = _point_size(info.config.params.vectors if info.config.params else None)
        if size is not None and size != dim:
            logger.debug("collection gate rejected: size %s != %s", size, dim)
            raise StoreDimensionError(
                f"collection '{name}' has vector size {size}, requested {dim}"
            )
        # --- model gate
        meta = _meta_as_dict(info.config.metadata)
        if meta is None:
            # bare collection: backfill the gate metadata (update merges — D5)
            await self._run(lambda cl: cl.update_collection(name, metadata=gate_meta))
        elif meta.get("embedding_model") != model_version:
            raise StoreMetadataError(
                f"collection '{name}' was built with model "
                f"{meta.get('embedding_model')!r}, requested {model_version!r}"
            )
        elif meta.get("embedding_dimensions") not in (None, dim):
            raise StoreDimensionError(
                f"collection '{name}' metadata claims dimensions "
                f"{meta.get('embedding_dimensions')}, requested {dim}"
            )
        await self._run(lambda cl: _ensure_indexes(cl, name))
        self._gate = (dim, model_version)

    # -- write path (D9) --------------------------------------------------

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        if not vectors:
            return
        if len(vectors) != len(payloads):
            raise ValueError(f"upsert: {len(vectors)} vectors != {len(payloads)} payloads")
        dims = {v.embed_dims for v in vectors}
        models_ = {v.embed_model for v in vectors}
        if len(dims) > 1:
            raise StoreDimensionError(f"upsert: non-uniform embed_dims {sorted(dims)} in one batch")
        if len(models_) > 1:
            raise StoreMetadataError(
                f"upsert: non-uniform embed_model {sorted(models_)} in one batch"
            )
        if self._gate is not None:
            gate_dim, gate_model = self._gate
            if next(iter(dims)) != gate_dim:
                raise StoreDimensionError(
                    f"upsert dim {next(iter(dims))} != ensure_collection dim {gate_dim}"
                )
            if next(iter(models_)) != gate_model:
                raise StoreMetadataError(
                    f"upsert model {next(iter(models_))!r} != ensure_collection model "
                    f"{gate_model!r}"
                )
        import qdrant_client.models as m

        name = self._cfg.collection
        for i in range(0, len(vectors), _qi._UPSERT_BATCH):
            chunk = vectors[i : i + _qi._UPSERT_BATCH]
            points = [
                m.PointStruct(id=point_id(v.chunk_id), vector=v.values, payload=dict(p))
                for v, p in zip(chunk, payloads[i : i + _qi._UPSERT_BATCH], strict=True)
            ]
            # wait=True (D9): the exception (e.g. a server dim mismatch) surfaces here,
            # not asynchronously after this call returns.
            # B023 is noise here: the lambda is awaited within this same loop iteration.
            await self._run(lambda cl: cl.upsert(name, points, wait=True))  # noqa: B023

    async def delete(self, ids: list[str]) -> None:
        import qdrant_client.models as m

        if not ids:
            return
        name = self._cfg.collection
        await self._run(
            lambda cl: cl.delete(
                name, points_selector=m.PointIdsList(points=[point_id(i) for i in ids])
            )
        )

    # -- janitor surface (D7) ---------------------------------------------

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        """Count-then-delete (D7): ``UpdateResult`` carries no count, so pre-count, then
        delete with ``wait=True``. ``None`` matches everything."""
        import qdrant_client.models as m

        name = self._cfg.collection
        filt = transpile_filter(filter)
        count = await self._run(lambda cl: cl.count(name, count_filter=filt, exact=True))
        n = int(count.count)
        if n == 0:
            return 0  # skip the delete round-trip entirely
        selector = m.FilterSelector(filter=filt if filt is not None else m.Filter(must=[]))
        await self._run(lambda cl: cl.delete(name, points_selector=selector, wait=True))
        return n

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        import qdrant_client.models as m

        if not ids:
            return
        name = self._cfg.collection
        # The server 404s when a PointIdsList names a missing point, but the contract
        # (and Fake semantics) say missing id = no-op: look up what actually exists.
        wanted = [point_id(i) for i in ids]
        existing = await self._run(lambda cl: cl.retrieve(name, ids=wanted, with_payload=False))
        if not existing:
            return  # every id missing — skip the set_payload round-trip
        await self._run(
            lambda cl: cl.set_payload(
                name,
                payload=payload,
                points=m.PointIdsList(points=[rec.id for rec in existing]),
                wait=True,
            )
        )

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        name = self._cfg.collection
        records, next_offset = await self._run(
            lambda cl: cl.scroll(
                name,
                limit=limit,
                offset=offset,
                with_payload=["chunk_id"],
            )
        )
        ids: list[str] = []
        for rec in records:
            cid = (rec.payload or {}).get("chunk_id")
            ids.append(str(cid) if cid is not None else str(rec.id))
        return ids, str(next_offset) if next_offset is not None else None

    # -- query (D10) -------------------------------------------------------

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        import qdrant_client.models as m

        name = self._cfg.collection
        qf = transpile_filter(filter)
        resp = await self._run(
            lambda cl: cl.query_points(
                name,
                query=vector,
                limit=top_k,
                query_filter=qf,
                with_payload=True,
                search_params=m.SearchParams(hnsw_ef=self._cfg.hnsw_ef_search),
            )
        )
        out: list[ScoredDoc] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            chunk_id = payload.get("chunk_id") or str(pt.id)
            out.append(
                ScoredDoc(
                    chunk_id=chunk_id,
                    score=(pt.score + 1) / 2,  # cosine [-1,1] -> [0,1]
                    payload=payload,
                    distance=float(pt.score),  # raw, un-normalized
                )
            )
        return out
