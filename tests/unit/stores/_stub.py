"""In-memory ``_StubClient`` for offline ``QdrantVectorStore`` tests (M9, Task 4).

Mirrors the real ``AsyncQdrantClient``'s return shapes using live ``qdrant_client.models``
pydantic models (a main dep), so the store's orchestration (gates, batching, uuid5 mapping,
score math, tenacity) is exercised offline. ``upsert`` raises ``ValueError`` when a vector's
length ≠ the collection's configured size — the ``wait=True`` surfacing shape. Calls and
failures are recordable: ``calls`` counts non-failing invokes, ``fail_next[op]`` raises
``TimeoutError`` (a retryable shape) for the next *op* invocations before delegating.
"""

from __future__ import annotations

import math
from typing import Any

import qdrant_client.models as m

__all__ = ["_StubClient"]


class _StubClient:
    """The subset of ``AsyncQdrantClient`` that ``open_rag.stores.qdrant`` calls."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.calls: dict[str, int] = {}
        self.fail_next: dict[str, int] = {}
        self.fail_mode: dict[str, str] = {}  # "timeout" (default) | "value" (non-retryable)

    # -- bookkeeping -----------------------------------------------------
    def _note(self, op: str) -> None:
        if self.fail_next.get(op, 0) > 0:
            self.fail_next[op] -= 1
            if self.fail_mode.get(op) == "value":
                raise ValueError(f"stub: non-retryable failure in {op}")
            raise TimeoutError("stub: transient failure")
        self.calls[op] = self.calls.get(op, 0) + 1

    def _col(self, name: str) -> dict[str, Any]:
        return self.collections.setdefault(
            name,
            {"points": {}, "meta": None, "indexes": [], "size": None, "create_kwargs": {}},
        )

    def _info(self, name: str) -> m.CollectionInfo:
        col = self._col(name)
        vectors = (
            m.VectorParams(size=col["size"], distance=m.Distance.COSINE)
            if col["size"] is not None
            else None
        )
        return m.CollectionInfo(
            status=m.CollectionStatus.GREEN,
            optimizer_status=m.OptimizersStatusOneOf.OK,
            segments_count=1,
            config=m.CollectionConfig(
                params=m.CollectionParams(vectors=vectors, metadata=col["meta"]),
                hnsw_config=m.HnswConfig(m=8, ef_construct=100, full_scan_threshold=10_000),
                optimizer_config=m.OptimizersConfig(default_segment_number=1, flush_interval_sec=1),
                wal_config=m.WalConfig(wal_capacity_mb=1, wal_segments_ahead=1),
                quantization_config=None,
                strict_mode_config={},
                metadata=col["meta"],
            ),
            payload_schema={
                f: m.PayloadIndexInfo(
                    data_type=m.PayloadSchemaType[k.upper()], params=None, points=0
                )
                for f, k in col["indexes"]
            },
        )

    def _filter_to_dsl(self, filt: Any) -> dict[str, Any] | None:
        """qdrant Filter back to the canonical DSL, so _fake_matches can judge it."""
        if filt is None:
            return None
        dumped = filt.model_dump(exclude_none=True)
        out: dict[str, Any] = {}
        for branch in ("must", "must_not", "should"):
            conds = dumped.get(branch)
            if not conds:
                continue
            canonical: list[dict[str, Any]] = []
            for c in conds:
                match = c.get("match") or {}
                if "value" in match:
                    canonical.append({"field": c["key"], "match": match["value"]})
                elif "any" in match:
                    canonical.append({"field": c["key"], "match": match["any"]})
                elif c.get("range") or c.get("datetime_range"):
                    rng = c.get("range") or c["datetime_range"]
                    canonical.append({"field": c["key"], "range": rng})
                else:
                    raise AssertionError(f"stub cannot canonicalize condition: {c!r}")
            out[branch] = canonical
        return out

    # -- client API (subset) ---------------------------------------------
    async def collection_exists(self, name: str) -> bool:
        self._note("collection_exists")
        return name in self.collections

    async def get_collection(self, name: str) -> m.CollectionInfo:
        self._note("get_collection")
        return self._info(name)

    async def create_collection(self, name: str, vectors_config: Any, **kwargs: Any) -> bool:
        self._note("create_collection")
        col = self._col(name)
        col["size"] = vectors_config.size
        col["meta"] = kwargs.get("metadata")
        col["create_kwargs"] = dict(kwargs)
        return True

    async def update_collection(self, name: str, **kwargs: Any) -> Any:
        self._note("update_collection")
        col = self._col(name)
        if kwargs.get("metadata"):
            stored = dict(col["meta"] or {})
            stored.update(kwargs["metadata"])  # update_collection metadata MERGES (verified)
            col["meta"] = stored
        return self._info(name)

    async def create_payload_index(self, name: str, field_name: str, field_schema: Any) -> Any:
        self._note("create_payload_index")
        self._col(name)["indexes"].append((field_name, field_schema))
        return None

    async def upsert(self, name: str, points: list[Any], **kwargs: Any) -> Any:
        self._note("upsert")
        col = self._col(name)
        if col["size"] is None:
            raise ValueError("collection not created")
        for p in points:
            if len(p.vector) != col["size"]:
                raise ValueError(f"dim mismatch: expected {col['size']}, got {len(p.vector)}")
            col["points"][str(p.id)] = (list(p.vector), dict(p.payload))
        return m.UpdateResult(operation_id=0, status=m.UpdateStatus.COMPLETED)

    async def delete(self, name: str, points_selector: Any, **kwargs: Any) -> Any:
        self._note("delete")
        col = self._col(name)
        if hasattr(points_selector, "points"):
            doomed = [str(pt) for pt in points_selector.points]
        else:  # FilterSelector — judge against the canonical DSL
            from tests.contracts.fakes import _fake_matches

            dsl = self._filter_to_dsl(points_selector.filter)
            doomed = (
                list(col["points"])
                if dsl is None
                else [pid for pid, (_, p) in col["points"].items() if _fake_matches(dsl, p)]
            )
        for pid in doomed:
            col["points"].pop(pid, None)  # delete-missing is a no-op
        return m.UpdateResult(operation_id=0, status=m.UpdateStatus.COMPLETED)

    async def count(self, name: str, **kwargs: Any) -> m.CountResult:
        self._note("count")
        col = self._col(name)
        dsl = self._filter_to_dsl(kwargs.get("count_filter"))
        if dsl is None:
            matched: list[str] = list(col["points"])
        else:
            from tests.contracts.fakes import _fake_matches

            matched = [
                pid for pid, (_, payload) in col["points"].items() if _fake_matches(dsl, payload)
            ]
        return m.CountResult(count=len(matched))

    async def set_payload(self, name: str, payload: Any, points: Any = None, **kwargs: Any) -> None:
        selector = points if points is not None else kwargs.get("points_selector")
        self._note("set_payload")
        col = self._col(name)
        missing = [str(pid) for pid in selector.points if str(pid) not in col["points"]]
        if missing:  # server 404s ("No point with id ... found") — verified live (M9 fix pass)
            raise ValueError(f"No point with id {missing[0]} found")
        for pid in selector.points:
            vals, old = col["points"][str(pid)]
            col["points"][str(pid)] = (vals, {**old, **payload})
        return None

    async def retrieve(self, name: str, ids: list[Any], **kwargs: Any) -> list[m.Record]:
        self._note("retrieve")
        col = self._col(name)
        return [m.Record(id=str(pid), payload=None) for pid in ids if str(pid) in col["points"]]

    async def scroll(self, name: str, **kwargs: Any) -> tuple[list[m.Record], Any]:
        self._note("scroll")
        col = self._col(name)
        with_payload = kwargs.get("with_payload")
        limit = kwargs.get("limit", 10)
        offset = kwargs.get("offset")
        pids = sorted(col["points"])
        if offset is not None:
            pids = pids[pids.index(str(offset)) + 1 :]
        records: list[m.Record] = []
        for pid in pids:
            payload = dict(col["points"][pid][1])
            if isinstance(with_payload, list):
                payload = {k: v for k, v in payload.items() if k in with_payload}
            elif not with_payload:
                payload = {}
            records.append(m.Record(id=pid, payload=payload or None))
            if len(records) >= limit:
                break
        next_offset = records[-1].id if records and len(records) >= limit else None
        return records, next_offset

    async def query_points(self, name: str, **kwargs: Any) -> Any:
        import qdrant_client.http.models as m

        self._note("query_points")
        col = self._col(name)
        query: list[float] = kwargs["query"]
        na = math.sqrt(sum(a * a for a in query))
        scored: list[m.ScoredPoint] = []
        for pid, (vec, payload) in col["points"].items():
            nb = math.sqrt(sum(b * b for b in vec))
            # raw cosine similarity, as Qdrant's COSINE returns it
            sim = sum(a * b for a, b in zip(query, vec, strict=True)) / (na * nb)
            scored.append(m.ScoredPoint(id=pid, version=1, score=sim, payload=payload or None))
        scored.sort(key=lambda sp: sp.score, reverse=True)
        return m.QueryResponse(points=scored[: kwargs.get("limit", 10)])

    async def delete_collection(self, name: str) -> None:
        self.collections.pop(name, None)

    async def close(self) -> None:
        return None
