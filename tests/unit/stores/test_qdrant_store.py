"""``QdrantVectorStore`` unit suite (M9) run against an offline stub client.

Collection-shape (6.1), gate ordering (6.2/6.10 "no partial write"), batch slicing (6.6),
delete/set_payload/list_ids mappings, score normalization (6.8), and tenacity retry (6.7).
The live-testcontainers suite is Task 5/6.
"""

from __future__ import annotations

from typing import Any

import pytest

import open_rag.stores._qdrant_internal as qi
from open_rag.config.models import QdrantStoreConfig
from open_rag.core import Vector
from open_rag.stores import StoreDimensionError, StoreMetadataError
from open_rag.stores.qdrant import QdrantVectorStore
from tests.unit.stores._stub import _StubClient

DIM = 4
MODEL = "ollama:nomic-embed-text"


def make_cfg(**overrides: Any) -> QdrantStoreConfig:
    overrides.setdefault("collection", "m9")
    return QdrantStoreConfig(host="http://localhost", **overrides)


def make_store(client: _StubClient, **cfg_overrides: Any) -> QdrantVectorStore:
    return QdrantVectorStore(make_cfg(**cfg_overrides), client=client)  # type: ignore[arg-type]


def make_vector(chunk_id: str, dim: int = DIM, model: str = MODEL) -> Vector:
    return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)


# --- ensure_collection (D5/D6) -------------------------------------------


async def test_ensure_creates_collection_with_metadata_and_indexes():
    client = _StubClient()
    cfg = make_cfg(quantization="none")
    await make_store(client, quantization="none").ensure_collection(DIM, MODEL)
    col = client.collections["m9"]
    assert col["meta"] == {"embedding_model": MODEL, "embedding_dimensions": DIM}
    assert {f for f, _ in col["indexes"]} == {
        "doc_id",
        "source",
        "content_hash",
        "chunk_id",
        "section",
        "status",
        "page",
        "created_at",
    }
    create_kwargs = col["create_kwargs"]
    assert create_kwargs["hnsw_config"].m == cfg.hnsw_m
    assert create_kwargs["hnsw_config"].ef_construct == cfg.hnsw_ef_construct
    assert create_kwargs["quantization_config"] is None  # quantization="none"


async def test_ensure_scalar_quantization_when_configured():
    client = _StubClient()
    await make_store(client).ensure_collection(DIM, MODEL)  # default quantization="scalar"
    q = client.collections["m9"]["create_kwargs"]["quantization_config"]
    assert q is not None
    assert q.scalar is not None  # scalar quantization requested


async def test_ensure_dim_mismatch_raises_typed_before_mutation():
    """Size check FIRST (D6): a bare collection with the wrong dim gets nothing written."""
    client = _StubClient()
    client.collections["bare"] = {
        "points": {"old": ([0.0], {})},
        "meta": None,
        "indexes": [],
        "size": DIM,
        "create_kwargs": {},
    }
    with pytest.raises(StoreDimensionError, match="bare"):
        await make_store(client, collection="bare").ensure_collection(8, MODEL)
    col = client.collections["bare"]
    assert col["meta"] is None  # no metadata backfill
    assert col["indexes"] == []  # no payload indexes
    assert "old" in col["points"]  # existing data untouched


async def test_ensure_model_mismatch_raises_typed():
    client = _StubClient()
    await make_store(client).ensure_collection(DIM, MODEL)
    with pytest.raises(StoreMetadataError):
        await make_store(client).ensure_collection(DIM, "openai:text-embedding-3-small")


async def test_ensure_bare_collection_backfills_metadata():
    client = _StubClient()
    await make_store(client).ensure_collection(DIM, MODEL)
    client.collections["bare"] = {
        "points": {},
        "meta": None,
        "indexes": [],
        "size": DIM,
        "create_kwargs": {},
    }
    await make_store(client, collection="bare").ensure_collection(DIM, MODEL)
    col = client.collections["bare"]
    assert col["meta"] == {"embedding_model": MODEL, "embedding_dimensions": DIM}
    assert client.calls.get("update_collection", 0) == 1
    assert len(col["indexes"]) == 8  # bare collection still gets payload indexes


async def test_ensure_idempotent_second_call():
    client = _StubClient()
    await make_store(client).ensure_collection(DIM, MODEL)
    await make_store(client).ensure_collection(DIM, MODEL)
    assert client.calls.get("create_collection", 0) == 1


# --- upsert (D9) ---------------------------------------------------------


async def test_upsert_empty_is_noop():
    client = _StubClient()
    await make_store(client).upsert([], [])  # no ensure needed — empty short-circuits first
    assert client.calls.get("upsert", 0) == 0


async def test_upsert_maps_uuid5_and_batches():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    n = 5
    vectors = [make_vector(f"c{i}") for i in range(n)]
    payloads = [{"chunk_id": f"c{i}"} for i in range(n)]
    saved = qi._UPSERT_BATCH
    qi._UPSERT_BATCH = 2
    try:
        await store.upsert(vectors, payloads)
    finally:
        qi._UPSERT_BATCH = saved
    col = client.collections["m9"]
    assert sorted(col["points"]) == sorted(qi.point_id(f"c{i}") for i in range(n))
    assert client.calls.get("upsert", 0) == 3  # batches of 2 + 2 + 1
    for i in range(n):
        _, p = col["points"][qi.point_id(f"c{i}")]
        assert p == {"chunk_id": f"c{i}"}


async def test_upsert_gate_refuses_nonuniform_dim_or_model():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    with pytest.raises(StoreDimensionError):
        await store.upsert(
            [make_vector("c1"), make_vector("c2", dim=8)], [{"chunk_id": "c1"}, {"chunk_id": "c2"}]
        )
    with pytest.raises(StoreMetadataError):
        await store.upsert(
            [make_vector("c1"), make_vector("c3", model="openai:x")],
            [{"chunk_id": "c1"}, {"chunk_id": "c3"}],
        )
    assert client.collections["m9"]["points"] == {}  # no partial write


# --- delete / delete_by_filter / set_payload / list_ids ------------------


async def test_delete_maps_and_is_noop_for_missing():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert([make_vector("c1")], [{"chunk_id": "c1", "page": 1}])
    await store.delete(["c1", "ghost"])
    assert client.collections["m9"]["points"] == {}
    assert client.calls.get("set_payload", 0) == 0


async def test_delete_by_filter_count_then_delete():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert(
        [make_vector(f"c{i}") for i in range(3)],
        [{"chunk_id": f"c{i}", "doc_id": "d1" if i < 2 else "d2"} for i in range(3)],
    )
    n = await store.delete_by_filter({"must": [{"field": "doc_id", "match": "d1"}]})
    assert n == 2
    assert len(client.collections["m9"]["points"]) == 1
    n_all = await store.delete_by_filter(None)
    assert n_all == 1
    assert client.collections["m9"]["points"] == {}


async def test_delete_by_filter_zero_matches():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert([make_vector("c1")], [{"chunk_id": "c1", "doc_id": "d1"}])
    n = await store.delete_by_filter({"must": [{"field": "doc_id", "match": "nope"}]})
    assert n == 0
    assert len(client.collections["m9"]["points"]) == 1  # delete never invoked
    assert client.calls.get("delete", 0) == 0


async def test_set_payload_maps_chunk_ids():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert([make_vector("c1")], [{"chunk_id": "c1", "page": 1}])
    await store.set_payload(["c1"], {"page": 9})
    _, p = client.collections["m9"]["points"][qi.point_id("c1")]
    assert p == {"chunk_id": "c1", "page": 9}  # merge, not replace


async def test_set_payload_missing_id_is_noop_not_404():
    """Contract: missing chunk_id = no-op (Fake semantics). Qdrant 404s on a missing
    point id, so the store must filter to existing ids via retrieve first."""
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert([make_vector("c1")], [{"chunk_id": "c1", "page": 1}])
    await store.set_payload(["c1", "ghost"], {"page": 2})  # mixed present+missing: no raise
    _, p = client.collections["m9"]["points"][qi.point_id("c1")]
    assert p == {"chunk_id": "c1", "page": 2}
    assert len(client.collections["m9"]["points"]) == 1
    sp = client.calls.get("set_payload", 0)  # delta anchors for the no-op halves
    await store.set_payload(["ghost"], {"page": 3})  # all-missing: no-op
    assert client.calls.get("set_payload", 0) == sp  # never round-tripped for ghosts only
    rp = client.calls.get("retrieve", 0)
    await store.set_payload([], {"page": 4})  # empty ids: no-op, not even the lookup
    assert client.calls.get("retrieve", 0) == rp


async def test_list_ids_scroll_roundtrip():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    cids = [f"c{i}" for i in range(5)]
    await store.upsert([make_vector(c) for c in cids], [{"chunk_id": c} for c in cids])
    # scroll order is id-ordered (uuid strings), not insertion order — page set, not sequence
    collected: list[str] = []
    offset: str | None = None
    for _ in range(10):
        page, offset = await store.list_ids(3, offset)
        assert set(page) <= set(cids)
        assert not (set(page) & set(collected))  # disjoint pages
        collected.extend(page)
        if offset is None:
            break
    assert set(collected) == set(cids)  # all ids seen exactly once
    assert len(collected) == 5


# --- query (D10) ---------------------------------------------------------


async def test_query_scores_normalized_and_raw_distance_kept():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert([make_vector("c1")], [{"chunk_id": "c1", "doc_id": "d"}])
    results = await store.query([0.1] * DIM, top_k=10)
    assert results[0].chunk_id == "c1"
    assert results[0].score == pytest.approx(1.0)  # (cosine + 1) / 2 of identical vectors
    assert results[0].distance == pytest.approx(1.0)  # raw cosine similarity, un-normalized
    assert all(0.0 <= r.score <= 1.0 for r in results)


async def test_query_passes_transpiled_filter():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert(
        [make_vector("c1"), make_vector("c2")],
        [{"chunk_id": "c1", "status": "committed"}, {"chunk_id": "c2", "status": "in_progress"}],
    )
    results = await store.query(
        [0.1] * DIM,
        top_k=1,
        filter={"must_not": [{"field": "status", "match": "in_progress"}]},
    )
    assert [r.chunk_id for r in results] == ["c1"]


async def test_query_chunk_id_falls_back_to_point_id():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    await store.upsert([make_vector("c1")], [{"doc_id": "d1"}])  # payload lacks chunk_id
    results = await store.query([0.1] * DIM, top_k=5)
    assert results[0].chunk_id == qi.point_id("c1")  # fallback: str(pt.id), no crash


# --- retry (D8) ----------------------------------------------------------


async def test_retry_on_transient_then_success():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    client.fail_next["upsert"] = 1  # TimeoutError (retryable) on the first attempt
    await store.upsert([make_vector("c1")], [{"chunk_id": "c1"}])
    assert len(client.collections["m9"]["points"]) == 1
    assert client.calls.get("upsert", 0) == 1  # failed attempt pre-counts; second succeeded


async def test_retry_not_triggered_on_non_retryable():
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    client.fail_next["upsert"] = 1
    client.fail_mode["upsert"] = "value"  # ValueError (non-retryable)
    with pytest.raises(ValueError):
        await store.upsert([make_vector("c1")], [{"chunk_id": "c1"}])
    assert client.collections["m9"]["points"] == {}


async def test_retry_exhausts_three_attempts():
    pytest.importorskip("tenacity")
    client = _StubClient()
    store = make_store(client)
    await store.ensure_collection(DIM, MODEL)
    client.fail_next["upsert"] = 99  # retryable failure every attempt
    with pytest.raises(TimeoutError):
        await store.upsert([make_vector("c1")], [{"chunk_id": "c1"}])
    assert client.collections["m9"]["points"] == {}


# --- retry policy edges (found live, Task 6) -----------------------------


def test_is_retryable_rest_wrapped_transport_error():
    """REST mode wraps transport faults in ResponseHandlingException (verified live:
    dead port → ResponseHandlingException(httpx.ConnectError)); only retryable when the
    wrapped source is a transport fault."""
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    from open_rag.stores.qdrant import _is_retryable

    wrapped = ResponseHandlingException(httpx.ConnectError("dead port"))
    assert _is_retryable(wrapped)
    assert wrapped.source is wrapped.__cause__ or wrapped.source is not None
    permanent = ResponseHandlingException(ValueError("bad request shape"))
    assert not _is_retryable(permanent)
    assert not _is_retryable(ValueError("bad filter"))
    assert _is_retryable(TimeoutError("stub"))
