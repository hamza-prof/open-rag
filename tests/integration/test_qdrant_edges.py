"""§6 edge cases live (M9, Task 6) — edges 6.2/6.4–6.10 against real Qdrant.

6.7's dead-port half needs no docker (a REST client pointed at a closed port); everything
else skips cleanly without containers. The stub-client suite covers the same behaviors
offline; this file proves the client-shape assumptions the stub hard-codes.
"""

from __future__ import annotations

import asyncio
import socket

import httpx
import pytest
import qdrant_client.models as m
from qdrant_client.http.exceptions import ResponseHandlingException

import open_rag.stores._qdrant_internal as qi
from open_rag.config.models import QdrantStoreConfig
from open_rag.core import Vector
from open_rag.stores import StoreDimensionError, StoreMetadataError
from open_rag.stores.qdrant import QdrantVectorStore

pytestmark = [pytest.mark.integration]

MODEL = "ollama:test-model"
OTHER_MODEL = "openai:text-embedding-3-small"


def _vec(chunk_id: str, dim: int = 4) -> Vector:
    return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=MODEL)


async def test_edge_6_2_dim_gate_live_no_partial_write(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    info = await qdrant_client.get_collection(qdrant_config.collection)
    assert info.config.params.vectors.size == 4
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, MODEL)  # wrong dim on the SAME collection
    # a bare pre-existing collection with the wrong dim is rejected, untouched
    bare = f"{qdrant_config.collection}-wrongdim"
    await qdrant_client.create_collection(
        bare, vectors_config=m.VectorParams(size=4, distance=m.Distance.COSINE)
    )
    try:
        wrong = QdrantVectorStore(
            qdrant_config.model_copy(update={"collection": bare}), client=qdrant_client
        )
        with pytest.raises(StoreDimensionError):
            await wrong.ensure_collection(8, MODEL)
        assert (await qdrant_client.get_collection(bare)).config.metadata is None
    finally:
        await qdrant_client.delete_collection(bare)


async def test_edge_6_10_model_gate_and_bare_backfill_live(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, OTHER_MODEL)
    # bare collection (created raw, no metadata) gets backfilled on first ensure
    bare = f"{qdrant_config.collection}-bare"
    await qdrant_client.create_collection(
        bare, vectors_config=m.VectorParams(size=4, distance=m.Distance.COSINE)
    )
    bare_store = QdrantVectorStore(
        qdrant_config.model_copy(update={"collection": bare}), client=qdrant_client
    )
    await bare_store.ensure_collection(4, MODEL)
    meta = (await qdrant_client.get_collection(bare)).config.metadata
    assert meta is not None and meta.get("embedding_model") == MODEL
    # wrong-dim bare collection: typed error, metadata never written
    bad = f"{qdrant_config.collection}-baddim"
    await qdrant_client.create_collection(
        bad, vectors_config=m.VectorParams(size=8, distance=m.Distance.COSINE)
    )
    try:
        bad_store = QdrantVectorStore(
            qdrant_config.model_copy(update={"collection": bad}), client=qdrant_client
        )
        with pytest.raises(StoreDimensionError):
            await bad_store.ensure_collection(4, MODEL)
        assert (await qdrant_client.get_collection(bad)).config.metadata is None
    finally:
        await qdrant_client.delete_collection(bad)


async def test_edge_6_5_concurrent_upsert_same_chunk_id(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    await asyncio.gather(
        store.upsert([_vec("c1")], [{"chunk_id": "c1", "tag": "a"}]),
        store.upsert([_vec("c1")], [{"chunk_id": "c1", "tag": "b"}]),
    )
    count = await qdrant_client.count(qdrant_config.collection, exact=True)
    assert count.count == 1  # same point id → last-write-wins, never a duplicate


async def test_edge_6_6_large_batch_upsert_count(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    n = 600
    vecs = [_vec(f"c{i}") for i in range(n)]
    payloads = [{"chunk_id": f"c{i}", "doc_id": f"d{i % 10}"} for i in range(n)]
    await store.upsert(vecs, payloads)
    count = await qdrant_client.count(qdrant_config.collection, exact=True)
    assert count.count == n


async def test_edge_6_9_filter_queries_and_delete_by_filter_live(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    payloads = [
        {
            "chunk_id": f"c{i}",
            "status": "committed" if i % 2 else "in_progress",
            "page": i,
            "doc_id": f"d{i % 3}",
        }
        for i in range(6)
    ]
    await store.upsert([_vec(f"c{i}") for i in range(6)], payloads)
    committed = await store.query(
        [0.1] * 4,
        top_k=10,
        filter={"must": [{"field": "status", "match": "committed"}]},
    )
    assert {r.chunk_id for r in committed} == {"c1", "c3", "c5"}
    later_pages = await store.query(
        [0.1] * 4,
        top_k=10,
        filter={"must_not": [{"field": "page", "range": {"lte": 1}}]},
    )
    assert {r.chunk_id for r in later_pages} == {"c2", "c3", "c4", "c5"}
    or_match = await store.query(
        [0.1] * 4,
        top_k=10,
        filter={"should": [{"field": "doc_id", "match": "d0"}, {"field": "doc_id", "match": "d1"}]},
    )
    assert {r.chunk_id for r in or_match} >= {"c0", "c1"}  # should = OR
    n = await store.delete_by_filter({"must": [{"field": "page", "range": {"lt": 2}}]})
    assert n == 2  # pages 0, 1
    count = await qdrant_client.count(qdrant_config.collection, exact=True)
    assert count.count == 4


async def test_edge_6_8_score_normalization_live(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    await store.upsert(
        [_vec("c1"), Vector(chunk_id="c2", values=[-0.1] * 4, embed_dims=4, embed_model=MODEL)],
        [{"chunk_id": "c1"}, {"chunk_id": "c2"}],
    )
    results = await store.query([0.1] * 4, top_k=2)
    by_id = {r.chunk_id: r for r in results}
    assert by_id["c1"].score == pytest.approx(1.0, abs=1e-6)  # self-query
    assert by_id["c2"].score == pytest.approx(0.0, abs=1e-6)  # negated vector
    for r in results:
        assert -1.0 <= r.distance <= 1.0  # raw cosine kept in .distance
    assert by_id["c1"].score == pytest.approx((by_id["c1"].distance + 1) / 2, abs=1e-9)


def _dead_port() -> int:
    """Bind-and-release an ephemeral port — never the compose-published 6333."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]  # type: ignore[return-value]


async def test_edge_6_7_dead_port_retries_then_raises(monkeypatch):
    """No docker needed: REST against a guaranteed-dead port. REST wraps the transport
    error as ``ResponseHandlingException``; retryable (wraps httpx.ConnectError), so
    exactly _MAX_ATTEMPTS failures before the re-raise."""
    import open_rag.stores.qdrant as qmod

    seen: list[BaseException] = []
    orig = qmod._is_retryable

    def counting(exc: BaseException) -> bool:
        seen.append(exc)
        return orig(exc)

    monkeypatch.setattr(qmod, "_is_retryable", counting)
    port = _dead_port()
    # dead-port precondition (review F1): something must NOT be listening —
    # a compose-published 6333 here would silently hit a live Qdrant instead.
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", port)) != 0
    cfg = QdrantStoreConfig(
        host=f"http://127.0.0.1:{port}", grpc_port=1, prefer_grpc=False, collection="dead"
    )
    store = QdrantVectorStore(cfg)
    with pytest.raises(ResponseHandlingException) as excinfo:
        await store.ensure_collection(4, MODEL)
    assert isinstance(excinfo.value.source, httpx.ConnectError)
    assert len(seen) == 3  # three attempts, then exhaustion re-raises


async def test_edge_6_4_delete_and_list_ids_live(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    await store.upsert([_vec("c1"), _vec("c2")], [{"chunk_id": "c1"}, {"chunk_id": "c2"}])
    await store.delete(["c1", "ghost"])  # ghost: no-op
    count = await qdrant_client.count(qdrant_config.collection, exact=True)
    assert count.count == 1
    page, nxt = await store.list_ids(10)
    assert set(page) == {"c2"}
    assert nxt is None
    await store.delete([])  # empty is a no-op


async def test_edge_6_1_payload_indexes_created_live(qdrant_client, qdrant_config):
    store = QdrantVectorStore(qdrant_config, client=qdrant_client)
    await store.ensure_collection(4, MODEL)
    info = await qdrant_client.get_collection(qdrant_config.collection)
    fields = {str(k) for k in (info.payload_schema or {})}
    assert fields >= {f for f, _ in qi._PAYLOAD_INDEXES}
