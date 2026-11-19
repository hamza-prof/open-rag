"""Task M10 (Task 8): janitor reconcile — orphan delete, backfill, stale saga repair (7.10/7.11).

The janitor runs AFTER a sync (or standalone): store ids vs manifest chunk ids → delete
orphans, backfill missing vectors by rebuilding from the manifest row, and compensate stale
``in_progress`` saga rows (fresh in-flight ones are left alone — they are still running).
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from open_rag.config.models import (
    FakeChunkerConfig,
    FakeEmbedderConfig,
    FakeMetadataConfig,
    FakeParserConfig,
    FakeSourceConfig,
    FakeStoreConfig,
)
from open_rag.core import DocumentRecord, Vector, doc_id_from_content
from open_rag.indexing.incremental import IncrementalIndexer
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.source import DocumentSource
from open_rag.interfaces.store import VectorStore
from tests.contracts.fakes import (
    FakeChunker,
    FakeEmbedder,
    FakeMetadataExtractor,
    FakeParser,
    FakeSource,
    FakeVectorStore,
)


def _uid(content: str) -> str:
    """The content-addressed doc_id the loader would mint for this content."""
    return doc_id_from_content(hashlib.sha256(content.encode("utf-8")).hexdigest())


def _spec(content: str, path: str) -> dict[str, Any]:
    return {"doc_id": _uid(content), "path": path, "content": content}


def _record(content: str, path: str, **overrides: Any) -> DocumentRecord:
    """A manifest row as a completed ingest would have written it."""
    fields: dict[str, Any] = {
        "doc_id": _uid(content),
        "path": path,
        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "metadata_hash": "m-" + _uid(content),
        "status": "committed",
        "updated_at": "2026-10-14T00:00:00",
        "parser_version": "fake:0.1",
        "chunker_version": "fake-chunk:0.1",
        "embed_model": "fake:v1",
        "embed_dims": 2,
        "chunk_ids": [],
    }
    fields.update(overrides)
    return DocumentRecord(**fields)


class _LoggingEmbedder(FakeEmbedder):
    """FakeEmbedder that records every wire (the embed call) text."""

    def __init__(self, cfg: FakeEmbedderConfig, wire: list[str]) -> None:
        super().__init__(cfg)
        self._wire = wire

    async def embed(self, texts: list[str]) -> list[Vector]:
        self._wire.extend(texts)
        return await super().embed(texts)


def _indexer(
    state: SQLiteStateStore,
    source: DocumentSource,
    store: VectorStore,
    *,
    embedder=None,
) -> IncrementalIndexer:
    return IncrementalIndexer(
        state,
        source=source,
        parser=FakeParser(FakeParserConfig()),
        chunker=FakeChunker(FakeChunkerConfig()),
        extractor=FakeMetadataExtractor(FakeMetadataConfig()),
        embedder=embedder or FakeEmbedder(FakeEmbedderConfig(dim=2)),
        store=store,
    )


@pytest.fixture
def state(tmp_path: Path) -> SQLiteStateStore:
    store = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def store() -> FakeVectorStore:
    return FakeVectorStore(FakeStoreConfig())


async def test_janitor_ignores_stale_in_progress(state, store) -> None:
    # Edge 7.10 — fresh in-flight rows are left alone; STALE in_progress rows are rolled back
    # (vectors + chunk rows + manifest row) — the next sync re-ingests them cleanly.
    docs = [_spec("live", "/d/live.md")]
    report = await _indexer(state, FakeSource(FakeSourceConfig(docs=docs)), store).sync()
    assert report.added == 1
    # a fresh in-flight row: never touched by the janitor. "Fresh" means NOW — a fixed date
    # here silently turned stale a month after it was written (the 2026-11-17 failure).
    state.upsert_doc(
        _record(
            "inflight",
            "/d/i.md",
            status="in_progress",
            updated_at=datetime.now(UTC).isoformat(),
        )
    )
    # a stale crash remnant: in_progress since 2020
    state.upsert_doc(
        _record("crashed", "/d/c.md", status="in_progress", updated_at="2020-01-01T00:00:00")
    )
    jan = await _indexer(state, FakeSource(FakeSourceConfig(docs=docs)), store).reconcile()
    assert jan.stale_repaired == 1
    assert state.get(_uid("crashed")) is None
    assert state.get_by_path("/d/c.md") is None
    fresh = state.get(_uid("inflight"))
    assert fresh is not None and fresh.status == "in_progress"  # untouched
    assert state.get_by_path("/d/live.md").status == "committed"  # committed rows untouched


async def test_backfill_after_vectorstore_loss(state, store) -> None:
    # Edge 7.11 — the store lost its data, manifest intact: reconcile rebuilds from the
    # manifest, embedding exactly what was missing, reproducing identical ids.
    wire: list[str] = []
    docs = [_spec("one\n\ntwo", "/d/a.md"), _spec("b", "/d/b.md")]
    await _indexer(
        state,
        FakeSource(FakeSourceConfig(docs=docs)),
        store,
        embedder=_LoggingEmbedder(FakeEmbedderConfig(dim=2), wire),
    ).sync()
    manifest_ids = {
        cid
        for doc_id in state.all_doc_ids()
        for cid in (state.get(doc_id).chunk_ids if state.get(doc_id) else [])
    }
    # FakeParser makes ONE chunk per doc: 2 docs -> 2 points
    assert store._points and len(manifest_ids) == 2
    store._points.clear()  # full store loss — the janitor's job is to undo it
    wire.clear()
    jan = await _indexer(
        state,
        FakeSource(FakeSourceConfig(docs=docs)),
        store,
        embedder=_LoggingEmbedder(FakeEmbedderConfig(dim=2), wire),
    ).reconcile()
    assert (jan.backfilled_docs, jan.backfilled_vectors) == (2, 2)
    assert sorted(store._points) == sorted(manifest_ids)  # ids reproduced exactly
    assert sorted(wire) == sorted(["one\n\ntwo", "b"])  # exactly what was missing
    assert jan.orphans_deleted == 0


async def test_orphan_vectors_deleted(state, store) -> None:
    # A point in the store that the manifest does not know: the janitor deletes it and
    # touches nothing that is manifest-owned.
    docs = [_spec("live", "/d/live.md")]
    await _indexer(state, FakeSource(FakeSourceConfig(docs=docs)), store).sync()
    manifest_ids = set(store._points)
    store._points["orphan-point"] = ([0.0, 0.0], {"chunk_id": "orphan-point"})
    jan = await _indexer(state, FakeSource(FakeSourceConfig(docs=docs)), store).reconcile()
    assert jan.orphans_deleted == 1
    assert set(store._points) == manifest_ids
    assert state.get(_uid("live")) is not None


async def test_janitor_no_older_reproducible_row_uses_config_fallback(state, store) -> None:
    # A manifest row whose recorded parser/chunker versions no longer resolve: the janitor
    # rebuilds with the CONFIGURED stages instead and says so in the report.
    wire: list[str] = []
    await _indexer(
        state,
        FakeSource(FakeSourceConfig(docs=[_spec("lost\n\ndata", "/d/a.md")])),
        store,
        embedder=_LoggingEmbedder(FakeEmbedderConfig(dim=2), wire),
    ).sync()
    old = state.get(_uid("lost\n\ndata"))
    state.upsert_doc(
        _record(  # an old-era row: recorded versions predate the configured ones
            "lost\n\ndata",
            "/d/a.md",
            parser_version="ancient:0.0",
            chunker_version="ancient-chunk:0.0",
            chunk_ids=old.chunk_ids if old else [],
        )
    )
    store._points.clear()
    wire.clear()
    jan = await _indexer(
        state,
        FakeSource(FakeSourceConfig(docs=[_spec("lost\n\ndata", "/d/a.md")])),
        store,
        embedder=_LoggingEmbedder(FakeEmbedderConfig(dim=2), wire),
    ).reconcile()
    assert jan.backfilled_docs == 1
    assert jan.version_fallbacks == 1
    assert wire == ["lost\n\ndata"]  # rebuilt with the current (configured) stages
