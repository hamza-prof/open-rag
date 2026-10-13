"""Task M10 (Task 6): classify pass — hash gate, source-error abort, wipe guards (7.7/7.9/7.13)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from open_rag.config.models import (
    FakeChunkerConfig,
    FakeEmbedderConfig,
    FakeMetadataConfig,
    FakeParserConfig,
    FakeSourceConfig,
    FakeStoreConfig,
)
from open_rag.core import DocumentRecord, DocumentRef, doc_id_from_content
from open_rag.indexing._errors import LargeDeletionRefusedError
from open_rag.indexing.incremental import IncrementalIndexer
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.source import DocumentSource
from tests.contracts.fakes import (
    FakeChunker,
    FakeEmbedder,
    FakeMetadataExtractor,
    FakeParser,
    FakeSource,
    FakeVectorStore,
)


def _hash(content: str) -> str:
    """The raw-bytes hash FakeSource computes (sha256 of utf-8 content)."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _uid(content: str) -> str:
    """The content-addressed doc_id the loader uses for this content."""
    return doc_id_from_content(_hash(content))


def _spec(content: str, path: str, mtime: float = 100.0) -> dict[str, object]:
    return {"doc_id": _uid(content), "path": path, "content": content, "mtime": mtime}


def _record(content: str, path: str) -> DocumentRecord:
    return DocumentRecord(
        doc_id=_uid(content),
        path=path,
        content_hash=_hash(content),
        metadata_hash=f"m-{_uid(content)}",
        status="committed",  # type: ignore[arg-type]
        updated_at="2026-10-13T00:00:00",
        parser_version="fake:0.1",
        chunker_version="fake-chunk:0.1",
        embed_model="fake:v1",
        embed_dims=2,
    )


class _BrokenSource(DocumentSource):
    """list_documents always raises (edge 7.9's broken source)."""

    __config_model__ = FakeSourceConfig

    @property
    def connector_type(self) -> str:
        return "broken"

    async def list_documents(self):  # type: ignore[override]
        raise OSError("source unavailable")
        yield  # pragma: no cover

    def read(self, ref: DocumentRef) -> bytes:
        raise OSError("source unavailable")


def _indexer(state: SQLiteStateStore, source: DocumentSource) -> IncrementalIndexer:
    return IncrementalIndexer(
        state,
        source=source,
        parser=FakeParser(FakeParserConfig()),
        chunker=FakeChunker(FakeChunkerConfig()),
        extractor=FakeMetadataExtractor(FakeMetadataConfig()),
        embedder=FakeEmbedder(FakeEmbedderConfig(dim=2)),
        store=FakeVectorStore(FakeStoreConfig()),
    )


def _seed_manifest(state: SQLiteStateStore, *contents_and_paths: tuple[str, str]) -> None:
    for content, path in contents_and_paths:
        state.upsert_doc(_record(content, path))


@pytest.fixture
def state(tmp_path: Path) -> SQLiteStateStore:
    store = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


async def test_mtime_only_change_is_noop(state) -> None:
    # Edge 7.7 — mtime is forgeable and never authority: same raw bytes touched -> unchanged.
    _seed_manifest(state, ("same content", "/d/a.md"))
    source = FakeSource(FakeSourceConfig(docs=[_spec("same content", "/d/a.md", mtime=999.0)]))
    report = await _indexer(state, source).sync()
    assert (report.added, report.modified, report.unchanged, report.moved, report.deleted) == (
        0,
        0,
        1,
        0,
        0,
    )


async def test_source_enumeration_error_aborts_deleting_nothing(state) -> None:
    # Edge 7.9 — list_documents raising must abort the pass; nothing is ever deleted.
    _seed_manifest(state, ("a", "/d/a.md"), ("b", "/d/b.md"))
    before = state.get(_uid("a")), state.chunk_index(_uid("a"))
    with pytest.raises(OSError, match="source unavailable"):
        await _indexer(state, _BrokenSource()).sync()
    after = state.get(_uid("a")), state.chunk_index(_uid("a"))
    assert before == after
    assert state.get(_uid("b")) == _record("b", "/d/b.md")


async def test_empty_incoming_refused(state) -> None:
    # Edge 7.13 — an empty listing is almost always a broken source, not an empty folder.
    _seed_manifest(state, ("a", "/d/a.md"))
    source = FakeSource(FakeSourceConfig(docs=[]))
    with pytest.raises(LargeDeletionRefusedError, match="empty"):
        await _indexer(state, source).sync()
    assert state.get(_uid("a")).content_hash == _hash("a")


async def test_empty_fresh_corpus_runs_clean(state) -> None:
    # Edge 7.13 nuance — an empty listing over an EMPTY manifest is a clean zero-count
    # pass, never the refuse-to-wipe error (there is nothing to wipe; M16 pins this).
    report = await _indexer(state, FakeSource(FakeSourceConfig(docs=[]))).sync()
    assert (report.added, report.modified, report.unchanged, report.deleted) == (0, 0, 0, 0)


async def test_large_deletion_refused_unless_allowed(state) -> None:
    # Edge 7.13 — deleting more than half the manifest needs the explicit allow_wipe opt-in.
    _seed_manifest(state, ("a", "/d/a.md"), ("b", "/d/b.md"), ("c", "/d/c.md"), ("d", "/d/d.md"))
    source = FakeSource(FakeSourceConfig(docs=[_spec("a", "/d/a.md")]))
    indexer = _indexer(state, source)
    with pytest.raises(LargeDeletionRefusedError, match="50"):
        await indexer.sync()
    report = await indexer.sync(allow_wipe=True)
    assert report.deleted == 3
    assert report.unchanged == 1


async def test_classification_mix_asserted_exactly(state) -> None:
    # The full mix: one of each classification, asserted exactly.
    _seed_manifest(
        state,
        ("u", "/d/u.md"),
        ("m-old", "/d/m.md"),
        ("dead", "/d/del.md"),
        ("moved", "/d/old.md"),
    )
    listed = [
        _spec("u", "/d/u.md"),  # unchanged (same bytes at same path)
        _spec("m-new", "/d/m.md"),  # modified (same path, new content)
        _spec("brand-new", "/d/added.md"),  # added (never seen)
        _spec("moved", "/d/new.md"),  # moved (same content, new path, old path gone)
    ]
    source = FakeSource(FakeSourceConfig(docs=listed))
    report = await _indexer(state, source).sync()
    assert report.added == 1
    assert report.modified == 1
    assert report.unchanged == 1
    assert report.moved == 1
    assert report.deleted == 1
    # Full sync processes the move: the manifest row now points at the new path (zero embeds).
    assert state.get(_uid("moved")).path == "/d/new.md"
