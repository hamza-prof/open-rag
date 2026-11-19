"""Live incremental indexing (M10, Task 9) — real Ollama embeddings + testcontainers Qdrant.

Replays the offline edges (7.1 no-op rerun, 7.4 delete, 7.12 crash saga, 7.13 refusal,
7.14 second runner) against real model weights, real network I/O, and a real vector store.
CI has no docker/Ollama — every test skips cleanly instead.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from open_rag.chunkers.recursive import RecursiveChunker
from open_rag.config.models import (
    DefaultMetadataConfig,
    LocalSourceConfig,
    MarkdownParserConfig,
    OllamaEmbedderConfig,
    RecursiveChunkerConfig,
)
from open_rag.embedders.ollama import OllamaEmbedder
from open_rag.indexing._errors import CollectionLockedError, LargeDeletionRefusedError
from open_rag.indexing.incremental import IncrementalIndexer, SyncReport
from open_rag.indexing.state import SQLiteStateStore
from open_rag.metadata.default import DefaultMetadataExtractor
from open_rag.parsers.markdown import MarkdownParser
from open_rag.sources.local import LocalFolderSource

pytestmark = [pytest.mark.integration, pytest.mark.ollama]

_MODEL = "nomic-embed-text"  # the project's primary local embedding model (768-dim)


async def _require_ollama() -> None:
    """One real probe: daemon up + model pulled — or a clean skip (CI norm)."""
    probe = OllamaEmbedder(OllamaEmbedderConfig(model=_MODEL))
    try:
        await probe.embed(["ping"])
    except Exception as exc:  # pragma: no cover — no daemon is the CI norm
        pytest.skip(f"Ollama unavailable: {exc}")


class _CountingOllama(OllamaEmbedder):
    """Real Ollama embedder that records the chunk texts that reach the wire."""

    def __init__(self, wire: list[str]) -> None:
        super().__init__(OllamaEmbedderConfig(model=_MODEL))
        self._wire = wire

    async def embed(self, texts: list[str]) -> list[Any]:
        self._wire.extend(texts)
        return await super().embed(texts)


class _BoomOllama(OllamaEmbedder):
    """Real-config embedder whose wire call dies — a crash after the saga row is written."""

    async def embed(self, texts: list[str]) -> list[Any]:
        raise RuntimeError("embed endpoint down")


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    """A small real markdown corpus: three files with multi-paragraph content."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "alpha.md").write_text("# Alpha\n\nFirst paragraph.\n\nSecond paragraph.\n")
    (docs / "beta.md").write_text("# Beta\n\nBeta content line.\n")
    (docs / "gamma.md").write_text("# Gamma\n\nGamma content line.\n")
    return docs


@pytest.fixture
def state(tmp_path: Path) -> SQLiteStateStore:
    store = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


async def _indexer(
    state: SQLiteStateStore, corpus: Path, embedder: OllamaEmbedder, store: Any, collection: Any
) -> IncrementalIndexer:
    # The gate must exist before the first upsert — Pipeline.run does this for pipeline
    # runs; the incremental tests ensure the collection themselves.
    await store.ensure_collection(embedder.dim, embedder.model_version)
    return IncrementalIndexer(
        state,
        collection=collection,
        source=LocalFolderSource(LocalSourceConfig(path=str(corpus), extensions=[".md"])),
        parser=MarkdownParser(MarkdownParserConfig()),
        chunker=RecursiveChunker(RecursiveChunkerConfig(chunk_size=64, overlap=0)),
        extractor=DefaultMetadataExtractor(DefaultMetadataConfig()),
        embedder=embedder,
        store=store,
    )


async def _count(client: Any, collection: str) -> int:
    return int((await client.count(collection, exact=True)).count)


async def test_rerun_unchanged_corpus_is_a_noop(state, qstore, corpus_dir) -> None:
    # Edge 7.1 DEFINING, live — a second pass over identical files: zero embed calls,
    # Qdrant count unchanged.
    await _require_ollama()
    store, client, collection = qstore
    wire: list[str] = []
    embedder = _CountingOllama(wire)
    first = await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    assert first.added == 3
    first_wire = len(wire)
    assert first_wire > 0  # the ingest really embedded
    before = await _count(client, collection)
    rerun = await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    assert (rerun.unchanged, rerun.embedded) == (3, 0)
    assert len(wire) == first_wire  # zero more embed calls
    assert await _count(client, collection) == before


async def test_deleted_file_removes_vectors(state, qstore, corpus_dir) -> None:
    # Edge 7.4 live — the file is gone from the corpus: its vectors AND its manifest row go.
    await _require_ollama()
    store, client, collection = qstore
    embedder = _CountingOllama([])
    await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    beta = state.get_by_path(str(corpus_dir / "beta.md"))
    assert beta is not None and len(beta.chunk_ids) > 0
    before = await _count(client, collection)
    (corpus_dir / "beta.md").unlink()
    report = await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    assert (report.deleted, report.removed_vectors) == (1, len(beta.chunk_ids))
    assert await _count(client, collection) == before - len(beta.chunk_ids)
    assert state.get_by_path(str(corpus_dir / "beta.md")) is None


async def test_crashed_saga_row_retried_on_rerun(state, qstore, corpus_dir) -> None:
    # Edge 7.12 live — run 1 dies at the embed call (all three docs stuck in_progress,
    # no vectors anywhere); run 2's healthy embedder retries them to completion.
    await _require_ollama()
    store, client, collection = qstore
    boom = _BoomOllama(OllamaEmbedderConfig(model=_MODEL))
    crashed = await (await _indexer(state, corpus_dir, boom, store, collection)).sync()
    assert len(crashed.errors) == 3  # one per doc, all three stuck mid-saga
    for name in ("alpha.md", "beta.md", "gamma.md"):
        rec = state.get_by_path(str(corpus_dir / name))
        assert rec is not None and rec.status == "in_progress"
    assert await _count(client, collection) == 0  # no vectors from the crashed run
    healthy = _CountingOllama([])
    report = await (await _indexer(state, corpus_dir, healthy, store, collection)).sync()
    assert report.added == 3  # the retry completes every crashed ingest
    assert report.errors == []
    manifest_ids: set[str] = set()
    for doc_id in state.all_doc_ids():
        rec = state.get(doc_id)
        assert rec is not None and rec.status == "committed"
        manifest_ids.update(rec.chunk_ids)
    assert await _count(client, collection) == len(manifest_ids)


async def test_large_deletion_refused_then_allowed(state, qstore, corpus_dir) -> None:
    # Edge 7.13 live — removing 2 of 3 files (67%) is refused; the index is untouched;
    # the explicit allow_wipe opt-in performs it.
    await _require_ollama()
    store, client, collection = qstore
    embedder = _CountingOllama([])
    await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    before = await _count(client, collection)
    (corpus_dir / "beta.md").unlink()
    (corpus_dir / "gamma.md").unlink()
    embedder._wire.clear()
    with pytest.raises(LargeDeletionRefusedError, match="50"):
        await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    assert await _count(client, collection) == before  # the refusal deleted nothing
    assert embedder._wire == []  # and embedded nothing
    report = await (await _indexer(state, corpus_dir, embedder, store, collection)).sync(
        allow_wipe=True
    )
    assert report.deleted == 2
    assert await _count(client, collection) < before


async def test_second_runner_refused_under_collection_lock(state, qstore, corpus_dir) -> None:
    # Edge 7.14 live — two concurrent syncs over one collection: exactly one runs, the
    # other gets the typed lock error (real network I/O suspends the first mid-cycle),
    # and the final index is consistent with the manifest.
    await _require_ollama()
    store, client, collection = qstore
    embedder = _CountingOllama([])
    await (await _indexer(state, corpus_dir, embedder, store, collection)).sync()
    (corpus_dir / "beta.md").write_text("# Beta\n\nFully rewritten content line.\n")
    results = await asyncio.gather(
        (await _indexer(state, corpus_dir, embedder, store, collection)).sync(),
        (await _indexer(state, corpus_dir, embedder, store, collection)).sync(),
        return_exceptions=True,
    )
    errors = [r for r in results if isinstance(r, CollectionLockedError)]
    reports = [r for r in results if isinstance(r, SyncReport)]
    assert len(errors) == 1 and len(reports) == 1
    assert reports[0].errors == []
    beta = state.get_by_path(str(corpus_dir / "beta.md"))
    assert beta is not None and beta.status == "committed"
    manifest_ids: set[str] = set()
    for doc_id in state.all_doc_ids():
        manifest_ids.update(state.get(doc_id).chunk_ids)
    assert await _count(client, collection) == len(manifest_ids)
