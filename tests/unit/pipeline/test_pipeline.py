"""Task M11 (Task 2): ``Pipeline`` + ``RunReport`` — edge cases 9.1–9.4 (design §5.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from open_rag.config.models import (
    FakeChunkerConfig,
    FakeEmbedderConfig,
    FakeMetadataConfig,
    FakeSourceConfig,
    FakeStoreConfig,
)
from open_rag.config.settings import load_settings
from open_rag.core import Vector
from open_rag.indexing._errors import CollectionLockedError, LargeDeletionRefusedError
from open_rag.indexing.events import Event, RunFinished, RunStarted
from open_rag.indexing.state import SQLiteStateStore
from open_rag.pipeline import Pipeline, RunReport
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeChunker, FakeMetadataExtractor, FakeSource, register_fakes
from tests.unit.indexing.test_incremental_sync import (
    _CountingEmbedder,
    _CountingStore,
    _ParaParser,
    _spec,
    _uid,
)


@pytest.fixture
def state(tmp_path: Path) -> SQLiteStateStore:
    store = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


def _pipeline(
    state: SQLiteStateStore,
    docs: list[dict[str, object]],
    *,
    store: Any = None,
    embedder: Any = None,
) -> Pipeline:
    return Pipeline(
        state=state,
        source=FakeSource(FakeSourceConfig(docs=docs)),
        parser=_ParaParser(),
        chunker=FakeChunker(FakeChunkerConfig()),
        extractor=FakeMetadataExtractor(FakeMetadataConfig()),
        embedder=embedder or _CountingEmbedder(FakeEmbedderConfig(dim=2)),
        store=store or _CountingStore(FakeStoreConfig()),
        collection="test",
    )


class _BoomEmbedder(_CountingEmbedder):
    async def embed(self, texts: list[str]) -> list[Vector]:
        if any("boom" in t for t in texts):
            raise RuntimeError("boom")
        return await super().embed(texts)


def _fake_registry() -> PluginRegistry:
    reg = PluginRegistry()
    for kind in ("source", "parser", "metadata", "chunker", "embedder", "store"):
        reg.load_plugins(kind)
    register_fakes(reg)
    return reg


async def test_pipeline_from_settings_builds_all_stages(tmp_path: Path, state) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
pipeline:
  source:
    type: fake
    docs:
      - {doc_id: doc-1, path: /d1.txt, content: "hello world"}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
""",
        encoding="utf-8",
    )
    p = Pipeline.from_settings(load_settings(cfg), _fake_registry(), state)
    assert p.collection == "default"  # cli._collection fallback
    report = await p.run()
    assert report.added == 1 and report.ok


async def test_pipeline_from_settings_auto_parser_filters_local_extensions(
    tmp_path: Path, state
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nalpha text\n", encoding="utf-8")
    (docs / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
pipeline:
  source:   {{type: local, path: "{docs}"}}
  parser:   {{type: auto}}
  metadata: {{type: fake}}
  chunker:  {{type: fake}}
  embedder: {{type: fake, dim: 4}}
  store:    {{type: fake}}
""",
        encoding="utf-8",
    )
    report = await Pipeline.from_settings(load_settings(cfg), _fake_registry(), state).run()
    assert report.added == 1 and report.errors == ()


async def test_run_report_counts(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    first = [
        _spec("a\n\nb", "/d/a.md"),
        _spec("move me", "/d/b.md"),
        _spec("gone", "/d/c.md"),
        _spec("same", "/d/d.md"),
    ]
    await _pipeline(state, first, store=store).run()
    second = [
        _spec("a\n\nz", "/d/a.md"),
        _spec("move me", "/d/moved.md"),
        _spec("same", "/d/d.md"),
        _spec("new one", "/d/e.md"),
    ]
    r = await _pipeline(state, second, store=store).run()
    assert (r.added, r.modified, r.moved, r.deleted, r.unchanged) == (1, 1, 1, 1, 1)
    assert r.embedded == 2  # 'z' + 'new one'
    assert r.ok


async def test_pipeline_per_doc_continue(state) -> None:
    r = await _pipeline(
        state,
        [_spec("boom here", "/d/bad.md"), _spec("fine", "/d/ok.md")],
        embedder=_BoomEmbedder(FakeEmbedderConfig(dim=2)),
    ).run()
    assert r.added == 1
    assert len(r.errors) == 1 and r.errors[0].startswith("/d/bad.md")
    assert not r.ok


async def test_pipeline_rerun_noop(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    docs = [_spec("a\n\nb", "/d/a.md"), _spec("c", "/d/c.md")]
    await _pipeline(state, docs, store=store).run()
    writes = (store.upsert_calls, store.delete_calls, store.set_payload_calls)
    emb = _CountingEmbedder(FakeEmbedderConfig(dim=2))
    r = await _pipeline(state, docs, store=store, embedder=emb).run()
    assert (r.embedded, r.upserted, r.removed_vectors) == (0, 0, 0)
    assert (store.upsert_calls, store.delete_calls, store.set_payload_calls) == writes
    assert not emb.wire and r.unchanged == 2


async def test_pipeline_search_returns_doc(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    emb = _CountingEmbedder(FakeEmbedderConfig(dim=8))
    docs = [_spec("the quick brown fox", "/d/fox.md"), _spec("lorem ipsum dolor", "/d/l.md")]
    await _pipeline(state, docs, store=store, embedder=emb).run()
    (q,) = await emb.embed(["the quick brown fox"])
    hits = await store.query(q.values, 3)
    assert hits and hits[0].payload["doc_id"] == _uid("the quick brown fox")


async def test_run_id_given_is_used_and_minted_is_unique(state) -> None:
    events: list[Event] = []
    p = _pipeline(state, [_spec("a", "/d/a.md")])
    r = await p.run(run_id="abc", on_event=events.append)
    assert r.run_id == "abc" and r.finished >= r.started
    assert events[0] == RunStarted("abc")
    assert isinstance(events[-1], RunFinished) and events[-1].run_id == "abc"
    assert events[-1].report is r
    r1, r2 = await p.run(), await p.run()
    assert r1.run_id != r2.run_id and len(r1.run_id) == 32


async def test_run_report_surfaces_janitor_counts(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    docs = [_spec("a", "/d/a.md")]
    await _pipeline(state, docs, store=store).run()
    store._points["orphan"] = ([0.0, 0.0], {"chunk_id": "orphan"})
    r = await _pipeline(state, docs, store=store).run()
    assert r.orphans_deleted == 1 and r.backfilled == 0 and r.stale_repaired == 0


async def test_run_empty_corpus_empty_manifest(state) -> None:
    r = await _pipeline(state, []).run()
    assert isinstance(r, RunReport) and r.ok
    assert (r.added, r.modified, r.unchanged, r.moved, r.deleted) == (0, 0, 0, 0, 0)


async def test_run_propagates_large_deletion(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    await _pipeline(state, [_spec("a", "/d/a.md")], store=store).run()
    with pytest.raises(LargeDeletionRefusedError):
        await _pipeline(state, [], store=store).run()


async def test_run_propagates_collection_locked(state) -> None:
    state.acquire_collection_lock("test", "another-runner")
    with pytest.raises(CollectionLockedError):
        await _pipeline(state, [_spec("a", "/d/a.md")]).run()


async def test_clean_returns_janitor_report(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    docs = [_spec("a", "/d/a.md")]
    await _pipeline(state, docs, store=store).run()
    store._points["orphan"] = ([0.0, 0.0], {"chunk_id": "orphan"})
    jr = await _pipeline(state, docs, store=store).clean()
    assert jr.orphans_deleted == 1 and "orphan" not in store._points


async def test_run_with_raising_subscriber_still_reports(state) -> None:
    def bad(_e: Event) -> None:
        raise RuntimeError("subscriber bug")

    r = await _pipeline(state, [_spec("a", "/d/a.md")]).run(on_event=bad)
    assert r.ok and r.added == 1


async def test_pipeline_from_settings_wires_embedding_cache_when_supported(
    tmp_path: Path, state
) -> None:
    from open_rag.embedders.base import EmbeddingCache

    captured: list[EmbeddingCache | None] = []

    class _CacheAwareEmbedder(_CountingEmbedder):
        __config_model__ = FakeEmbedderConfig

        def __init__(self, cfg: FakeEmbedderConfig, *, cache: EmbeddingCache | None = None) -> None:
            super().__init__(cfg)
            captured.append(cache)

    reg = _fake_registry()
    reg.register("embedder", "fake", _CacheAwareEmbedder, FakeEmbedderConfig)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
pipeline:
  source:   {type: fake, docs: []}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
""",
        encoding="utf-8",
    )
    Pipeline.from_settings(load_settings(cfg), reg, state)
    assert len(captured) == 1 and captured[0] is not None


async def test_pipeline_build_runs_off_event_loop_thread(state) -> None:
    import asyncio
    import threading
    import time

    from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument

    parse_threads: list[int] = []
    main_thread = threading.get_ident()

    class _SlowBlockingParser(_ParaParser):
        def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
            parse_threads.append(threading.get_ident())
            time.sleep(0.08)
            return ParsedDocument(
                doc_id=ref.doc_id,
                source=ref.path,
                parser_version="slow:0.1",
                content_hash=ref.content_hash,
                elements=[
                    Element(
                        element_id="e1",
                        kind="text",
                        text=raw.decode("utf-8"),
                        metadata=ElementMetadata(source=ref.path, section="Intro"),
                    )
                ],
                is_complete=True,
            )

    p = Pipeline(
        state=state,
        source=FakeSource(FakeSourceConfig(docs=[_spec("hello world", "/d/slow.md")])),
        parser=_SlowBlockingParser(),
        chunker=FakeChunker(FakeChunkerConfig()),
        extractor=FakeMetadataExtractor(FakeMetadataConfig()),
        embedder=_CountingEmbedder(FakeEmbedderConfig(dim=2)),
        store=_CountingStore(FakeStoreConfig()),
        collection="test",
    )

    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            await asyncio.sleep(0.01)

    async def run_job() -> RunReport:
        try:
            return await p.run()
        finally:
            done.set()

    _, report = await asyncio.gather(ticker(), run_job())
    assert report.added == 1 and report.ok
    assert parse_threads and parse_threads[0] != main_thread
    assert ticks >= 3
    rec = state.get_by_path("/d/slow.md")
    assert rec is not None
    chunks = state.chunk_index(rec.doc_id)
    assert len(chunks) == 1
    only = next(iter(chunks.values()))
    assert only.text == "hello world"
    assert only.section == "Intro"
