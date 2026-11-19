"""Task M11 (Task 1): the indexer's progress events (``on_event``) — design §5.1/§5.2.

Events are observation only: a sync with a subscriber must behave exactly like one without,
and a subscriber that raises must never fail a doc (spec anti-goal).
"""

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
from open_rag.core import Chunk, DocumentRef, ParsedDocument, Vector
from open_rag.indexing.events import (
    DocDeleted,
    DocFailed,
    DocFinished,
    DocStarted,
    Event,
    JanitorFinished,
    PlanReady,
    StageFinished,
)
from open_rag.indexing.incremental import IncrementalIndexer
from open_rag.indexing.state import SQLiteStateStore
from tests.contracts.fakes import FakeChunker, FakeMetadataExtractor, FakeSource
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


class _BoomParser(_ParaParser):
    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        if "boom" in ref.path:
            raise RuntimeError("boom")
        return super().parse(ref, raw)


class _BoomChunker(FakeChunker):
    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        if "boom" in parsed.source:
            raise RuntimeError("boom")
        return super().chunk(parsed)


class _BoomEmbedder(_CountingEmbedder):
    async def embed(self, texts: list[str]) -> list[Vector]:
        if any("boom" in t for t in texts):
            raise RuntimeError("boom")
        return await super().embed(texts)


class _BoomStore(_CountingStore):
    async def upsert(self, vectors, payloads) -> None:
        if any("boom" in p.get("path", "") for p in payloads):
            raise RuntimeError("boom")
        return await super().upsert(vectors, payloads)


def _indexer(
    state: SQLiteStateStore,
    docs: list[dict[str, object]],
    *,
    on_event: Any = None,
    parser: Any = None,
    chunker: Any = None,
    embedder: Any = None,
    store: Any = None,
) -> IncrementalIndexer:
    return IncrementalIndexer(
        state,
        collection="test",
        source=FakeSource(FakeSourceConfig(docs=docs)),
        parser=parser or _ParaParser(),
        chunker=chunker or FakeChunker(FakeChunkerConfig()),
        extractor=FakeMetadataExtractor(FakeMetadataConfig()),
        embedder=embedder or _CountingEmbedder(FakeEmbedderConfig(dim=2)),
        store=store or _CountingStore(FakeStoreConfig()),
        on_event=on_event,
    )


async def _events(state: SQLiteStateStore, docs: list[dict[str, object]], **kw: Any) -> list[Event]:
    events: list[Event] = []
    await _indexer(state, docs, on_event=events.append, **kw).sync()
    return events


def _stages(events: list[Event]) -> dict[str, StageFinished]:
    return {e.stage: e for e in events if isinstance(e, StageFinished)}


async def test_events_added_doc_sequence(state) -> None:
    events = await _events(state, [_spec("a\n\nb", "/d/a.md")])
    kinds = [type(e).__name__ for e in events]
    assert kinds == [
        "PlanReady",
        "DocStarted",
        "StageFinished",
        "StageFinished",
        "StageFinished",
        "StageFinished",
        "StageFinished",
        "DocFinished",
    ]
    plan, started, *stages, done = events
    assert plan == PlanReady(added=1, modified=0, moved=0, deleted=0, unchanged=0, retried=0)
    assert started == DocStarted(path="/d/a.md", index=1, total=1, kind="added")
    assert [s.stage for s in stages] == ["parse", "chunk", "metadata", "embed", "upsert"]
    by = _stages(events)
    assert by["chunk"].count == 2 and by["embed"].count == 2 and by["upsert"].count == 2
    assert all(s.seconds >= 0 and s.path == "/d/a.md" for s in stages)
    assert isinstance(done, DocFinished) and done.outcome == "added" and done.seconds >= 0


async def test_events_rerun_unchanged_emits_no_doc_events(state) -> None:
    docs = [_spec("a\n\nb", "/d/a.md"), _spec("c", "/d/c.md")]
    store = _CountingStore(FakeStoreConfig())
    await _events(state, docs, store=store)
    writes = (store.upsert_calls, store.delete_calls, store.set_payload_calls)
    emb = _CountingEmbedder(FakeEmbedderConfig(dim=2))
    events = await _events(state, docs, embedder=emb, store=store)
    assert (store.upsert_calls, store.delete_calls, store.set_payload_calls) == writes
    assert events == [PlanReady(added=0, modified=0, moved=0, deleted=0, unchanged=2, retried=0)]
    assert not emb.wire


async def test_events_modified_doc(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    await _events(state, [_spec("a\n\nb", "/d/a.md")], store=store)
    events = await _events(state, [_spec("a\n\nz", "/d/a.md")], store=store)
    started = next(e for e in events if isinstance(e, DocStarted))
    assert started.kind == "modified"
    assert _stages(events)["embed"].count == 1
    assert next(e for e in events if isinstance(e, DocFinished)).outcome == "modified"


async def test_events_moved_doc(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    await _events(state, [_spec("a\n\nb", "/d/a.md")], store=store)
    events = await _events(state, [_spec("a\n\nb", "/d/new.md")], store=store)
    assert events[0] == PlanReady(added=0, modified=0, moved=1, deleted=0, unchanged=0, retried=0)
    assert events[1] == DocStarted(path="/d/new.md", index=1, total=1, kind="moved")
    stages = [e for e in events if isinstance(e, StageFinished)]
    assert [s.stage for s in stages] == ["patch"] and stages[0].count == 2
    assert isinstance(events[-1], DocFinished) and events[-1].outcome == "moved"


async def test_events_deleted_doc(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    first = [_spec("a\n\nb", "/d/a.md"), _spec("c", "/d/c.md"), _spec("e", "/d/e.md")]
    await _events(state, first, store=store)
    events = await _events(state, [_spec("c", "/d/c.md"), _spec("e", "/d/e.md")], store=store)
    assert events == [
        PlanReady(added=0, modified=0, moved=0, deleted=1, unchanged=2, retried=0),
        DocDeleted(path="/d/a.md", vectors=2),
    ]


@pytest.mark.parametrize("stage", ["parse", "chunk", "embed", "upsert"])
async def test_events_failure_names_stage(state, stage: str) -> None:
    kw: dict[str, Any] = {
        "parse": {"parser": _BoomParser()},
        "chunk": {"chunker": _BoomChunker(FakeChunkerConfig())},
        "embed": {"embedder": _BoomEmbedder(FakeEmbedderConfig(dim=2))},
        "upsert": {"store": _BoomStore(FakeStoreConfig())},
    }[stage]
    events: list[Event] = []
    ix = _indexer(
        state,
        [_spec("boom text", "/d/boom.md"), _spec("fine", "/d/ok.md")],
        on_event=events.append,
        **kw,
    )
    report = await ix.sync()
    failed = [e for e in events if isinstance(e, DocFailed)]
    assert len(failed) == 1
    assert failed[0].path == "/d/boom.md" and failed[0].stage == stage
    assert "boom" in failed[0].error
    done = [e for e in events if isinstance(e, DocFinished)]
    assert [d.path for d in done] == ["/d/ok.md"]
    assert len(report.errors) == 1


async def test_events_lock_held(state) -> None:
    await _events(state, [_spec("a\n\nb", "/d/a.md")])
    state.acquire_doc_lock(_uid("a\n\nb"), "someone-else")
    events = await _events(state, [_spec("a\n\nz", "/d/a.md")])
    failed = [e for e in events if isinstance(e, DocFailed)]
    assert len(failed) == 1 and failed[0].stage == "lock" and failed[0].path == "/d/a.md"


async def test_events_retry_kind_after_crash(state) -> None:
    class _Down(_CountingEmbedder):
        async def embed(self, texts: list[str]) -> list[Vector]:
            raise RuntimeError("down")

    await _events(state, [_spec("d", "/d/d.md")], embedder=_Down(FakeEmbedderConfig(dim=2)))
    assert state.get(_uid("d")).status == "in_progress"
    events = await _events(state, [_spec("d", "/d/d.md")])
    assert events[0] == PlanReady(added=0, modified=0, moved=0, deleted=0, unchanged=0, retried=1)
    assert events[1] == DocStarted(path="/d/d.md", index=1, total=1, kind="retry")
    assert isinstance(events[-1], DocFinished) and events[-1].outcome == "added"


async def test_events_post_lock_recheck_unchanged(state) -> None:
    # The same content listed twice under one path: the second action's post-lock re-check
    # finds it already committed by the first (§10.6) → reported as unchanged, not re-indexed.
    spec = _spec("a", "/d/a.md")
    events = await _events(state, [spec, spec])
    done = [e for e in events if isinstance(e, DocFinished)]
    assert [d.outcome for d in done] == ["added", "unchanged"]


async def test_events_zero_chunk_doc(state) -> None:
    events = await _events(state, [_spec("", "/d/empty.md")])
    stages = {e.stage for e in events if isinstance(e, StageFinished)}
    assert "embed" not in stages and "upsert" not in stages
    assert isinstance(events[-1], DocFinished) and events[-1].path == "/d/empty.md"


async def test_events_raising_subscriber_does_not_change_result(tmp_path: Path) -> None:
    docs = [_spec("a\n\nb", "/d/a.md"), _spec("c", "/d/c.md")]

    def bad(_e: Event) -> None:
        raise RuntimeError("subscriber bug")

    results = []
    for name, cb in (("plain", None), ("bad", bad)):
        st = SQLiteStateStore(tmp_path / f"{name}.db")
        store = _CountingStore(FakeStoreConfig())
        try:
            report = await _indexer(st, docs, on_event=cb, store=store).sync()
        finally:
            st.close()
        results.append((report, sorted(store._points)))
    assert results[0] == results[1]


async def test_events_janitor_finished_only_when_nonzero(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    docs = [_spec("a", "/d/a.md")]
    clean = await _events(state, docs, store=store)
    assert not any(isinstance(e, JanitorFinished) for e in clean)
    store._points["orphan"] = ([0.0, 0.0], {"chunk_id": "orphan"})
    events = await _events(state, docs, store=store)
    assert events[-1] == JanitorFinished(orphans_deleted=1, backfilled=0, stale_repaired=0)


async def test_sync_report_carries_janitor(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    docs = [_spec("a", "/d/a.md")]
    await _indexer(state, docs, store=store).sync()
    store._points["orphan"] = ([0.0, 0.0], {"chunk_id": "orphan"})
    report = await _indexer(state, docs, store=store).sync()
    assert report.janitor.orphans_deleted == 1


async def test_events_moved_doc_lock_held(state) -> None:
    store = _CountingStore(FakeStoreConfig())
    await _events(state, [_spec("a\n\nb", "/d/a.md")], store=store)
    state.acquire_doc_lock(_uid("a\n\nb"), "someone-else")
    events = await _events(state, [_spec("a\n\nb", "/d/new.md")], store=store)
    failed = [e for e in events if isinstance(e, DocFailed)]
    assert len(failed) == 1 and failed[0].stage == "lock" and failed[0].path == "/d/new.md"


async def test_events_moved_doc_patch_failure(state) -> None:
    class _NoPatch(_CountingStore):
        async def set_payload(self, ids, payload) -> None:
            raise RuntimeError("patch refused")

    store = _NoPatch(FakeStoreConfig())
    await _events(state, [_spec("a\n\nb", "/d/a.md")], store=store)
    events = await _events(state, [_spec("a\n\nb", "/d/new.md")], store=store)
    failed = [e for e in events if isinstance(e, DocFailed)]
    assert len(failed) == 1 and failed[0].stage == "patch" and "patch refused" in failed[0].error


class _CommitFailState:
    """The saga's commit write fails (a SQLite error after every stage succeeded)."""

    def __init__(self, inner: SQLiteStateStore) -> None:
        self._inner = inner

    def replace_chunks(self, doc_id, chunks):  # noqa: ANN001, ANN201
        raise RuntimeError("database is locked")

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._inner, name)


async def test_events_commit_failure_names_commit_not_last_stage(state) -> None:
    events: list[Event] = []
    await _indexer(
        _CommitFailState(state), [_spec("a\n\nb", "/d/a.md")], on_event=events.append
    ).sync()
    failed = [e for e in events if isinstance(e, DocFailed)]
    assert len(failed) == 1 and failed[0].stage == "commit"
    assert "database is locked" in failed[0].error
