"""Task M10 (Task 7): ``sync()`` end-to-end with fakes (edges 7.1–7.6, 7.8).

The fake corpus: a parser that splits content on blank lines into paragraphs (one element each),
so ``FakeChunker`` yields one chunk per paragraph — multi-chunk docs with deterministic ids.

``doc_id`` is the content-addressed id, minted once per document and **kept stable** across
modifications (impl-plan §10.1 "stable doc_id") so the chunk-level diff can see removed/reordered
at zero embedding cost. Fresh content mints ``ids.doc_id_from_content``.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from open_rag.config.models import (
    FakeChunkerConfig,
    FakeEmbedderConfig,
    FakeMetadataConfig,
    FakeSourceConfig,
    FakeStoreConfig,
)
from open_rag.core import (
    DocumentRef,
    Element,
    ElementMetadata,
    ParsedDocument,
    Vector,
    content_hash,
    doc_id_from_content,
)
from open_rag.indexing._errors import CollectionLockedError
from open_rag.indexing.incremental import IncrementalIndexer, SyncReport
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.source import DocumentSource
from tests.contracts.fakes import (
    FakeChunker,
    FakeEmbedder,
    FakeMetadataExtractor,
    FakeSource,
    FakeVectorStore,
)


def _uid(content: str) -> str:
    """The content-addressed id the loader would mint for these bytes."""
    return doc_id_from_content(hashlib.sha256(content.encode("utf-8")).hexdigest())


def _spec(content: str, path: str) -> dict[str, object]:
    return {"doc_id": _uid(content), "path": path, "content": content}


class _ParaParser(Parser):
    """One element per blank-line-separated paragraph (deterministic multi-chunk docs)."""

    @property
    def parser_version(self) -> str:
        return "para:0.1"

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        text = raw.decode("utf-8", "replace")
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self.parser_version,
            content_hash=ref.content_hash,
            elements=[
                Element(
                    element_id=f"e{i}",
                    kind="text",
                    text=part,
                    metadata=ElementMetadata(source=ref.path),
                )
                for i, part in enumerate(text.split("\n\n"))
                if part
            ],
            is_complete=True,
        )


class _CountingEmbedder(FakeEmbedder):
    def __init__(self, cfg: FakeEmbedderConfig) -> None:
        super().__init__(cfg)
        self.wire: list[str] = []

    async def embed(self, texts: list[str]) -> list[Vector]:
        self.wire.extend(texts)
        return await super().embed(texts)


class _CachedEmbedder(FakeEmbedder):
    """Wire-level dedupe through the StateStore's ``EmbeddingCache`` (edge 5.8 semantics)."""

    def __init__(self, cfg: FakeEmbedderConfig, state: SQLiteStateStore) -> None:
        super().__init__(cfg)
        self._cache = state.embedding_cache()
        self.wire: list[str] = []

    async def embed(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for text in texts:
            key = (self.model_version, content_hash(text))
            values = await self._cache.get(*key)
            if values is None:
                self.wire.append(text)
                values = (await super().embed([text]))[0].values
                await self._cache.put(key[0], key[1], values)
            out.append(
                Vector(
                    chunk_id="", values=values, embed_dims=self.dim, embed_model=self.model_version
                )
            )
        return out


class _LaggySource(DocumentSource):
    """Wraps a source and yields to the loop exactly once before listing. The fake stages
    complete synchronously, so gathered ``sync()`` coroutines otherwise run strictly
    sequentially and never race for the collection lock."""

    __config_model__ = FakeSourceConfig

    def __init__(self, inner: FakeSource) -> None:
        self._inner = inner

    @property
    def connector_type(self) -> str:
        return "fake"

    async def list_documents(self):
        await asyncio.sleep(0)  # one suspension after this sync has taken its lock
        async for ref in self._inner.list_documents():
            yield ref

    def read(self, ref: DocumentRef) -> bytes:
        return self._inner.read(ref)


class _CountingStore(FakeVectorStore):
    def __init__(self, cfg: FakeStoreConfig) -> None:
        super().__init__(cfg)
        self.upsert_calls = 0
        self.delete_calls = 0
        self.set_payload_calls = 0

    async def upsert(self, vectors, payloads) -> None:
        self.upsert_calls += 1
        return await super().upsert(vectors, payloads)

    async def delete(self, ids) -> None:
        self.delete_calls += 1
        return await super().delete(ids)

    async def set_payload(self, ids, payload) -> None:
        self.set_payload_calls += 1
        return await super().set_payload(ids, payload)


def _indexer(
    state: SQLiteStateStore, source, *, embedder, store, collection: str = "test"
) -> IncrementalIndexer:
    return IncrementalIndexer(
        state,
        collection=collection,
        source=source,
        parser=_ParaParser(),
        chunker=FakeChunker(FakeChunkerConfig()),
        extractor=FakeMetadataExtractor(FakeMetadataConfig()),
        embedder=embedder,
        store=store,
    )


async def _run(
    state: SQLiteStateStore,
    docs: list[dict[str, object]],
    *,
    embedder=None,
    store=None,
    allow_wipe: bool = False,
):
    """One sync pass through fresh spies; returns ``(report, embedder, store)``."""
    embedder = embedder or _CountingEmbedder(FakeEmbedderConfig(dim=2))
    store = store or _CountingStore(FakeStoreConfig())
    report = await _indexer(
        state, FakeSource(FakeSourceConfig(docs=docs)), embedder=embedder, store=store
    ).sync(allow_wipe=allow_wipe)
    return report, embedder, store


def _point_ids(store: FakeVectorStore) -> list[str]:
    """Every point id in the fake store (dict keyed by payload's chunk_id)."""
    return list(store._points)


@pytest.fixture
def state(tmp_path: Path) -> SQLiteStateStore:
    store = SQLiteStateStore(tmp_path / "state.db")
    try:
        yield store
    finally:
        store.close()


async def test_incremental_unchanged_noop(state) -> None:
    # Edge 7.1 DEFINING — run 2 over identical files: zero embed calls, zero store writes.
    docs = [_spec("one\n\ntwo\n\nthree", "/d/a.md"), _spec("four", "/d/b.md")]
    s = _CountingStore(FakeStoreConfig())  # shared across runs — sync now self-heals a
    first, _e1, _s1 = await _run(state, docs, store=s)  # lost store, so "no-op" is only
    assert (first.added, first.embedded, first.upserted) == (2, 4, 4)  # provable against
    second, e2, s2 = await _run(state, docs, store=s)  # the SAME (intact) store instance
    before = (s.upsert_calls, s.set_payload_calls, s.delete_calls, len(e2.wire))  # snapshot
    assert second.unchanged == 2 and (second.embedded, second.upserted, second.removed_vectors) == (
        0,
        0,
        0,
    )
    assert e2.wire == []
    assert (s.upsert_calls, s.set_payload_calls, s.delete_calls) == before[:3]


async def test_modified_fewer_chunks(state) -> None:
    # Edge 7.2 — "a b c" -> "a c": b's chunk is removed (its vector deleted), a keeps its id,
    # c merely MOVES from position 2 to 1 -> reordered, zero embedding, one pos_key patch.
    # The fake store is in-memory, so one instance is shared across runs (counters snapshot).
    s = _CountingStore(FakeStoreConfig())
    await _run(state, [_spec("a\n\nb\n\nc", "/d/a.md")], store=s)
    before = (s.delete_calls, s.set_payload_calls)
    report, e2, _s = await _run(state, [_spec("a\n\nc", "/d/a.md")], store=s)
    assert (report.modified, report.embedded, report.upserted) == (1, 0, 0)
    assert e2.wire == []
    assert (s.delete_calls, s.set_payload_calls) == (before[0] + 1, before[1] + 1)
    assert report.removed_vectors == 1
    rec = state.get_by_path("/d/a.md")
    assert sorted(_point_ids(s)) == sorted(rec.chunk_ids)


async def test_modified_only_changed_text_reembeds(state) -> None:
    # Edge 7.2 truth — "a b c" -> "a B c": exactly one chunk re-embedded; "a"/"c" hit the
    # 5.8 cache and never reach the wire.
    await _run(state, [_spec("a\n\nb\n\nc", "/d/a.md")])
    cached = _CachedEmbedder(FakeEmbedderConfig(dim=2), state)
    report, _e, _s = await _run(state, [_spec("a\n\nB\n\nc", "/d/a.md")], embedder=cached)
    assert report.embedded == 1
    assert cached.wire == ["B"]


async def test_modified_more_chunks(state) -> None:
    # Edge 7.3 — "a" -> "a b c": two new chunks are added and embedded; the keeper stays.
    s = _CountingStore(FakeStoreConfig())
    await _run(state, [_spec("a", "/d/a.md")], store=s)
    report, _e2, _s = await _run(state, [_spec("a\n\nb\n\nc", "/d/a.md")], store=s)
    assert (report.modified, report.embedded, report.upserted) == (1, 2, 2)
    assert report.removed_vectors == 0
    rec = state.get_by_path("/d/a.md")
    assert sorted(_point_ids(s)) == sorted(rec.chunk_ids)


async def test_deleted_doc_removes_vectors_and_row(state) -> None:
    # Edge 7.4 — the file is gone from the source: its vectors AND its manifest row go.
    s = _CountingStore(FakeStoreConfig())
    await _run(state, [_spec("a", "/d/a.md"), _spec("b", "/d/b.md")], store=s)
    report, _e2, _s = await _run(state, [_spec("b", "/d/b.md")], store=s)
    assert report.deleted == 1 and report.removed_vectors == 1
    assert sorted(_point_ids(s)) == sorted(state.get_by_path("/d/b.md").chunk_ids)
    assert state.get(_uid("a")) is None
    assert state.chunk_index(_uid("a")) == {}


async def test_moved_doc_zero_embedding(state) -> None:
    # Edge 7.5 — rename only: same bytes at a new path -> path patch, zero embeds.
    s = _CountingStore(FakeStoreConfig())
    await _run(state, [_spec("same", "/d/old.md")], store=s)
    report, e2, _s = await _run(state, [_spec("same", "/d/new.md")], store=s)
    assert (report.moved, e2.wire) == (1, [])
    assert s.set_payload_calls == 1
    payloads = [payload for _, payload in s._points.values()]
    assert len(payloads) == 1 and all(p["path"] == "/d/new.md" for p in payloads)
    assert state.get_by_path("/d/new.md").path == "/d/new.md"
    assert state.get_by_path("/d/old.md") is None


async def test_refcount_two_paths_keeps_vectors(state) -> None:
    # Edge 7.6 — same content at two paths is ONE doc: second path costs nothing; dropping one
    # path keeps the vectors; dropping the last one removes them from the store.
    s = _CountingStore(FakeStoreConfig())
    await _run(
        state,
        [_spec("same", "/d/p1.md"), _spec("same", "/d/p2.md"), _spec("b", "/d/b.md")],
        store=s,
    )
    doc_id = _uid("same")
    # drop ONE of "same"'s paths: listing p2 + b — the doc's vectors stay live
    report2, _e2, _s = await _run(
        state, [_spec("same", "/d/p2.md"), _spec("b", "/d/b.md")], store=s
    )
    assert (report2.unchanged, report2.deleted) == (2, 0)
    assert len(_point_ids(s)) == 2  # both docs' vectors live, "same" NOT duplicated
    remapped = state.get(doc_id)
    assert remapped.path == "/d/p2.md"  # the stale primary path remaps to the listed one
    # drop the LAST "same" path: listing only "b" — 1/2 docs deleted, under the 7.13 share
    report3, _e3, _s = await _run(state, [_spec("b", "/d/b.md")], store=s)
    assert report3.deleted == 1
    assert state.get(doc_id) is None
    assert _point_ids(s) == [state.get_by_path("/d/b.md").chunk_ids[0]]


async def test_concurrent_same_doc_serialized(state) -> None:
    # Edge 7.8 / 7.14 — two gathered syncs over the same modified doc: the collection lock
    # admits exactly one; the final index is consistent with no duplicate chunks.
    s1 = _CountingStore(FakeStoreConfig())
    await _run(state, [_spec("a\n\nb", "/d/a.md")], store=s1)
    e1 = _CountingEmbedder(FakeEmbedderConfig(dim=2))
    e2, s2 = _CountingEmbedder(FakeEmbedderConfig(dim=2)), _CountingStore(FakeStoreConfig())
    fresh = _LaggySource(FakeSource(FakeSourceConfig(docs=[_spec("a\n\nz", "/d/a.md")])))
    results = await asyncio.gather(
        _indexer(state, fresh, embedder=e1, store=s1).sync(),
        _indexer(state, fresh, embedder=e2, store=s2).sync(),
        return_exceptions=True,
    )
    assert results[0] == SyncReport(modified=1, embedded=1, upserted=1, removed_vectors=1)
    assert isinstance(results[1], CollectionLockedError)  # the second writer is refused
    rec = state.get_by_path("/d/a.md")
    assert rec.doc_id == _uid("a\n\nb") and rec.status == "committed"  # stable doc_id
    ids = sorted(_point_ids(s1))
    assert ids == sorted(rec.chunk_ids) and len(ids) == 2  # no duplicate chunks


async def test_doc_lock_held_by_other_runner(state) -> None:
    # Edge 7.8 (state half) — someone else holds the doc's lease: this sync skips the doc with
    # a recorded error, writes nothing, and leaves the manifest untouched.
    await _run(state, [_spec("a\n\nb", "/d/a.md")])
    doc_id = _uid("a\n\nb")
    state.acquire_doc_lock(doc_id, "someone-else")
    report, e2, s2 = await _run(state, [_spec("a\n\nz", "/d/a.md")])
    assert not s2.upsert_calls and not e2.wire
    assert any("doc lock" in err for err in report.errors)
    assert state.get_by_path("/d/a.md").doc_id == doc_id  # old row untouched
    assert state.get_by_path("/d/a.md").content_hash == hashlib.sha256(b"a\n\nb").hexdigest()


async def test_reordered_chunks_metadata_only(state) -> None:
    # Same chunks, different positions (paragraphs swapped in the source): zero embed, the
    # pos_key payload patched, ids and vectors untouched.
    await _run(state, [_spec("a\n\nb", "/d/a.md")])
    before = state.chunk_index(_uid("a\n\nb"))
    report, e2, s2 = await _run(state, [_spec("b\n\na", "/d/a.md")])
    assert (report.modified, report.embedded, report.upserted) == (1, 0, 0)
    assert e2.wire == []
    assert s2.set_payload_calls == 2
    after = state.chunk_index(_uid("a\n\nb"))
    assert {r.chunk_id for r in before.values()} == {r.chunk_id for r in after.values()}
    # payloads' pos_key now matches the manifest's post-swap mapping
    mapping = {crr.chunk_id: pos for pos, crr in after.items()}
    for cid, (_, payload) in s2._points.items():
        assert payload["pos_key"] == mapping[cid]


class _BoomEmbedder(FakeEmbedder):
    """The embed call dies — simulating a crash after the in_progress row is written (7.12)."""

    async def embed(self, texts: list[str]) -> list[Vector]:
        raise RuntimeError("embed endpoint down")


class _SpyState:
    """SQLiteStateStore that counts collection-lock leases extended (the heartbeat)."""

    def __init__(self, inner: SQLiteStateStore) -> None:
        self._inner = inner
        self.extended = 0

    def extend_collection_lock(self, lock, ttl: float):
        self.extended += 1
        return self._inner.extend_collection_lock(lock, ttl)

    def __getattr__(self, name: str):  # everything else goes straight to the store
        return getattr(self._inner, name)


async def test_crash_keeps_previous_generation_vectors(state) -> None:
    # An aborted saga must not destroy the previous generation's vectors: a doc's removal
    # set only ever runs after that doc's saga commits (the §10.4 retry contract).
    s = _CountingStore(FakeStoreConfig())
    await _run(state, [_spec("a\n\nb\n\nc", "/d/a.md")], store=s)
    crash, _, _ = await _run(
        state,
        [_spec("a\n\nB\n\nc", "/d/a.md")],
        embedder=_BoomEmbedder(FakeEmbedderConfig(dim=2)),
        store=s,
    )
    assert crash.errors and state.get(_uid("a\n\nb\n\nc")).status == "in_progress"
    assert len(_point_ids(s)) == 3  # RED: the displaced 'b' vector is deleted today
    # the operator reverts the file; the next pass converges without any vector loss
    await _run(state, [_spec("a\n\nb\n\nc", "/d/a.md")], store=s)
    rec = state.get_by_path("/d/a.md")
    assert rec.status == "committed"
    assert sorted(_point_ids(s)) == sorted(rec.chunk_ids)


async def test_sync_repairs_missing_vectors_at_run_end(state) -> None:
    # sync ends with the janitor pass (§10 flow): vectors the store lost come back from
    # the manifest in the same pass that notices them.
    s = _CountingStore(FakeStoreConfig())
    docs = [_spec("one\n\ntwo", "/d/a.md"), _spec("b", "/d/b.md")]
    await _run(state, docs, store=s)
    s._points.clear()
    heal, _e, _s = await _run(state, docs, store=s)
    assert heal.unchanged == 2
    manifest_ids: set[str] = set()
    for doc_id in state.all_doc_ids():
        rec = state.get(doc_id)
        assert rec is not None
        manifest_ids.update(rec.chunk_ids)
    assert sorted(_point_ids(s)) == sorted(manifest_ids)


async def test_lease_extended_every_doc_boundary(state) -> None:
    # Edge 7.14 hardened — the single-writer lease is renewed as sync works (a long run
    # must never lose it and let a second runner in).
    spy = _SpyState(state)
    docs = [_spec("a\n\nb", "/d/a.md"), _spec("b", "/d/b.md")]
    await _run(spy, docs)
    assert spy.extended == 2  # one renewal per processed doc


async def test_crashed_doc_reingested_on_retry(state) -> None:
    # Edge 7.12 — the saga's restart-retry: a run that dies after in_progress leaves the row
    # pending; the next healthy sync retries it to completion instead of calling it unchanged.
    s = _CountingStore(FakeStoreConfig())
    report1, _, _s = await _run(
        state, [_spec("d", "/d/d.md")], embedder=_BoomEmbedder(FakeEmbedderConfig(dim=2)), store=s
    )
    assert report1.errors  # the crash surfaced, nothing committed
    assert state.get(_uid("d")).status == "in_progress"
    assert not _point_ids(s)  # no vectors from the crashed run
    report2, _e2, _s2 = await _run(state, [_spec("d", "/d/d.md")], store=s)
    assert report2.added == 1  # the retry completes the ingest
    rec = state.get(_uid("d"))
    assert rec.status == "committed"
    assert sorted(_point_ids(s)) == sorted(rec.chunk_ids)
