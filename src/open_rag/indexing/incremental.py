"""``IncrementalIndexer`` — the manifest-first sync loop (impl-plan §10, M10).

Pipeline flow per sync: **enumerate** the source (failure aborts the pass before anything is
deleted, edge 7.9) → **classify** each document against the manifest (the raw-bytes content hash
is the authority; mtime is only a loader fast-path hint, edge 7.7) → **guards** refuse an empty
listing or a large deletion share (edge 7.13, ``allow_wipe`` is the single opt-in) →
**process** each change class → **janitor** reconcile. Deletions run **last** (§10.4) so a
search never sees a gap mid-run.

Identity (§10.1): ``doc_id`` is content-addressed (``ids.doc_id_from_content``) — decoupled from
path. Classification keys on path, then content hash:

- path in manifest + same hash -> ``unchanged`` (no-op: zero embeds, zero writes);
- path in manifest + different hash -> ``modified`` (chunk diff re-embeds only changes);
- path not in manifest, doc_id known elsewhere, old path gone -> ``moved`` (path remap + payload
  only, zero embedding);
- path not in manifest, doc_id unknown (or old path still listed = same content twice) ->
  ``added`` (7.6 refcounting);
- manifest doc whose path is gone and whose doc_id is not listed anywhere -> ``deleted``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

import logfire

from open_rag.core import Chunk, DocumentRecord, DocumentRef, Vector
from open_rag.core.types import RecordStatus
from open_rag.indexing._errors import LargeDeletionRefusedError, StateLockHeldError
from open_rag.indexing.diff import ChunkRef, diff_chunk_sets
from open_rag.indexing.events import (
    DocDeleted,
    DocFailed,
    DocFinished,
    DocKind,
    DocStarted,
    Event,
    EventSink,
    JanitorFinished,
    PlanReady,
    Stage,
    StageFinished,
)
from open_rag.interfaces.chunker import BaseChunker
from open_rag.interfaces.embedder import Embedder
from open_rag.interfaces.metadata import MetadataExtractor
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.source import DocumentSource
from open_rag.interfaces.state import DEFAULT_LOCK_TTL_S, CollectionLock, StateStore
from open_rag.interfaces.store import VectorStore

__all__ = [
    "ClassifyResult",
    "DocAction",
    "IncrementalIndexer",
    "JanitorReport",
    "SyncReport",
    "classify_docs",
]

Classification = str  # one of "added" | "modified" | "unchanged" | "moved" | "deleted"

# Edge 7.13 — a deletion wiping more than this share of the manifest is refused unless the
# caller passes ``allow_wipe=True`` (broken source / mistaken path, not a normal backup).
_MAX_DELETION_SHARE = 0.5

# Janitor (§10.4): an in_progress row older than this is a crashed run — rollback territory.
_STALE_TIMEOUT_S = 3600.0

_PAGE_SIZE = 1000


@dataclass(frozen=True, slots=True)
class DocAction:
    """One classified document: the ``ref`` (added/modified/unchanged/moved) or the stale
    ``record`` (deleted). Exactly one side is set per classification."""

    classification: Classification
    ref: DocumentRef | None = None
    record: DocumentRecord | None = None


@dataclass(frozen=True, slots=True)
class ClassifyResult:
    """The classified actions, grouped per class, in enumeration / manifest order."""

    added: list[DocAction]
    modified: list[DocAction]
    unchanged: list[DocAction]
    moved: list[DocAction]
    deleted: list[DocAction]


@dataclass
class JanitorReport:
    """What one janitor pass did (§10.5): store-vs-manifest reconcile totals."""

    orphans_deleted: int = 0
    backfilled_docs: int = 0
    backfilled_vectors: int = 0
    stale_repaired: int = 0
    stale_vectors_removed: int = 0
    version_fallbacks: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class SyncReport:
    """What one sync pass did (counts + the reconciliation totals, §10)."""

    added: int = 0
    modified: int = 0
    unchanged: int = 0
    moved: int = 0
    deleted: int = 0
    embedded: int = 0
    upserted: int = 0
    removed_vectors: int = 0
    errors: list[str] = field(default_factory=list)
    janitor: JanitorReport = field(default_factory=JanitorReport)  # the run-end janitor pass


def classify_docs(listed: Sequence[DocumentRef], state: StateStore) -> ClassifyResult:
    """Classify the enumerated refs against the manifest (impl-plan §10.1)."""
    paths = {ref.path for ref in listed}
    listed_ids = {ref.doc_id for ref in listed}
    added: list[DocAction] = []
    modified: list[DocAction] = []
    unchanged: list[DocAction] = []
    moved: list[DocAction] = []
    for ref in listed:
        record = state.get_by_path(ref.path)
        if record is None:
            old = state.get(ref.doc_id)
            if old is not None and old.path not in paths:
                moved.append(DocAction("moved", ref=ref, record=old))
            else:
                # Fresh content, or the same content at a second path (7.6 refcounting).
                added.append(DocAction("added", ref=ref))
        elif record.content_hash == ref.content_hash:
            unchanged.append(DocAction("unchanged", ref=ref, record=record))
        else:
            modified.append(DocAction("modified", ref=ref, record=record))
    deleted: list[DocAction] = []
    for doc_id in state.all_doc_ids():
        record = state.get(doc_id)
        if record is not None and record.path not in paths and record.doc_id not in listed_ids:
            deleted.append(DocAction("deleted", record=record))
    return ClassifyResult(
        added=added, modified=modified, unchanged=unchanged, moved=moved, deleted=deleted
    )


def _meta_hash(meta: dict[str, Any]) -> str:
    """Stable hash over extracted metadata (same rule on both writes and builds)."""
    return hashlib.sha256(json.dumps(meta, sort_keys=True, default=str).encode("utf-8")).hexdigest()


class IncrementalIndexer:
    """The manifest-first incremental pipeline (impl-plan §10).

    Keyword-only stage dependencies — assembled from config by the registry, never imported.
    ``collection`` enables the 7.14 single-writer lease around each sync (empty = unlocked runs,
    e.g. ad-doc scripts); when set, a second concurrent sync on the same collection is refused.

    Ruling (Task 7): a modified document keeps its stable ``doc_id`` — the manifest row's
    ``content_hash`` is updated in place and chunk ids stay doc-namespaced under it, so the
    chunk-level diff can find removed/changed/reordered at zero embed cost. Fresh content is
    minted with ``ids.doc_id_from_content``.
    """

    def __init__(
        self,
        state: StateStore,
        *,
        source: DocumentSource,
        parser: Parser,
        chunker: BaseChunker,
        extractor: MetadataExtractor,
        embedder: Embedder,
        store: VectorStore,
        collection: str = "",
        on_event: EventSink | None = None,
    ) -> None:
        self._state = state
        self._source = source
        self._parser = parser
        self._chunker = chunker
        self._extractor = extractor
        self._embedder = embedder
        self._store = store
        self._collection = collection
        self._on_event = on_event
        self._warned = False
        # The step the current doc is in, for DocFailed.stage: a Stage, or "commit" for the
        # saga's own state writes (in_progress row, chunk index + committed row).
        self._stage: str = "parse"

    def _emit(self, event: Event) -> None:
        """Hand ``event`` to the subscriber. Observation only: a subscriber that raises is
        logged once and ignored — it can never fail a doc (M11 design anti-goal)."""
        if self._on_event is None:
            return
        try:
            self._on_event(event)
        except Exception as exc:
            if not self._warned:
                self._warned = True
                logfire.warn("progress subscriber failed: {error}", error=repr(exc))

    def _stage_done(self, path: str, stage: Stage, t0: float, count: int) -> None:
        self._emit(StageFinished(path, stage, time.perf_counter() - t0, count))

    def _heartbeat(self, col_lock: CollectionLock | None) -> CollectionLock | None:
        """Renew the collection lease (a long sync/backfill must never lose it — 7.14)."""
        if col_lock is None:
            return None
        return self._state.extend_collection_lock(col_lock, DEFAULT_LOCK_TTL_S)

    async def sync(self, allow_wipe: bool = False) -> SyncReport:
        """One incremental pass. See module docstring for the flow and guard semantics."""
        holder = uuid.uuid4().hex
        col_lock = (
            self._state.acquire_collection_lock(self._collection, holder)
            if self._collection
            else None
        )
        try:
            # Edge 7.9 — enumeration failure aborts the whole pass before a single delete runs.
            listed = [ref async for ref in self._source.list_documents()]
            result = classify_docs(listed, self._state)
            # Edge 7.13 — refuse to wipe: empty listing, or a deletion over half the manifest.
            # A listing over an EMPTY manifest is a clean zero-count pass (nothing to wipe).
            total = len(self._state.all_doc_ids())
            if not listed and not allow_wipe and total:
                raise LargeDeletionRefusedError(
                    "incoming listing is empty — refusing to wipe the index;"
                    " pass allow_wipe=True to force it"
                )
            if result.deleted and not allow_wipe and len(result.deleted) * 2 > total:
                raise LargeDeletionRefusedError(
                    f"{len(result.deleted)}/{total} manifest docs would be deleted (over 50%)"
                    " — pass allow_wipe=True to force it"
                )
            report = SyncReport()
            pending_removals: list[str] = []  # chunk ids whose vectors go, deletions-phase last
            # §10.4 restart-retry: an unchanged-by-hash doc whose saga row is still
            # in_progress is a crashed run — retry it to completion instead of skipping it.
            retriable = [
                a
                for a in result.unchanged
                if a.record is not None and a.record.status == "in_progress"
            ]
            self._emit(
                PlanReady(
                    added=len(result.added),
                    modified=len(result.modified),
                    moved=len(result.moved),
                    deleted=len(result.deleted),
                    unchanged=len(result.unchanged) - len(retriable),
                    retried=len(retriable),
                )
            )
            work = [*result.added, *result.modified, *retriable]
            total_work = len(work) + len(result.moved)
            for i, action in enumerate(work, start=1):
                await self._sync_document(action, report, pending_removals, i, total_work)
                col_lock = self._heartbeat(col_lock)
            for i, action in enumerate(result.moved, start=len(work) + 1):
                await self._move_document(action, report, i, total_work)
                col_lock = self._heartbeat(col_lock)
            self._reconcile_unchanged([a for a in result.unchanged if a not in retriable], report)
            # Deletion phase runs LAST (§10.4) — searches never see a gap mid-run.
            for action in result.deleted:
                assert action.record is not None  # deleted actions always carry the stale row
                current = self._state.get(action.record.doc_id)
                if current is None:  # already gone while we waited
                    continue
                if current.chunk_ids:
                    await self._store.delete(current.chunk_ids)
                    report.removed_vectors += len(current.chunk_ids)
                self._state.delete_doc(current.doc_id)
                report.deleted += 1
                self._emit(DocDeleted(current.path, len(current.chunk_ids)))
                col_lock = self._heartbeat(col_lock)
            if pending_removals:
                await self._store.delete(pending_removals)
                report.removed_vectors += len(pending_removals)
            # §10 flow — every sync ends with the janitor pass: orphans deleted, missing
            # vectors backfilled from the manifest, stale sagas rolled back (self-healing;
            # backfills are not counted in this SyncReport — M11's report wiring surfaces them).
            janitor = await self._janitor_pass(col_lock=col_lock)
            report.janitor = janitor
            report.errors.extend(janitor.errors)
            if janitor.orphans_deleted or janitor.backfilled_docs or janitor.stale_repaired:
                self._emit(
                    JanitorFinished(
                        janitor.orphans_deleted, janitor.backfilled_docs, janitor.stale_repaired
                    )
                )
            return report
        finally:
            if col_lock is not None:
                self._state.release_collection_lock(col_lock)

    # -- janitor (§10.5, edges 7.10/7.11) --------------------------------------

    async def reconcile(self, *, stale_timeout_s: float = _STALE_TIMEOUT_S) -> JanitorReport:
        """The janitor pass: store ids vs manifest chunk ids → delete orphans, backfill
        missing vectors by rebuilding the document from its manifest row (re-read via the
        source; recorded parser/chunker versions are advisory — the CONFIGURED stages do the
        rebuild, counted as ``version_fallbacks``), and roll back stale ``in_progress`` saga
        rows. Fresh in-flight rows are left alone (§10.4). The manifest row is replaced with
        what the rebuild actually produced, so the manifest stays the source of truth. Also runs
        lockless at the end of every ``sync`` (via ``_janitor_pass``)."""
        holder = uuid.uuid4().hex
        col_lock = (
            self._state.acquire_collection_lock(self._collection, holder)
            if self._collection
            else None
        )
        try:
            return await self._janitor_pass(col_lock=col_lock, stale_timeout_s=stale_timeout_s)
        finally:
            if col_lock is not None:
                self._state.release_collection_lock(col_lock)

    async def _janitor_pass(
        self, *, col_lock: CollectionLock | None, stale_timeout_s: float = _STALE_TIMEOUT_S
    ) -> JanitorReport:
        """The janitor's work WITHOUT the collection lock (the caller holds it — its own
        :meth:`reconcile`, or a ``sync`` that is already the single writer)."""
        report = JanitorReport()
        store_ids = await self._all_store_ids()
        manifest_ids: set[str] = set()
        for doc_id in self._state.all_doc_ids():
            manifest_ids.update(ref.chunk_id for ref in self._state.chunk_index(doc_id).values())
        orphans = [cid for cid in store_ids if cid not in manifest_ids]
        if orphans:
            await self._store.delete(orphans)
            report.orphans_deleted = len(orphans)
        store_id_set = set(store_ids)
        for doc_id in self._state.all_doc_ids():
            record = self._state.get(doc_id)
            if record is None or record.status == "in_progress":
                continue  # a live saga run owns it — never race it (§10.4)
            missing = [cid for cid in record.chunk_ids if cid not in store_id_set]
            if missing:
                await self._backfill_doc(record, report)
                col_lock = self._heartbeat(col_lock)
        # Stale saga rows: roll them back (vectors + chunk rows + manifest row) — the next
        # sync re-ingests the content cleanly; a partial crash row cannot be trusted.
        for row in self._state.find_stale_in_progress(stale_timeout_s):
            if row.chunk_ids:
                await self._store.delete(row.chunk_ids)
                report.stale_vectors_removed += len(row.chunk_ids)
            self._state.delete_doc(row.doc_id)
            report.stale_repaired += 1
        return report

    async def _all_store_ids(self) -> list[str]:
        ids: list[str] = []
        offset: str | None = None
        while True:
            page, nxt = await self._store.list_ids(_PAGE_SIZE, offset)
            ids.extend(page)
            if nxt is None:
                return ids
            offset = nxt

    async def _backfill_doc(self, record: DocumentRecord, report: JanitorReport) -> None:
        """Rebuild one manifest doc's vectors with the configured stages (§10.6 backfill)."""
        if (
            record.parser_version != self._parser.parser_version
            or record.chunker_version != self._chunker.strategy_version
        ):
            report.version_fallbacks += 1
        ref = DocumentRef(
            doc_id=record.doc_id,
            path=record.path,
            size=record.size,
            mtime=record.mtime,
            ctime=0.0,
            content_hash=record.content_hash,
        )
        try:
            chunks, meta = await self._build_async(ref, record.doc_id)
            if not chunks:
                report.errors.append(f"{ref.path}: backfill produced no chunks")
                return
            vectors = await self._embedder.embed([c.text for c in chunks])
            ready = [
                Vector(
                    chunk_id=c.chunk_id,
                    values=v.values,
                    embed_dims=v.embed_dims,
                    embed_model=v.embed_model,
                )
                for c, v in zip(chunks, vectors, strict=True)
            ]
            await self._store.upsert(ready, [self._payload(c, ref) for c in chunks])
            # Manifest becomes what the rebuild actually produced (versions included).
            with self._state.transaction():
                self._state.replace_chunks(
                    record.doc_id,
                    [
                        ChunkRef(
                            c.pos_key,
                            c.chunk_id,
                            c.content_hash,
                            text=c.text,
                            section=c.section or "",
                        )
                        for c in chunks
                    ],
                )
                self._state.upsert_doc(
                    replace(
                        record,
                        metadata_hash=_meta_hash(meta),
                        updated_at=datetime.now(UTC).isoformat(),
                        chunk_ids=[c.chunk_id for c in chunks],
                        parser_version=self._parser.parser_version,
                        chunker_version=self._chunker.strategy_version,
                        embed_model=self._embedder.model_version,
                        embed_dims=self._embedder.dim,
                    )
                )
            report.backfilled_docs += 1
            report.backfilled_vectors += len(ready)
        except Exception as exc:
            report.errors.append(f"{ref.path}: backfill failed: {exc}")

    # -- per-document processing ----------------------------------------------

    async def _sync_document(
        self,
        action: DocAction,
        report: SyncReport,
        pending_removals: list[str],
        index: int = 1,
        total: int = 1,
    ) -> None:
        assert action.ref is not None  # added/modified actions always carry the listed ref
        path = action.ref.path
        kind: DocKind = "retry" if action.classification == "unchanged" else action.classification  # type: ignore[assignment]
        self._emit(DocStarted(path, index, total, kind))
        t_doc = time.perf_counter()
        # A modified doc keeps its minted doc_id (§10.1 stable identity) even though the
        # loader's ref.doc_id now maps to the new bytes.
        doc_id = (
            action.record.doc_id
            if action.classification == "modified" and action.record is not None
            else action.ref.doc_id
        )
        owner = uuid.uuid4().hex
        try:
            lock = self._state.acquire_doc_lock(doc_id, owner)
        except StateLockHeldError:
            report.errors.append(f"{action.ref.path}: doc lock held — skipped (another runner)")
            self._emit(DocFailed(path, "lock", "doc lock held — skipped (another runner)"))
            return
        try:
            # Re-check after the lock (§10.6): the ref-holder may have committed this content.
            current = self._state.get_by_path(action.ref.path)
            if (
                current is not None
                and current.content_hash == action.ref.content_hash
                and current.status == "committed"
            ):
                # §10.4 restart-retry: hash matches but the row is still in_progress =
                # a crashed run; fall through and let _index_document retry it.
                self._reconcile_paths(current, action.ref)
                report.unchanged += 1
                self._emit(DocFinished(path, "unchanged", time.perf_counter() - t_doc))
                return
            prev = self._state.get(doc_id)
            try:
                await self._index_document(action, doc_id, prev, report, pending_removals)
                if action.classification in ("added", "unchanged"):
                    # "unchanged" reaching here is the §10.4 crash-retry — it completes an
                    # ingest that never committed, so the user-visible count is added.
                    report.added += 1
                    self._emit(DocFinished(path, "added", time.perf_counter() - t_doc))
                else:
                    report.modified += 1
                    self._emit(DocFinished(path, "modified", time.perf_counter() - t_doc))
            except Exception as exc:  # the in_progress row stays — janitor (§10.4)
                report.errors.append(f"{action.ref.path}: {exc}")
                self._emit(DocFailed(path, self._stage, str(exc)))
        finally:
            self._state.release_doc_lock(lock)

    async def _index_document(
        self,
        action: DocAction,
        doc_id: str,
        prev: DocumentRecord | None,
        report: SyncReport,
        pending_removals: list[str],
    ) -> None:
        ref = action.ref
        assert ref is not None
        chunks, meta = await self._build_async(ref, doc_id, emit=True)
        self._stage = "commit"
        # Manifest-first saga (§10.4): in_progress before a single vector is touched.
        self._state.upsert_doc(
            self._record_for(
                ref,
                doc_id,
                chunks,
                meta,
                status="in_progress",
                prev=prev,
                chunk_ids=prev.chunk_ids if prev else [],
            )
        )
        old_index = self._state.chunk_index(doc_id)
        new_index = {
            c.pos_key: ChunkRef(
                c.pos_key,
                c.chunk_id,
                c.content_hash,
                text=c.text,
                section=c.section or "",
            )
            for c in chunks
        }
        d = diff_chunk_sets(old_index, new_index)
        # What must be deleted: every OLD chunk whose identity survives nowhere in the new set.
        # (``diff.removed``/``diff.changed`` alone miss a chunk displaced by a mover — a moved
        # chunk that lands in a removed chunk's former position — so the deletion set is
        # derived from the identity sets directly, deduped + sorted for determinism.)
        old_ids = {ref.chunk_id for ref in old_index.values()}
        new_ids = {ref.chunk_id for ref in new_index.values()}
        removals = sorted(old_ids - new_ids)
        # Re-embed ONLY added + changed chunks; removed vectors delete at the end (§10.4).
        to_embed = [*d.added.values(), *[pair.new for pair in d.changed.values()]]
        chunk_by_pos = {c.pos_key: c for c in chunks}
        if to_embed:
            self._stage, t0 = "embed", time.perf_counter()
            vectors = await self._embedder.embed([chunk_by_pos[r.pos_key].text for r in to_embed])
            self._stage_done(ref.path, "embed", t0, len(vectors))
            ready = [
                Vector(
                    chunk_id=r.chunk_id,
                    values=v.values,
                    embed_dims=v.embed_dims,
                    embed_model=v.embed_model,
                )
                for r, v in zip(to_embed, vectors, strict=True)
            ]
            self._stage, t0 = "upsert", time.perf_counter()
            await self._store.upsert(
                ready, [self._payload(chunk_by_pos[r.pos_key], ref) for r in to_embed]
            )
            self._stage_done(ref.path, "upsert", t0, len(ready))
            report.embedded += len(to_embed)
            report.upserted += len(to_embed)
        # Reordered chunks keep their ids AND their embeddings — a metadata-only patch (§10.2).
        if d.reordered:
            self._stage, t0 = "patch", time.perf_counter()
            for moved_ref in d.reordered.values():
                await self._store.set_payload([moved_ref.chunk_id], {"pos_key": moved_ref.pos_key})
            self._stage_done(ref.path, "patch", t0, len(d.reordered))
        # Saga commit: chunk index + committed row in one transaction.
        self._stage = "commit"
        with self._state.transaction():
            self._state.replace_chunks(doc_id, list(new_index.values()))
            self._state.upsert_doc(
                self._record_for(ref, doc_id, chunks, meta, status="committed", prev=prev)
            )
        # The old generation's vectors are only disposable once the saga committed (§10.4
        # retry contract): an aborted ingest must never have deleted the recoverable state.
        pending_removals.extend(removals)

    async def _move_document(
        self, action: DocAction, report: SyncReport, index: int = 1, total: int = 1
    ) -> None:
        ref, old = action.ref, action.record
        assert ref is not None and old is not None  # moved actions carry both sides
        self._emit(DocStarted(ref.path, index, total, "moved"))
        t_doc = time.perf_counter()
        owner = uuid.uuid4().hex
        try:
            lock = self._state.acquire_doc_lock(old.doc_id, owner)
        except StateLockHeldError:
            report.errors.append(f"{ref.path}: doc lock held — skipped (another runner)")
            self._emit(DocFailed(ref.path, "lock", "doc lock held — skipped (another runner)"))
            return
        try:
            current = self._state.get_by_path(ref.path)
            if current is not None and current.content_hash == ref.content_hash:
                self._reconcile_paths(current, ref)
                report.unchanged += 1
                self._emit(DocFinished(ref.path, "unchanged", time.perf_counter() - t_doc))
                return
            # Zero embedding (§10.1): patch the stored payloads' path, remap the path rows.
            t0 = time.perf_counter()
            if old.chunk_ids:
                await self._store.set_payload(old.chunk_ids, {"path": ref.path})
            with self._state.transaction():
                self._state.remove_path(old.doc_id, old.path)
                self._state.upsert_doc(replace(old, path=ref.path))
            report.moved += 1
            self._stage_done(ref.path, "patch", t0, len(old.chunk_ids))
            self._emit(DocFinished(ref.path, "moved", time.perf_counter() - t_doc))
        except Exception as exc:
            report.errors.append(f"{ref.path}: {exc}")
            self._emit(DocFailed(ref.path, "patch", str(exc)))
        finally:
            self._state.release_doc_lock(lock)

    def _reconcile_unchanged(self, actions: list[DocAction], report: SyncReport) -> None:
        for action in actions:
            assert action.record is not None and action.ref is not None
            self._reconcile_paths(action.record, action.ref)
            report.unchanged += 1

    def _reconcile_paths(self, record: DocumentRecord, ref: DocumentRef) -> None:
        """Keep the manifest honest for a content-unchanged doc: a stale primary path (its
        file was deleted/moved elsewhere) remaps to the listed one, no vectors touched (7.6)."""
        if record.path == ref.path:
            return
        with self._state.transaction():
            self._state.remove_path(record.doc_id, record.path)
            self._state.upsert_doc(replace(record, path=ref.path))

    # -- build + record helpers -----------------------------------------------

    def _parse_step(self, ref: DocumentRef, doc_id: str) -> Any:  # noqa: ANN401
        raw = self._source.read(ref)
        parsed = self._parser.parse(ref, raw)
        # Chunk identity is doc-namespaced: chunk under the document's STABLE doc_id.
        if parsed.doc_id != doc_id:
            parsed = replace(parsed, doc_id=doc_id)
        return parsed

    def _build(
        self, ref: DocumentRef, doc_id: str, *, emit: bool = False
    ) -> tuple[list[Chunk], dict[str, Any]]:
        """read → parse → chunk → metadata. ``emit`` reports each stage (sync path only; the
        janitor's backfill rebuilds silently and reports through ``JanitorFinished``)."""
        self._stage, t0 = "parse", time.perf_counter()
        parsed = self._parse_step(ref, doc_id)
        if emit:
            self._stage_done(ref.path, "parse", t0, len(parsed.elements))
        self._stage, t0 = "chunk", time.perf_counter()
        chunks = self._chunker.chunk(parsed)
        if emit:
            self._stage_done(ref.path, "chunk", t0, len(chunks))
        self._stage, t0 = "metadata", time.perf_counter()
        meta = self._extractor.extract(parsed)
        if emit:
            self._stage_done(ref.path, "metadata", t0, len(meta))
        return chunks, meta

    async def _build_async(
        self, ref: DocumentRef, doc_id: str, *, emit: bool = False
    ) -> tuple[list[Chunk], dict[str, Any]]:
        """Offload CPU-bound read/parse/chunk/metadata to worker threads (FLOW G12) while
        keeping event emissions on the event loop thread."""
        self._stage, t0 = "parse", time.perf_counter()
        parsed = await asyncio.to_thread(self._parse_step, ref, doc_id)
        if emit:
            self._stage_done(ref.path, "parse", t0, len(parsed.elements))
        self._stage, t0 = "chunk", time.perf_counter()
        chunks = await asyncio.to_thread(self._chunker.chunk, parsed)
        if emit:
            self._stage_done(ref.path, "chunk", t0, len(chunks))
        self._stage, t0 = "metadata", time.perf_counter()
        meta = await asyncio.to_thread(self._extractor.extract, parsed)
        if emit:
            self._stage_done(ref.path, "metadata", t0, len(meta))
        return chunks, meta

    def _record_for(
        self,
        ref: DocumentRef,
        doc_id: str,
        chunks: list[Chunk],
        meta: dict[str, Any],
        *,
        status: RecordStatus,
        prev: DocumentRecord | None,
        chunk_ids: list[str] | None = None,
    ) -> DocumentRecord:
        return DocumentRecord(
            doc_id=doc_id,
            path=ref.path,
            content_hash=ref.content_hash,
            metadata_hash=_meta_hash(meta),
            status=status,
            updated_at=datetime.now(UTC).isoformat(),
            chunk_ids=chunk_ids if chunk_ids is not None else [c.chunk_id for c in chunks],
            mtime=ref.mtime,
            size=ref.size,
            parser_version=self._parser.parser_version,
            chunker_version=self._chunker.strategy_version,
            embed_model=self._embedder.model_version,
            embed_dims=self._embedder.dim,
            ingest_generation=prev.ingest_generation + 1 if prev else 1,
        )

    @staticmethod
    def _payload(chunk: Chunk, ref: DocumentRef) -> dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "text": chunk.text,
            "pos_key": chunk.pos_key,
            "section": chunk.section or "",
            "path": ref.path,
        }
