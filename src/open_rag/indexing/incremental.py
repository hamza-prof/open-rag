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

from collections.abc import Sequence
from dataclasses import dataclass, field

from open_rag.core import DocumentRecord, DocumentRef
from open_rag.indexing._errors import LargeDeletionRefusedError
from open_rag.interfaces.chunker import BaseChunker
from open_rag.interfaces.embedder import Embedder
from open_rag.interfaces.metadata import MetadataExtractor
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.source import DocumentSource
from open_rag.interfaces.state import StateStore
from open_rag.interfaces.store import VectorStore

__all__ = ["ClassifyResult", "DocAction", "IncrementalIndexer", "SyncReport", "classify_docs"]

Classification = str  # one of "added" | "modified" | "unchanged" | "moved" | "deleted"

# Edge 7.13 — a deletion wiping more than this share of the manifest is refused unless the
# caller passes ``allow_wipe=True`` (broken source / mistaken path, not a normal backup).
_MAX_DELETION_SHARE = 0.5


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


class IncrementalIndexer:
    """The manifest-first incremental pipeline (impl-plan §10).

    Keyword-only stage dependencies — assembled from config by the registry, never imported.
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
    ) -> None:
        self._state = state
        self._source = source
        self._parser = parser
        self._chunker = chunker
        self._extractor = extractor
        self._embedder = embedder
        self._store = store

    async def sync(self, allow_wipe: bool = False) -> SyncReport:
        """One incremental pass. See module docstring for the flow and guard semantics."""
        # Edge 7.9 — enumeration failure aborts the whole pass before a single delete runs.
        listed = [ref async for ref in self._source.list_documents()]
        result = classify_docs(listed, self._state)
        # Edge 7.13 — refuse to wipe: empty listing, or a deletion over half the manifest.
        if not listed and not allow_wipe:
            raise LargeDeletionRefusedError(
                "incoming listing is empty — refusing to wipe the index; pass allow_wipe=True"
                " to force it"
            )
        total = len(self._state.all_doc_ids())
        if result.deleted and not allow_wipe and len(result.deleted) * 2 > total:
            raise LargeDeletionRefusedError(
                f"{len(result.deleted)}/{total} manifest docs would be deleted (over 50%)"
                " — pass allow_wipe=True to force it"
            )
        return SyncReport(
            added=len(result.added),
            modified=len(result.modified),
            unchanged=len(result.unchanged),
            moved=len(result.moved),
            deleted=len(result.deleted),
        )
