"""The pipeline: stages built from config + one incremental run → ``RunReport`` (M11, §8).

``Pipeline`` does not loop over documents itself — ``IncrementalIndexer.sync`` owns the per-doc
loop (and its continue-on-error). The pipeline adds what a *run* needs around it: assembly from
config, a ``run_id``, the collection gate (``ensure_collection``), a Logfire span, the
``RunStarted`` / ``RunFinished`` events and the ``RunReport``.
"""

from __future__ import annotations

import inspect
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import logfire

from open_rag.config.settings import Settings
from open_rag.indexing.events import Event, EventSink, RunFinished, RunStarted
from open_rag.indexing.incremental import IncrementalIndexer, JanitorReport, SyncReport
from open_rag.interfaces.chunker import BaseChunker
from open_rag.interfaces.embedder import Embedder
from open_rag.interfaces.metadata import MetadataExtractor
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.source import DocumentSource
from open_rag.interfaces.state import StateStore
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import PluginRegistry

__all__ = ["Pipeline", "RunReport", "build_source_and_parser", "collection_name"]


@dataclass(frozen=True, slots=True)
class RunReport:
    """What one pipeline run did: the sync counts plus the run-end janitor's."""

    run_id: str
    started: datetime
    finished: datetime
    added: int
    modified: int
    unchanged: int
    moved: int
    deleted: int
    embedded: int
    upserted: int
    removed_vectors: int
    orphans_deleted: int
    backfilled: int
    stale_repaired: int
    errors: tuple[str, ...]  # "path: reason"

    @property
    def ok(self) -> bool:
        return not self.errors

    @classmethod
    def from_sync(
        cls, run_id: str, started: datetime, finished: datetime, r: SyncReport
    ) -> RunReport:
        return cls(
            run_id=run_id,
            started=started,
            finished=finished,
            added=r.added,
            modified=r.modified,
            unchanged=r.unchanged,
            moved=r.moved,
            deleted=r.deleted,
            embedded=r.embedded,
            upserted=r.upserted,
            removed_vectors=r.removed_vectors,
            orphans_deleted=r.janitor.orphans_deleted,
            backfilled=r.janitor.backfilled_docs,
            stale_repaired=r.janitor.stale_repaired,
            errors=tuple(r.errors),
        )


def _build(
    registry: PluginRegistry,
    kind: str,
    cfg: dict[str, Any],
    **extra_kwargs: Any,  # noqa: ANN401
) -> Any:  # noqa: ANN401
    return registry.build(kind, cfg["type"], cfg, **extra_kwargs)


def _embedder_kwargs(
    registry: PluginRegistry, embedder_type: str, state: StateStore
) -> dict[str, Any]:
    """Wire ``state.embedding_cache()`` into embedders that accept ``cache=`` (FLOW G4)."""
    cache_fn = getattr(state, "embedding_cache", None)
    if cache_fn is None:
        return {}
    spec = registry.get("embedder", embedder_type)
    try:
        params = inspect.signature(spec.cls).parameters
    except (TypeError, ValueError):
        return {}
    if "cache" in params:
        return {"cache": cache_fn()}
    return {}


def build_source_and_parser(
    settings: Settings, registry: PluginRegistry, path: str | None = None
) -> tuple[DocumentSource, Parser]:
    """Build the parser, then the source (``path`` overrides it with a local folder). When the
    parser knows which file types it handles (``type: auto``) and a local source has no
    extension filter, the source lists only those types — an image or a Makefile in the folder
    is skipped, not a failure."""
    p = settings.pipeline
    parser: Parser = _build(registry, "parser", p.parser.model_dump())
    src_cfg: dict[str, Any] = (
        p.source.model_dump() if path is None else {"type": "local", "path": path}
    )
    supported = getattr(parser, "supported_extensions", None)
    if src_cfg["type"] == "local" and not src_cfg.get("extensions") and supported:
        src_cfg["extensions"] = list(supported)
    return _build(registry, "source", src_cfg), parser


def collection_name(settings: Settings) -> str:
    return str(getattr(settings.pipeline.store, "collection", "") or "default")


class Pipeline:
    """Every stage of one configured ingest, ready to run (repeatedly) against ``state``."""

    def __init__(
        self,
        *,
        state: StateStore,
        source: DocumentSource,
        parser: Parser,
        chunker: BaseChunker,
        extractor: MetadataExtractor,
        embedder: Embedder,
        store: VectorStore,
        collection: str,
    ) -> None:
        self.state = state
        self.source = source
        self.parser = parser
        self.chunker = chunker
        self.extractor = extractor
        self.embedder = embedder
        self.store = store
        self.collection = collection

    @classmethod
    def from_settings(
        cls, settings: Settings, registry: PluginRegistry, state: StateStore
    ) -> Pipeline:
        """Build every stage from config (registry lookups; ``KeyError`` for an unknown plugin,
        ``ValidationError`` for a bad plugin config)."""
        p = settings.pipeline
        source, parser = build_source_and_parser(settings, registry)
        emb_kwargs = _embedder_kwargs(registry, p.embedder.type, state)
        return cls(
            state=state,
            source=source,
            parser=parser,
            chunker=_build(registry, "chunker", p.chunker.model_dump()),
            extractor=_build(registry, "metadata", p.metadata.model_dump()),
            embedder=_build(registry, "embedder", p.embedder.model_dump(), **emb_kwargs),
            store=_build(registry, "store", p.store.model_dump()),
            collection=collection_name(settings),
        )

    def _indexer(self, on_event: EventSink | None) -> IncrementalIndexer:
        return IncrementalIndexer(
            self.state,
            source=self.source,
            parser=self.parser,
            chunker=self.chunker,
            extractor=self.extractor,
            embedder=self.embedder,
            store=self.store,
            collection=self.collection,
            on_event=on_event,
        )

    async def _ensure_collection(self) -> None:
        # The collection gate (dim + model) must exist before the first upsert; sync() never
        # creates it.
        await self.store.ensure_collection(self.embedder.dim, self.embedder.model_version)

    async def run(
        self,
        *,
        run_id: str | None = None,
        allow_wipe: bool = False,
        on_event: EventSink | None = None,
    ) -> RunReport:
        """One incremental sync. Typed errors (collection locked, large deletion refused,
        dimension mismatch) and cancellation propagate unchanged."""
        run_id = run_id or uuid.uuid4().hex
        emit = _guarded(on_event)
        started = datetime.now(UTC)
        with logfire.span("pipeline.run {run_id}", run_id=run_id, collection=self.collection):
            emit(RunStarted(run_id))
            await self._ensure_collection()
            sync = await self._indexer(on_event).sync(allow_wipe=allow_wipe)
        report = RunReport.from_sync(run_id, started, datetime.now(UTC), sync)
        emit(RunFinished(run_id, report))
        return report

    async def clean(self, *, on_event: EventSink | None = None) -> JanitorReport:
        """The janitor alone: orphans deleted, missing vectors backfilled, stale sagas undone."""
        await self._ensure_collection()
        return await self._indexer(on_event).reconcile()


def _guarded(on_event: EventSink | None) -> EventSink:
    """The pipeline's own events follow the indexer's rule: a raising subscriber is ignored."""

    warned = False

    def emit(event: Event) -> None:
        nonlocal warned
        if on_event is None:
            return
        try:
            on_event(event)
        except Exception as exc:
            if not warned:  # once, not once per event
                warned = True
                logfire.warn("progress subscriber failed: {error}", error=repr(exc))

    return emit
