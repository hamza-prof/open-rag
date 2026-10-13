"""StateStore interface — the durable ingestion manifest (impl-plan §10.3).

The StateStore is a **transactional key-value document manifest**, not a general DB: it owns

- the per-document row (``DocumentRecord``): identity, content hash, saga status, chunk ids;
- the positional chunk index per document (what ``diff_chunk_sets`` reads);
- the path → doc_id mapping (content-addressed ids are path-decoupled; refcounted for 7.6);
- locks (per-doc 7.8, per-collection single-writer 7.14) with TTL leases;
- the embedding cache (``embeddings`` table, edge 5.8); added in M10 Task 3.

Methods are **sync**: sqlite3 over a local WAL file is microsecond-scale, and the indexer drives
everything from a single event loop. The cache adapter is the only async member (it must satisfy
the runtime-checkable ``EmbeddingCache`` protocol the embedders are built with).

Phase 1 ships ``SQLiteStateStore``; Postgres later is a backend swap behind this ABC. The manifest
is the source of truth — vectors are derived — so every write is transactional and a rollback
must leave zero partial state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from open_rag.core import DocumentRecord
from open_rag.indexing.diff import ChunkRef
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["CollectionLock", "DocLock", "StateStore", "StateStoreProtocol"]

DEFAULT_LOCK_TTL_S = 900.0


@dataclass(frozen=True, slots=True)
class DocLock:
    """The handle :meth:`StateStore.acquire_doc_lock` returns and :meth:`release_doc_lock` takes."""

    doc_id: str
    owner: str
    expires_at: float


@dataclass(frozen=True, slots=True)
class CollectionLock:
    """The handle for the edge 7.14 single-writer lease (one writer per collection at a time)."""

    collection: str
    owner: str
    expires_at: float


class StateStore(ABC):
    """Internal ABC for state stores. Built-in implementations subclass this."""

    # -- documents ------------------------------------------------------------

    @abstractmethod
    def get(self, doc_id: str) -> DocumentRecord | None:
        """The manifest row for ``doc_id``, or ``None``."""

    @abstractmethod
    def get_by_path(self, path: str) -> DocumentRecord | None:
        """The manifest row currently mapped to ``path``, or ``None``."""

    @abstractmethod
    def all_doc_ids(self) -> list[str]:
        """Every doc_id in the manifest."""

    @abstractmethod
    def all_doc_ids_not_in(self, keep: list[str]) -> list[str]:
        """Manifest doc_ids absent from ``keep`` (empty ``keep`` -> the whole index)."""

    @abstractmethod
    def upsert_doc(self, record: DocumentRecord) -> None:
        """Insert or overwrite the row by ``doc_id`` (saga status transitions included)."""

    @abstractmethod
    def delete_doc(self, doc_id: str) -> None:
        """Remove the row + its chunk rows + its path rows. Missing id = no-op."""

    # -- chunk index ----------------------------------------------------------

    @abstractmethod
    def replace_chunks(self, doc_id: str, chunks: list[ChunkRef]) -> None:
        """Atomically replace a doc's chunk rows (the second sync's diff input)."""

    @abstractmethod
    def chunk_index(self, doc_id: str) -> dict[str, ChunkRef]:
        """The doc's chunk index: ``pos_key -> ChunkRef``; ``{}`` for an unknown doc."""

    # -- path mapping (edge 7.6 refcounting) ----------------------------------

    @abstractmethod
    def add_path(self, doc_id: str, path: str) -> None:
        """Register a path→doc_id row (same content at another path)."""

    @abstractmethod
    def remove_path(self, doc_id: str, path: str) -> None:
        """Drop one path row. Dropping the last one is the caller's delete decision."""

    # -- transactions ---------------------------------------------------------

    @abstractmethod
    def transaction(self) -> AbstractContextManager[None]:
        """All writes inside ``with`` are one SQLite transaction; an exception rolls back."""

    # -- locks (edge 7.8 per-doc here; edge 7.14 collection lock is Task 5) ----

    @abstractmethod
    def acquire_doc_lock(self, doc_id: str, owner: str, ttl: float = DEFAULT_LOCK_TTL_S) -> DocLock:
        """Take the doc's exclusive lease. Held live -> ``StateLockHeldError``; expired -> steal."""

    @abstractmethod
    def release_doc_lock(self, lock: DocLock) -> None:
        """Drop the lease by (doc_id, owner) — a stale holder cannot release someone else's."""

    @abstractmethod
    def find_stale_in_progress(self, timeout: float) -> list[DocumentRecord]:
        """Rows stuck ``in_progress`` with ``updated_at`` older than ``timeout`` seconds."""

    # -- single-writer collection lock (edge 7.14) ----------------------------

    @abstractmethod
    def acquire_collection_lock(
        self, collection: str, owner: str, ttl: float = DEFAULT_LOCK_TTL_S
    ) -> CollectionLock:
        """Take the collection's exclusive lease. Held live -> ``CollectionLockedError``."""

    @abstractmethod
    def release_collection_lock(self, lock: CollectionLock) -> None:
        """Drop the lease by (collection, owner) — stale holders cannot displace the new one."""

    @abstractmethod
    def extend_collection_lock(self, lock: CollectionLock, ttl: float) -> CollectionLock:
        """Heartbeat: push the owner's ``expires_at`` forward by ``ttl``; refuse if displaced."""

    def close(self) -> None:  # noqa: B027 - optional teardown hook, not an abstract requirement
        """Release the backing connection (the concrete impl owns the real teardown)."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(
            cls,
            StateStore,
            (
                "get",
                "get_by_path",
                "all_doc_ids",
                "all_doc_ids_not_in",
                "upsert_doc",
                "delete_doc",
                "replace_chunks",
                "chunk_index",
                "add_path",
                "remove_path",
                "transaction",
                "acquire_doc_lock",
                "release_doc_lock",
                "find_stale_in_progress",
                "acquire_collection_lock",
                "release_collection_lock",
                "extend_collection_lock",
            ),
        )


@runtime_checkable
class StateStoreProtocol(Protocol):
    """Public structural protocol — third-party backends satisfy this without importing the ABC."""

    def get(self, doc_id: str) -> DocumentRecord | None: ...

    def get_by_path(self, path: str) -> DocumentRecord | None: ...

    def all_doc_ids(self) -> list[str]: ...

    def all_doc_ids_not_in(self, keep: list[str]) -> list[str]: ...

    def upsert_doc(self, record: DocumentRecord) -> None: ...

    def delete_doc(self, doc_id: str) -> None: ...

    def replace_chunks(self, doc_id: str, chunks: list[ChunkRef]) -> None: ...

    def chunk_index(self, doc_id: str) -> dict[str, ChunkRef]: ...

    def add_path(self, doc_id: str, path: str) -> None: ...

    def remove_path(self, doc_id: str, path: str) -> None: ...

    def transaction(self) -> AbstractContextManager[None]: ...

    def acquire_doc_lock(
        self, doc_id: str, owner: str, ttl: float = DEFAULT_LOCK_TTL_S
    ) -> DocLock: ...

    def release_doc_lock(self, lock: DocLock) -> None: ...

    def find_stale_in_progress(self, timeout: float) -> list[DocumentRecord]: ...

    def acquire_collection_lock(
        self, collection: str, owner: str, ttl: float = DEFAULT_LOCK_TTL_S
    ) -> CollectionLock: ...

    def release_collection_lock(self, lock: CollectionLock) -> None: ...

    def extend_collection_lock(self, lock: CollectionLock, ttl: float) -> CollectionLock: ...
