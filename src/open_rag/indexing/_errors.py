"""Indexing-level errors for the incremental-indexing subsystem (M10).

One base (``IndexingError``) so M11/M12 can catch the whole family; typed subclasses where a
caller must distinguish behavior:

- ``StateLockHeldError`` — a doc-level lock is held by another live writer (edge 7.8/7.14).
- ``CollectionLockedError`` — the 7.14 single-writer refusal: a second sync targeting the same
  collection while another holds the lease. Subclass of ``StateLockHeldError`` (it is exactly a
  lock rejection; the narrower name lets the watch loop / CLI catch the collection case alone).
- ``LargeDeletionRefusedError`` — the wipe guards (edge 7.13): an empty incoming list, or a diff
  that would delete more than the allowed share of the manifest, refuses to run until the caller
  passes an explicit ``allow_wipe`` opt-in.
"""

from __future__ import annotations

__all__ = [
    "IndexingError",
    "StateLockHeldError",
    "CollectionLockedError",
    "LargeDeletionRefusedError",
]


class IndexingError(Exception):
    """Base for incremental-indexing errors (locks, diff guards, janitor)."""


class StateLockHeldError(IndexingError):
    """A lock (doc-level) is held by another live writer. Message carries the key + owner."""


class CollectionLockedError(StateLockHeldError):
    """Single-writer refusal (edge 7.14): another runner holds the collection's exclusive lease."""


class LargeDeletionRefusedError(IndexingError):
    """Sync refused: the incoming list is empty or deletes a suspiciously large share of the
    manifest — almost always a broken source. Pass ``allow_wipe=True`` to force it."""
