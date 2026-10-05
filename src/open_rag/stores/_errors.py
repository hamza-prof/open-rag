"""Store-level errors for ``VectorStore`` plugins (M9).

``StoreDimensionError`` is the typed surface for a collection/vector whose width does not match
the configured ``dim`` (edge 6.2). ``StoreMetadataError`` is the typed surface for a collection
recorded with a different ``embedding_model`` than the one in play (edge 6.10). Both are raised
exclusively by the ``ensure_collection``/``upsert`` gates, *before* any mutation — dim/model
drift must never be silently stored or partially written. Wrapping each condition in one type
means callers (M10 indexer, M11 orchestrator) do not need to parse provider error shapes: on
the wire, a server-side dim mismatch arrives as an unstable gRPC/REST error, so it is gated
client-side instead.
"""

from __future__ import annotations

__all__ = ["StoreDimensionError", "StoreMetadataError"]


class StoreDimensionError(Exception):
    """A vector or collection dimension does not match the expected ``dim``.

    Raised by the ``ensure_collection`` size gate (collection vector size ≠ requested dim)
    and the ``upsert`` pre-write gate (non-uniform ``embed_dims`` across the batch).
    The message carries the collection name and the conflicting values.
    """


class StoreMetadataError(Exception):
    """A collection is recorded with a different embedding model than requested.

    Raised by the ``ensure_collection`` model gate — recorded ``embedding_model`` ≠ requested
    ``model_version`` (edge 6.10, the §12 "refuse to serve an index whose recorded model ≠ runtime
    model" check). The message carries the collection name and both model versions.
    """
