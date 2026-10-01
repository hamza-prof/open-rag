"""Embedder-level errors for ``Embedder`` plugins (M8).

``EmbeddingDimensionError`` is the typed surface raised when a returned vector's width does not
match the configured ``dim`` (edge 5.6). The orchestrator/store layer (M9/M10) catches it to
decide "embedding/config mismatch → abort the ingest pass, serve nothing from the mismatched
model": a dim drift must never be silently stored. Wrapping the condition in one type means
callers do not need to know each provider's failure shapes.
"""

from __future__ import annotations

__all__ = ["EmbeddingDimensionError"]


class EmbeddingDimensionError(Exception):
    """A vector length does not match the embedder's configured dimension.

    Raised exclusively by the shared embed machinery's dim check — both fresh provider
    responses and cache-rehydrated vectors pass through the same gate. The message carries
    the ``model_version``, the expected dim, and the offending length.
    """
