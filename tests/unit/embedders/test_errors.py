"""``EmbeddingDimensionError`` — the typed dim-mismatch surface (edge 5.6, M8)."""

from __future__ import annotations

import open_rag.embedders as pkg


def test_embedder_errors_from_public_package() -> None:
    from open_rag.embedders import EmbeddingDimensionError

    ex = EmbeddingDimensionError("model ollama:nx produced 7 dims; expected 8")
    assert isinstance(ex, Exception)


def test_reexport_matches_private_module() -> None:
    from open_rag.embedders import EmbeddingDimensionError as E
    from open_rag.embedders import _errors

    assert E is _errors.EmbeddingDimensionError
    assert pkg.EmbeddingDimensionError is E
