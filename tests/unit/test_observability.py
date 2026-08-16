"""Unit tests for the Logfire observability helpers (M3) — cross-ref edge-cases.md §13.

M3 covers only the low-cardinality label gate (``validate_attributes``) and offline configure;
the span/metric wrappers are deferred to M11 (the real pipeline) where they're consumed.
"""

from __future__ import annotations

import pytest


def test_logfire_forbidden_label_rejected() -> None:
    """High-cardinality ids (doc_id/run_id/chunk_id) must never become metric labels — they'd
    blow up the label cardinality and the metrics backend."""
    from open_rag.observability.logfire import validate_attributes

    with pytest.raises(ValueError):
        validate_attributes({"doc_id": "x"})  # forbidden
    with pytest.raises(ValueError):
        validate_attributes({"chunk_id": "c", "run_id": "r"})


def test_logfire_allowed_labels_pass_through() -> None:
    from open_rag.observability.logfire import validate_attributes

    out = validate_attributes({"stage": "embed", "op": "upsert", "status": "ok"})
    assert out == {"stage": "embed", "op": "upsert", "status": "ok"}


def test_logfire_configure_offline_idempotent() -> None:
    """``configure_offline`` must not raise and must be safe to call repeatedly."""
    from open_rag.observability.logfire import configure_offline

    configure_offline()
    configure_offline()  # idempotent
