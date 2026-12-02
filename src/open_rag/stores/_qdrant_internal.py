"""Offline helpers for ``QdrantVectorStore`` (M9): point-id mapping + canonical-filter transpiler.

Pure functions, no client — unit-tested without a container. ``point_id`` maps the stable,
reorder-stable ``chunk_id`` (``core.ids.chunk_id``, doc-namespaced, ``chunk_index`` excluded) to
a deterministic uuid5 point id (D2): idempotent upsert, M10 janitor-deletable from chunk_ids.
``transpile_filter`` converts the canonical Qdrant-shaped dict DSL (D1 — ``must``/``must_not``/
``should`` lists of ``{"field", "match"}`` / ``{"field", "range"}`` conditions) into live
``qdrant_client.models.Filter`` objects; anything it cannot parse raises ``ValueError`` — a bad
DSL fails loudly, never silently matches-all.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from open_rag.core.ids import OPENRAG_NAMESPACE
from open_rag.stores._base import (
    DEFAULT_UPSERT_BATCH as _UPSERT_BATCH,
)
from open_rag.stores._base import (
    point_id,
    validate_filter,
)

if TYPE_CHECKING:
    from qdrant_client import models as qdrant_models
    from qdrant_client.http.models import Condition as QdrantCondition

__all__ = ["OPENRAG_NAMESPACE", "_PAYLOAD_INDEXES", "_UPSERT_BATCH", "point_id", "transpile_filter"]

# field -> qdrant PayloadSchemaType name; created idempotently at ensure_collection (D4).
_PAYLOAD_INDEXES: tuple[tuple[str, str], ...] = (
    ("doc_id", "keyword"),
    ("source", "keyword"),
    ("content_hash", "keyword"),
    ("chunk_id", "keyword"),
    ("section", "keyword"),
    ("status", "keyword"),
    ("page", "integer"),
    ("created_at", "datetime"),
)


def _transpile_condition(cond: Mapping[str, Any]) -> qdrant_models.FieldCondition:
    import qdrant_client.models as m

    field = str(cond["field"])
    if "match" in cond:
        match_value = cond["match"]
        matcher = (
            m.MatchAny(any=match_value)
            if isinstance(match_value, list)
            else m.MatchValue(value=match_value)
        )
        return m.FieldCondition(key=field, match=matcher)

    rng = cond["range"]
    if all(isinstance(rng[k], str) for k in rng):
        rng_obj: qdrant_models.Range | qdrant_models.DatetimeRange = m.DatetimeRange(**rng)
    else:
        rng_obj = m.Range(**rng)
    return m.FieldCondition(key=field, range=rng_obj)


def transpile_filter(filter: Mapping[str, Any] | None) -> qdrant_models.Filter | None:
    """Canonical Qdrant-shaped dict DSL (D1) → ``models.Filter``; ``None``/empty → ``None``."""
    import qdrant_client.models as m

    norm = validate_filter(filter)
    if norm is None:
        return None

    must: list[QdrantCondition] = [_transpile_condition(c) for c in norm.get("must", [])]
    must_not: list[QdrantCondition] = [_transpile_condition(c) for c in norm.get("must_not", [])]
    should: list[QdrantCondition] = [_transpile_condition(c) for c in norm.get("should", [])]

    return m.Filter(
        must=must or None,
        must_not=must_not or None,
        should=should or None,
    )
