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

import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from open_rag.core.ids import OPENRAG_NAMESPACE

if TYPE_CHECKING:
    from qdrant_client import models as qdrant_models
    from qdrant_client.http.models import Condition as QdrantCondition

__all__ = ["point_id", "transpile_filter"]

_UPSERT_BATCH = 256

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

_TOP_KEYS = ("must", "must_not", "should")
_RANGE_KEYS = ("gt", "gte", "lt", "lte")


def point_id(chunk_id: str) -> str:
    """uuid5(OPENRAG_NAMESPACE, chunk_id) — deterministic, reorder-stable, idempotent upsert."""
    return str(uuid.uuid5(OPENRAG_NAMESPACE, chunk_id))


def _transpile_condition(cond: Mapping[str, Any]) -> qdrant_models.FieldCondition:
    import qdrant_client.models as m

    field = cond.get("field")
    if not isinstance(field, str) or not field:
        raise ValueError(f"condition missing a string 'field': {dict(cond)!r}")

    if "match" in cond:
        match_value = cond["match"]
        matcher = (
            m.MatchAny(any=match_value)
            if isinstance(match_value, list)
            else m.MatchValue(value=match_value)
        )
        return m.FieldCondition(key=field, match=matcher)

    if "range" in cond:
        rng = cond["range"]
        if not isinstance(rng, Mapping) or not rng:
            raise ValueError(f"condition on {field!r}: 'range' must be a non-empty mapping")
        bad = [k for k in rng if k not in _RANGE_KEYS]
        if bad:
            raise ValueError(f"condition on {field!r}: unknown range keys {sorted(bad)!r}")
        if all(isinstance(rng[k], str) for k in rng):
            rng_obj: qdrant_models.Range | qdrant_models.DatetimeRange = m.DatetimeRange(**rng)
        else:
            rng_obj = m.Range(**rng)
        return m.FieldCondition(key=field, range=rng_obj)

    raise ValueError(f"condition on {field!r} needs 'match' or 'range'")


def transpile_filter(filter: Mapping[str, Any] | None) -> qdrant_models.Filter | None:
    """Canonical Qdrant-shaped dict DSL (D1) → ``models.Filter``; ``None``/empty → ``None``."""
    import qdrant_client.models as m

    if filter is None:
        return None

    unknown = [k for k in filter if k not in _TOP_KEYS]
    if unknown:
        raise ValueError(f"unknown filter keys {sorted(unknown)!r}; expected {_TOP_KEYS!r}")

    must: list[QdrantCondition] = []
    must_not: list[QdrantCondition] = []
    should: list[QdrantCondition] = []
    for branch in _TOP_KEYS:
        conds = filter.get(branch)
        if conds is None:
            continue
        if not isinstance(conds, list):
            raise ValueError(f"filter.{branch!r} must be a list of conditions, got {conds!r}")
        target = {"must": must, "must_not": must_not, "should": should}[branch]
        for cond in conds:
            if not isinstance(cond, Mapping):
                raise ValueError(f"filter.{branch!r}: condition must be a mapping, got {cond!r}")
            target.append(_transpile_condition(cond))

    if not must and not must_not and not should:
        return None

    return m.Filter(
        must=must or None,
        must_not=must_not or None,
        should=should or None,
    )
