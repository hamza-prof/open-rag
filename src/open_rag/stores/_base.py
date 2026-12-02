"""Shared offline helpers for all ``VectorStore`` plugins.

Centralizes the cross-provider invariants so every vector database plugin enforces identical
safety guarantees without duplicating boilerplate:

- ``point_id`` — deterministic ``uuid5(OPENRAG_NAMESPACE, chunk_id)``
- ``validate_filter`` — canonical filter DSL validator (fails loudly on invalid keys/shapes)
- ``validate_field_name`` — strict identifier check for SQL / expression-based stores
- ``validate_upsert_batch`` — pre-write length, uniform-dim/model, and collection-gate checks
- ``normalize_cosine_similarity`` / ``normalize_cosine_distance`` — clamped ``[0.0, 1.0]`` scores
- ``run_with_retry`` — shared tenacity exponential backoff for transient network faults
- ``require_sdk`` — lazy optional-SDK import with actionable install hint
- ``encode_primitive_payload`` / ``decode_primitive_payload`` — lossless primitive serialization
- ``matches_filter`` — pure-Python canonical DSL evaluator
"""

from __future__ import annotations

import importlib
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping
from types import ModuleType
from typing import Any, TypeVar

from open_rag.core import Vector
from open_rag.core.ids import OPENRAG_NAMESPACE
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError

__all__ = [
    "DEFAULT_UPSERT_BATCH",
    "FIELD_NAME_RE",
    "JSON_PREFIX",
    "RANGE_KEYS",
    "TOP_FILTER_KEYS",
    "decode_primitive_payload",
    "encode_primitive_payload",
    "is_transient_error",
    "matches_filter",
    "normalize_cosine_distance",
    "normalize_cosine_similarity",
    "point_id",
    "require_sdk",
    "run_with_retry",
    "validate_field_name",
    "validate_filter",
    "validate_upsert_batch",
]

_T = TypeVar("_T")

DEFAULT_UPSERT_BATCH = 256
TOP_FILTER_KEYS = ("must", "must_not", "should")
RANGE_KEYS = ("gt", "gte", "lt", "lte")
FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
JSON_PREFIX = "__openrag_json__:"
_DEFAULT_MAX_ATTEMPTS = 3
_DEFAULT_WAIT_BASE = 0.25


def point_id(chunk_id: str) -> str:
    """``uuid5(OPENRAG_NAMESPACE, chunk_id)`` — deterministic, reorder-stable, idempotent."""
    return str(uuid.uuid5(OPENRAG_NAMESPACE, chunk_id))


def validate_field_name(field: str) -> str:
    """Ensure ``field`` is a safe identifier (prevents SQL / expression injection)."""
    if not isinstance(field, str) or not FIELD_NAME_RE.match(field):
        raise ValueError(f"invalid filter/payload field name {field!r}")
    return field


def validate_filter(
    filter: Mapping[str, Any] | None,
) -> dict[str, list[dict[str, Any]]] | None:
    """Validate the canonical filter DSL; returns normalized branches or ``None`` if empty."""
    if filter is None:
        return None
    if not isinstance(filter, Mapping):
        raise ValueError(f"filter must be a mapping or None, got {type(filter).__name__}")

    unknown = [k for k in filter if k not in TOP_FILTER_KEYS]
    if unknown:
        raise ValueError(f"unknown filter keys {sorted(unknown)!r}; expected {TOP_FILTER_KEYS!r}")

    out: dict[str, list[dict[str, Any]]] = {}
    for branch in TOP_FILTER_KEYS:
        conds = filter.get(branch)
        if conds is None:
            continue
        if not isinstance(conds, list):
            raise ValueError(f"filter.{branch!r} must be a list of conditions, got {conds!r}")
        normalized: list[dict[str, Any]] = []
        for cond in conds:
            if not isinstance(cond, Mapping):
                raise ValueError(f"filter.{branch!r}: condition must be a mapping, got {cond!r}")
            field = cond.get("field")
            if not isinstance(field, str) or not field:
                raise ValueError(f"condition missing a string 'field': {dict(cond)!r}")
            if "match" in cond:
                normalized.append({"field": field, "match": cond["match"]})
            elif "range" in cond:
                rng = cond["range"]
                if not isinstance(rng, Mapping) or not rng:
                    raise ValueError(f"condition on {field!r}: 'range' must be a non-empty mapping")
                bad = [k for k in rng if k not in RANGE_KEYS]
                if bad:
                    raise ValueError(f"condition on {field!r}: unknown range keys {sorted(bad)!r}")
                normalized.append({"field": field, "range": dict(rng)})
            else:
                raise ValueError(f"condition on {field!r} needs 'match' or 'range'")
        if normalized:
            out[branch] = normalized

    return out or None


def validate_upsert_batch(
    vectors: list[Vector],
    payloads: list[dict[str, Any]],
    gate: tuple[int, str] | None,
) -> bool:
    """Validate an upsert batch before any write. Returns ``False`` if empty (caller skips)."""
    if not vectors:
        if payloads:
            raise ValueError(f"upsert: 0 vectors != {len(payloads)} payloads")
        return False
    if len(vectors) != len(payloads):
        raise ValueError(f"upsert: {len(vectors)} vectors != {len(payloads)} payloads")
    dims = {v.embed_dims for v in vectors}
    models = {v.embed_model for v in vectors}
    if len(dims) > 1:
        raise StoreDimensionError(f"upsert: non-uniform embed_dims {sorted(dims)} in one batch")
    if len(models) > 1:
        raise StoreMetadataError(f"upsert: non-uniform embed_model {sorted(models)} in one batch")
    if gate is not None:
        gate_dim, gate_model = gate
        batch_dim = next(iter(dims))
        batch_model = next(iter(models))
        if batch_dim != gate_dim:
            raise StoreDimensionError(f"upsert dim {batch_dim} != ensure_collection dim {gate_dim}")
        if batch_model != gate_model:
            raise StoreMetadataError(
                f"upsert model {batch_model!r} != ensure_collection model {gate_model!r}"
            )
    return True


def normalize_cosine_similarity(similarity: float) -> float:
    """Map cosine similarity in ``[-1, 1]`` to clamped ``[0.0, 1.0]``."""
    return max(0.0, min(1.0, (float(similarity) + 1.0) / 2.0))


def normalize_cosine_distance(distance: float) -> float:
    """Map cosine distance ``1 - sim`` in ``[0, 2]`` to clamped ``[0.0, 1.0]``."""
    return max(0.0, min(1.0, 1.0 - float(distance) / 2.0))


def is_transient_error(exc: BaseException) -> bool:
    """Default retry predicate: connection / timeout / httpx transport failures only."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx is a main dep
        return False
    return isinstance(exc, httpx.TransportError)


async def run_with_retry(
    op: Callable[[], Awaitable[_T]],
    *,
    is_retryable: Callable[[BaseException], bool] = is_transient_error,
    max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
    wait_base: float = _DEFAULT_WAIT_BASE,
) -> _T:
    """Execute ``op()`` with exponential backoff on retryable failures only."""
    from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(max_attempts),
        retry=retry_if_exception(is_retryable),
        wait=wait_exponential(multiplier=wait_base, exp_base=2),
        reraise=True,
    ):
        with attempt:
            return await op()
    raise AssertionError("unreachable")  # pragma: no cover


def require_sdk(module_name: str, extra: str) -> ModuleType:
    """Lazy-import an optional vector DB SDK, raising an actionable ``ImportError``."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"optional dependency '{module_name}' is required for the '{extra}' store; "
            f'install it with: pip install "open-rag[{extra}]"'
        ) from exc


def encode_primitive_payload(payload: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert arbitrary payload values to primitives (for Chroma/Pinecone), lossless for JSON."""
    out: dict[str, str | int | float | bool] = {}
    for k, v in payload.items():
        if v is None:
            continue
        if isinstance(v, (bool, int, float, str)):
            out[k] = v
        else:
            out[k] = JSON_PREFIX + json.dumps(v, sort_keys=True, separators=(",", ":"))
    return out


def decode_primitive_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Inverse of ``encode_primitive_payload``."""
    out: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, str) and v.startswith(JSON_PREFIX):
            out[k] = json.loads(v[len(JSON_PREFIX) :])
        else:
            out[k] = v
    return out


def _matches_cond(cond: Mapping[str, Any], payload: Mapping[str, Any]) -> bool:
    field = cond["field"]
    if field not in payload:
        return False
    val = payload[field]
    if "match" in cond:
        target = cond["match"]
        return val in target if isinstance(target, list) else val == target
    rng = cond["range"]
    if val is None:
        return False
    for op, bound in rng.items():
        if op == "gt" and not (val > bound):
            return False
        if op == "gte" and not (val >= bound):
            return False
        if op == "lt" and not (val < bound):
            return False
        if op == "lte" and not (val <= bound):
            return False
    return True


def matches_filter(filter: Mapping[str, Any] | None, payload: Mapping[str, Any]) -> bool:
    """Evaluate a canonical filter DSL against a payload dict."""
    norm = validate_filter(filter)
    if norm is None:
        return True
    if "must" in norm and not all(_matches_cond(c, payload) for c in norm["must"]):
        return False
    if "must_not" in norm and any(_matches_cond(c, payload) for c in norm["must_not"]):
        return False
    return not ("should" in norm and not any(_matches_cond(c, payload) for c in norm["should"]))
