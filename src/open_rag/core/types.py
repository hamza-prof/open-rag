"""Canonical domain models for the OpenRAG ingestion pipeline.

All models are **frozen stdlib dataclasses** (impl-plan §4): immutable, fully type-hinted, zero-cost
on construction (the chunker/embedder hot path builds thousands of ``Chunk``/``Vector``). JSON
(de)serialization uses a cached ``pydantic.TypeAdapter`` per type (``to_json`` / ``from_json``),
so schema-build cost is paid once and we get correct handling of nested dataclasses,
``tuple[int,int,int,int]`` spans, ``dict[int, Any]`` page keys, ``Optional`` and ``Literal`` at JSON
boundaries (cold paths: manifest in M10, API in M12).

Caveat: ``Literal`` fields are **type-hint only** — stdlib dataclasses do not validate them at
runtime; ``mypy`` strict is the enforcement layer at call sites. Do not add runtime
``__post_init__`` asserts on the hot path.

The two ``content_hash`` fields are *different things* and must not be conflated:
- ``DocumentRef.content_hash`` / ``ParsedDocument.content_hash`` = SHA-256 of **raw file bytes**
  (computed by the loader in M4); feeds ``ids.doc_id_from_content``.
- ``Chunk.content_hash`` = SHA-256 of **normalized chunk text** (``ids.content_hash``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

from pydantic import TypeAdapter

__all__ = [
    "DocumentRef",
    "ElementMetadata",
    "Element",
    "TableData",
    "ParsedDocument",
    "Chunk",
    "Vector",
    "Record",
    "DocumentRecord",
    "ScoredDoc",
    "to_json",
    "from_json",
]

ElementType = Literal["text", "heading", "table", "code", "list"]
RecordStatus = Literal["in_progress", "committed", "failed"]

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class DocumentRef:
    """A reference to a document at a source — its content-addressed id plus path/stat metadata."""

    doc_id: str
    path: str
    size: int
    mtime: float
    ctime: float
    content_hash: str  # raw-bytes document hash (loader, M4); feeds ids.doc_id_from_content
    mime: str | None = None


@dataclass(frozen=True, slots=True)
class ElementMetadata:
    """Per-element metadata. Union of markdown (section/heading_path/line_*) and PDF/Docling
    (coordinates/ocr_confidence/base_dir/content_layer) needs. ``source`` is required."""

    source: str
    section: str | None = None
    heading_path: list[str] = field(default_factory=list)
    heading_level: int | None = None
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    parent_id: str | None = None
    reading_order_index: int | None = None
    content_layer: str | None = None
    languages: list[str] = field(default_factory=list)
    base_dir: str | None = None
    ocr_confidence: float | None = None
    coordinates: tuple[float, float, float, float] | None = None
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TableData:
    """A table's grid cells + optional HTML/caption/cell spans."""

    rows: list[list[str]] = field(default_factory=list)
    caption: str | None = None
    spans: list[tuple[int, int, int, int]] = field(default_factory=list)
    html: str | None = None


@dataclass(frozen=True, slots=True)
class Element:
    """A parsed document element (text/heading/table/code/list). ``kind`` (not ``type``) to avoid
    shadowing the builtin. ``table`` is set only when ``kind == "table"``."""

    element_id: str
    kind: ElementType
    text: str
    metadata: ElementMetadata
    level: int | None = None
    table: TableData | None = None


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """A parsed document: elements + structure + metadata. ``is_complete`` defaults to ``False``
    (impl-plan §4: an empty/in-progress parse is an *explicit* state, never a silent ``[]``)."""

    doc_id: str
    source: str
    parser_version: str
    content_hash: str  # raw-bytes document hash
    elements: list[Element] = field(default_factory=list)
    pages: dict[int, Any] | None = None
    toc: list[dict[str, Any]] | None = None
    is_complete: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Chunk:
    """A chunk ready for embedding.

    ``chunk_id`` is doc-namespaced + section-baked (ids.chunk_id); ``pos_key`` is the positional
    diff key (ids.pos_key). Carries parser/chunker provenance (§12).
    """

    chunk_id: str
    doc_id: str
    pos_key: str
    text: str
    content_hash: str  # normalized chunk-text hash (ids.content_hash)
    strategy: str
    strategy_version: str
    chunk_index: int
    section: str | None = None
    start_char: int | None = None
    end_char: int | None = None
    token_count: int | None = None
    heading_path: list[str] = field(default_factory=list)
    content_type: str | None = None
    page: int | None = None
    source: str | None = None
    parser_version: str = ""
    chunker_version: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Vector:
    """An embedding vector. Carries ``embed_model`` + ``embed_dims`` per the determinism
    contract (§12) so the store can refuse to serve an index whose model ≠ the recorded one."""

    chunk_id: str
    values: list[float]
    embed_dims: int
    embed_model: str


@dataclass(frozen=True, slots=True)
class Record:
    """The vector-store canonical record (impl-plan §4): a point id + vector + payload.

    Minimal in M2; expanded by the Qdrant store in M9 (the point id is
    ``uuid5("{doc_id}#{section}:{chunk_index}")``, computed in M9).
    """

    id: str
    vector: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """A StateStore manifest row (plan.md M2 ``Record`` renamed; avoids §4 ``Record`` collision).

    ``updated_at`` is an ISO-8601 *string* (impl-plan §4: datetimes via ``.isoformat()``) so
    the codec stays trivial. ``chunk_ids`` are canonical (doc-namespaced) chunk ids — they feed
    the vector-store ``delete`` (which maps to point ids per backend). The provenance columns
    (parser/chunker versions, embed model/dims, ingest generation) exist so M10's janitor can
    rebuild/verify without re-deriving anything.
    """

    doc_id: str
    path: str
    content_hash: str
    metadata_hash: str
    status: RecordStatus
    updated_at: str
    chunk_ids: list[str] = field(default_factory=list)
    vector_ids: list[str] = field(default_factory=list)
    mtime: float = 0.0
    size: int = 0
    parser_version: str = ""
    chunker_version: str = ""
    embed_model: str = ""
    embed_dims: int = 0
    ingest_generation: int = 0


@dataclass(frozen=True, slots=True)
class ScoredDoc:
    """A search hit.

    ``score`` is normalized to [0, 1] **at the store layer** in M9 (COSINE returns [-1, 1]);
    the type permits the range, enforcement is M9. ``distance`` is the raw distance, if any.
    """

    chunk_id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)
    distance: float | None = None


# ---------------------------------------------------------------------------
# JSON codec: cached TypeAdapter per type. Schema-build cost paid once; hot path never calls this.
# ---------------------------------------------------------------------------

_adapters: dict[type, TypeAdapter[Any]] = {}


def _adapter(t: type[T]) -> TypeAdapter[T]:
    """Return the (cached) TypeAdapter for ``t``, building it once."""
    cached = _adapters.get(t)
    if cached is None:
        cached = TypeAdapter(t)
        _adapters[t] = cached
    return cached


def to_json(obj: T, t: type[T]) -> str:
    """Serialize ``obj`` (of type ``t``) to a JSON string. The explicit type is required so that
    ``list[Chunk]`` / ``dict[int, Any]`` etc. round-trip without relying on inference."""
    return _adapter(t).dump_json(obj).decode("utf-8")


def from_json(t: type[T], data: str) -> T:
    """Deserialize ``data`` to an instance of ``t``."""
    return _adapter(t).validate_json(data)
