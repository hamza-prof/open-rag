"""Core domain types (DocumentRef, ParsedDocument, Element, Chunk, Vector, ...) and deterministic
id/hash helpers. Re-exported here so the rest of the pipeline imports from ``open_rag.core``."""

from open_rag.core.ids import (
    OPENRAG_NAMESPACE,
    chunk_id,
    content_hash,
    doc_id_from_content,
    normalize_text,
    pos_key,
)
from open_rag.core.types import (
    Chunk,
    DocumentRecord,
    DocumentRef,
    Element,
    ElementMetadata,
    ParsedDocument,
    Record,
    ScoredDoc,
    TableData,
    Vector,
    from_json,
    to_json,
)

__all__ = [
    "OPENRAG_NAMESPACE",
    "chunk_id",
    "content_hash",
    "doc_id_from_content",
    "normalize_text",
    "pos_key",
    "DocumentRecord",
    "DocumentRef",
    "Element",
    "ElementMetadata",
    "ParsedDocument",
    "Record",
    "ScoredDoc",
    "TableData",
    "Vector",
    "Chunk",
    "from_json",
    "to_json",
]
