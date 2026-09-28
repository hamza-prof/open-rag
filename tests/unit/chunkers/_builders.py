"""Shared ``ParsedDocument`` builders for the chunker unit tests (M7)."""

from __future__ import annotations

import itertools

from open_rag.core import Element, ElementMetadata, ParsedDocument

__all__ = ["el", "make_parsed"]

_eid = itertools.count()


def el(
    text: str,
    kind: str = "text",
    *,
    section: str | None = None,
    heading_path: list[str] | None = None,
    heading_level: int | None = None,
    page: int | None = None,
    eid: str | None = None,
) -> Element:
    """A minimal element carrying the heading fields chunkers consume."""
    return Element(
        element_id=eid or f"e{next(_eid)}",
        kind=kind,  # type: ignore[arg-type]
        text=text,
        metadata=ElementMetadata(
            source="/d1.md",
            section=section,
            heading_path=heading_path if heading_path is not None else [],
            heading_level=heading_level,
            page_number=page,
        ),
    )


def make_parsed(*elements: Element, doc_id: str = "d1") -> ParsedDocument:
    """A complete ``ParsedDocument`` wrapping the given elements."""
    return ParsedDocument(
        doc_id=doc_id,
        source="/d1.md",
        parser_version="p:0.1",
        content_hash="abc",
        elements=list(elements),
        is_complete=True,
    )
