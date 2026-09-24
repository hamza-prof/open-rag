"""``DocxParser`` — python-docx parser plugin (M5c).

``iter_inner_content()`` walks the body in document order, yielding
``Paragraph``/``Table`` alternation (headings, body text, tables stay interleaved).
``Heading N`` styles become ``kind="heading"`` with a heading stack; other
non-empty paragraphs become ``text``; tables become ``TableData`` grids when
``include_tables`` is on.

Synthetic pages (user-approved design): python-docx cannot see Word's rendered
pagination, so ``page_number`` starts at 1 and increments at each *explicit* page
break (``w:br[@w:type="page"]``). Real page count is usually higher — approximate
by construction, and only used as best-effort metadata.

Binary-format asymmetry (approved): structurally-valid-but-contentless docx
raises ``EmptyDocumentError`` (PDF rule); unreadable bytes (not a zip / not an
OPC package) raise ``CorruptDocumentError`` (edge 2.4). Deterministic (2.15/2.14):
fixed style-name matching, no wall-clock values. Self-registers as
``parser: docx``; the python-docx import is lazy (skeleton-safe).
"""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from io import BytesIO
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from open_rag.config.models import DocxParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument, TableData
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

if TYPE_CHECKING:  # typing only — no python-docx import at module level (skeleton rule)
    from docx.document import (
        Document as _DocxDocument,  # noqa: N813  # the class, not docx.api's factory
    )
    from docx.text.paragraph import Paragraph as _DocxParagraph  # noqa: N813

__all__ = ["DocxParser"]

_PARSER_VERSION = "python-docx:{libver}:T={tables}"
_HEADING_STYLE = re.compile(r"Heading (\d+)$")
_MISSING = "DocxParser requires python-docx — install with: pip install 'open-rag[parsers]'"


@register("parser", "docx", config_model=DocxParserConfig)
class DocxParser(Parser):
    """python-docx-backed DOCX parser with synthetic page numbers."""

    __config_model__: type[BaseModel] = DocxParserConfig

    def __init__(self, cfg: DocxParserConfig) -> None:
        self._cfg = cfg
        try:
            lib_version = _pkg_version("python-docx")
        except PackageNotFoundError:  # pragma: no cover - lib present if we ever get here
            lib_version = "?"
        self._version = _PARSER_VERSION.format(libver=lib_version, tables=int(cfg.include_tables))

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from open_rag.parsers.errors import CorruptDocumentError, EmptyDocumentError

        try:
            from docx import Document
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc
        try:
            document: _DocxDocument = Document(BytesIO(raw))
            items = list(document.iter_inner_content())
        except Exception as exc:
            raise CorruptDocumentError(f"{ref.path}: not a readable .docx: {exc}") from exc

        elements: list[Element] = []
        toc: list[dict[str, Any]] = []
        # Heading stack: (level, text, element_id) — same semantics as markdown.py.
        stack: list[tuple[int, str, str]] = []
        page = 1
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        for item in items:
            if isinstance(item, Paragraph):
                this_page = page
                page += _page_breaks(item)
                text = item.text
                if not text.strip():
                    continue
                level = _heading_level(item)
                eid = f"e{len(elements)}"
                if level is None:
                    elements.append(
                        Element(
                            element_id=eid,
                            kind="text",
                            text=text,
                            metadata=_stack_meta(stack, ref.path, page_number=this_page),
                        )
                    )
                    continue
                while stack and stack[-1][0] >= level:
                    stack.pop()
                elements.append(
                    Element(
                        element_id=eid,
                        kind="heading",
                        text=text,
                        metadata=ElementMetadata(
                            source=ref.path,
                            section=text,
                            heading_path=[s[1] for s in stack] + [text],
                            heading_level=level,
                            parent_id=stack[-1][2] if stack else None,
                            page_number=this_page,
                        ),
                        level=level,
                    )
                )
                toc.append({"level": level, "text": text})
                stack.append((level, text, eid))
            elif isinstance(item, Table) and self._cfg.include_tables:
                rows = [[cell.text for cell in row.cells] for row in item.rows]
                if any(any(c.strip() for c in r) for r in rows):
                    elements.append(
                        Element(
                            element_id=f"e{len(elements)}",
                            kind="table",
                            text="\n".join(" | ".join(r) for r in rows),
                            metadata=_stack_meta(stack, ref.path, page_number=page),
                            table=TableData(rows=rows),
                        )
                    )

        if not elements:
            raise EmptyDocumentError(
                f"{ref.path}: parsed successfully but contains no extractable content"
            )
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=elements,
            toc=toc or None,
            is_complete=True,
            metadata={"num_pages": page},
        )


def _page_breaks(paragraph: _DocxParagraph) -> int:
    """Explicit page breaks in this paragraph (python-docx oxml xpath; 'w:' pre-registered)."""
    # private access is inherent to break counting — python-docx's supported xpath surface
    return len(paragraph._p.xpath('.//w:br[@w:type="page"]'))  # noqa: SLF001


def _heading_level(paragraph: _DocxParagraph) -> int | None:
    """Heading level from the style name (``Heading N``), else ``None`` (plain paragraph)."""
    name = getattr(paragraph.style, "name", "") or ""
    match = _HEADING_STYLE.match(name)
    return int(match.group(1)) if match else None


def _stack_meta(
    stack: list[tuple[int, str, str]], source: str, page_number: int
) -> ElementMetadata:
    return ElementMetadata(
        source=source,
        section=stack[-1][1] if stack else None,
        heading_path=[s[1] for s in stack],
        parent_id=stack[-1][2] if stack else None,
        page_number=page_number,
    )
