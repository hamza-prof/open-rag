"""``TxtParser`` — plain-text parser plugin (M5c).

Splits decoded text into blank-line-separated paragraphs, one ``kind="text"``
``Element`` per paragraph with 1-indexed ``line_start``/``line_end``. No headings,
tables, or structure — ``section`` is always ``None``. Decoding goes through the
shared ``decode_bytes`` helper (charset-normalizer): binary input raises
``CorruptDocumentError`` (edge 2.4), non-UTF-8/BOM/CJK/RTL input decodes correctly
(edge 2.5, RTL-aware extraction deferred per edge-cases.md), unicode/emoji survive
exactly (edge 2.14), and empty input is a *valid* empty document (markdown 2.1 rule).

Self-registers as ``parser: txt``; entry point ``openrag.parsers.txt``. All
third-party imports are lazy — the module loads in the skeleton ``.[dev]`` install.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from pydantic import BaseModel

from open_rag.config.models import TxtParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

__all__ = ["TxtParser"]

# Stable parser version — part of the determinism contract (impl-plan §12). A change
# here bumps the strategy_version namespace downstream, so never edit silently.
_PARSER_VERSION = "charset-normalizer:{libver}:para"


@register("parser", "txt", config_model=TxtParserConfig)
class TxtParser(Parser):
    """Parse plain-text bytes into paragraph ``Element``s."""

    __config_model__: type[BaseModel] = TxtParserConfig

    def __init__(self, cfg: TxtParserConfig) -> None:
        self._cfg = cfg
        try:
            lib_version = _pkg_version("charset-normalizer")
        except PackageNotFoundError:  # pragma: no cover - lib present if we ever get here
            lib_version = "?"
        self._version = _PARSER_VERSION.format(libver=lib_version)

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from open_rag.parsers._encoding import decode_bytes

        text = decode_bytes(raw, ref.path)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=_paragraph_elements(text, ref.path),
            is_complete=True,
        )


def _paragraph_elements(text: str, source: str) -> list[Element]:
    """Blank-line-split ``text`` into paragraph elements with 1-indexed line ranges."""
    elements: list[Element] = []
    lines = text.split("\n")
    para: list[str] = []
    start = 0
    for line_no, line in enumerate(lines, start=1):
        if line.strip():
            if not para:
                start = line_no
            para.append(line)
        elif para:
            elements.append(_paragraph_element(para, start, line_no - 1, source, len(elements)))
            para = []
    if para:  # final paragraph with no blank line after it
        elements.append(_paragraph_element(para, start, len(lines), source, len(elements)))
    return elements


def _paragraph_element(
    para: list[str], line_start: int, line_end: int, source: str, idx: int
) -> Element:
    return Element(
        element_id=f"e{idx}",
        kind="text",
        text="\n".join(para),
        metadata=ElementMetadata(source=source, line_start=line_start, line_end=line_end),
    )
