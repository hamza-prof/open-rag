"""``HTMLParser`` — hybrid trafilatura + bs4 HTML parser plugin (M5c, user-approved).

trafilatura ``bare_extraction(with_metadata=True)`` supplies document metadata
(title/author/sitename/language/date) — non-``None`` values land in
``ParsedDocument.metadata``. bs4/lxml walks a pruned DOM to build structured
elements (heading/text/list/code/table) with a heading stack, mirroring
``markdown.py``'s semantics so the section chunker (M7) gets real structure —
the approved deviation from plan.md's trafilatura-only sketch (trafilatura
flattens headings/tables into plain text).

``include_boilerplate=False`` (default) decomposes known boilerplate tags and
prefers ``<main>``/``<article>`` as the content root; ``True`` keeps everything
and roots at ``<body>``. Decoding goes through the shared ``decode_bytes`` helper
(edges 2.4/2.5/2.14); empty HTML is a valid empty document (markdown 2.1 rule).

Deterministic: fixed lxml tree, fixed tag tables, no network. Inline markup at
block level (a bare ``<span>`` beside text inside a ``<div>``) is emitted as its
own text element rather than merged — simple, deterministic, content-preserving.
Nested tables count their inner rows inside the outer cell text (documented
limitation). Self-registers as ``parser: html``; all third-party imports lazy.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any

from pydantic import BaseModel

from open_rag.config.models import HtmlParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument, TableData
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

__all__ = ["HTMLParser"]

_PARSER_VERSION = "trafilatura:{tver}:bs4:{bver}:B={boilerplate}"

_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
# Decomposed when include_boilerplate=False (edge: boilerplate removal).
_PRUNE_TAGS = (
    "script",
    "style",
    "nav",
    "header",
    "footer",
    "aside",
    "noscript",
    "form",
    "template",
    "iframe",
    "svg",
    "button",
)
_MISSING = (
    "HTMLParser requires trafilatura + beautifulsoup4 — "
    "install with: pip install 'open-rag[parsers]'"
)


def _pkg(name: str) -> str:
    try:
        return _pkg_version(name)
    except PackageNotFoundError:  # pragma: no cover - lib present if we ever get here
        return "?"


@register("parser", "html", config_model=HtmlParserConfig)
class HTMLParser(Parser):
    """Hybrid trafilatura-metadata + bs4-structure HTML parser."""

    __config_model__: type[BaseModel] = HtmlParserConfig

    def __init__(self, cfg: HtmlParserConfig) -> None:
        self._cfg = cfg
        self._version = _PARSER_VERSION.format(
            tver=_pkg("trafilatura"),
            bver=_pkg("beautifulsoup4"),
            boilerplate=int(cfg.include_boilerplate),
        )

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from open_rag.parsers._encoding import decode_bytes
        from open_rag.parsers.errors import CorruptDocumentError

        html = decode_bytes(raw, ref.path)
        soup = self._soup(html)
        if not self._cfg.include_boilerplate:
            for tag in soup.find_all(_PRUNE_TAGS):
                if tag.find(_HEADING_TAGS) is not None:
                    # Real headings live here (e.g. <header><h1>…): unwrap instead
                    # of decomposing so the document's heading structure survives.
                    tag.unwrap()
                else:
                    tag.decompose()
        root = self._content_root(soup)
        elements: list[Element] = []
        toc: list[dict[str, Any]] = []
        try:
            _walk(root, ref.path, [], elements, toc)
        except RecursionError as exc:
            raise CorruptDocumentError(
                f"{ref.path}: HTML nesting exceeds structure limits"
            ) from exc
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=elements,
            toc=toc or None,
            is_complete=True,
            metadata=self._metadata(html),
        )

    @staticmethod
    def _soup(html: str) -> Any:  # noqa: ANN401  (bs4 ships no stubs; registry precedent)
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc
        return BeautifulSoup(html, "lxml")

    def _content_root(self, soup: Any) -> Any:  # noqa: ANN401  (bs4 ships no stubs)
        if not self._cfg.include_boilerplate:
            for name in ("main", "article"):
                found = soup.find(name)
                if found is not None:
                    return found
        return soup.body or soup

    @staticmethod
    def _metadata(html: str) -> dict[str, Any]:
        """Best-effort trafilatura metadata; absent fields are dropped, never None."""
        try:
            from trafilatura import bare_extraction
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc
        doc = bare_extraction(html, with_metadata=True, include_comments=False)
        if doc is None:
            # Verified against trafilatura 2.2.0: bare_extraction returns None for
            # empty or too-thin HTML — no metadata is not an error.
            return {}
        meta: dict[str, Any] = {}
        # getattr: bare_extraction is typed Document | dict[str, Any]; a dict return
        # has none of these attributes, so getattr() answers None and we skip the key.
        for key in ("title", "author", "sitename", "language"):
            value = getattr(doc, key, None)
            if value:
                meta[key] = value
        date = getattr(doc, "date", None)
        if date is not None:
            meta["date"] = date.isoformat() if hasattr(date, "isoformat") else str(date)
        return meta


# (stack entries are (level, text, element_id); shared across the recursion)
def _meta(stack: list[tuple[int, str, str]], source: str) -> ElementMetadata:
    return ElementMetadata(
        source=source,
        section=stack[-1][1] if stack else None,
        heading_path=[s[1] for s in stack],
        parent_id=stack[-1][2] if stack else None,
    )


def _walk(
    node: Any,  # noqa: ANN401  (bs4 ships no stubs)
    source: str,
    stack: list[tuple[int, str, str]],
    elements: list[Element],
    toc: list[dict[str, Any]],
) -> None:
    """Document-order walk: known block tags emit elements, everything else recurses."""
    for child in node.children:
        name = getattr(child, "name", None)
        if name is None:  # bare text directly inside a container
            text = str(child).strip()
            if text:
                elements.append(
                    Element(
                        element_id=f"e{len(elements)}",
                        kind="text",
                        text=text,
                        metadata=_meta(stack, source),
                    )
                )
        elif name in _HEADING_TAGS:
            level = _HEADING_TAGS[name]
            text = child.get_text(" ", strip=True)
            eid = f"e{len(elements)}"
            while stack and stack[-1][0] >= level:
                stack.pop()
            elements.append(
                Element(
                    element_id=eid,
                    kind="heading",
                    text=text,
                    metadata=ElementMetadata(
                        source=source,
                        section=text,
                        heading_path=[s[1] for s in stack] + [text],
                        heading_level=level,
                        parent_id=stack[-1][2] if stack else None,
                    ),
                    level=level,
                )
            )
            toc.append({"level": level, "text": text})
            stack.append((level, text, eid))
        elif name == "p":
            text = child.get_text(" ", strip=True)
            if text:
                elements.append(
                    Element(
                        element_id=f"e{len(elements)}",
                        kind="text",
                        text=text,
                        metadata=_meta(stack, source),
                    )
                )
        elif name == "pre":
            elements.append(
                Element(
                    element_id=f"e{len(elements)}",
                    kind="code",
                    text=child.get_text(),  # verbatim, whitespace-significant
                    metadata=_meta(stack, source),
                )
            )
        elif name in ("ul", "ol"):
            items = [li.get_text(" ", strip=True) for li in child.find_all("li", recursive=False)]
            if any(items):
                elements.append(
                    Element(
                        element_id=f"e{len(elements)}",
                        kind="list",
                        text="\n".join(items),
                        metadata=_meta(stack, source),
                    )
                )
        elif name == "table":
            _table_element(child, stack, source, elements)
        else:  # div/section/blockquote/figure/... — keep descending
            _walk(child, source, stack, elements, toc)


def _table_element(
    node: Any,  # noqa: ANN401  (bs4 ships no stubs)
    stack: list[tuple[int, str, str]],
    source: str,
    elements: list[Element],
) -> None:
    rows = [
        [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
        for tr in node.find_all("tr")
    ]
    rows = [r for r in rows if r]
    if not rows:
        return
    caption = node.find("caption")
    elements.append(
        Element(
            element_id=f"e{len(elements)}",
            kind="table",
            text="\n".join(" | ".join(r) for r in rows),
            metadata=_meta(stack, source),
            table=TableData(
                rows=rows,
                caption=caption.get_text(" ", strip=True) if caption else None,
            ),
        )
    )
