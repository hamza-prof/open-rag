"""``MarkdownParser`` — the first ``Parser`` plugin (M5a, Decision B).

Converts raw markdown bytes into a deterministic ``ParsedDocument``: a flat list of ``Element``s
(text/heading/code/list/table) carrying heading hierarchy (``heading_path`` / ``section`` /
``parent_id``) and 1-indexed source line numbers, plus YAML frontmatter (when enabled) merged into
``ParsedDocument.metadata`` and a heading ``toc``.

Powered by ``markdown-it-py`` (the ``commonmark`` preset + the bundled GFM ``table`` rule) and the
``front_matter`` plugin from ``mdit_py_plugins``. ``MarkdownIt`` is built once in ``__init__`` and
reused across ``parse`` calls; token order is deterministic for identical input, so the
``parser_version``-stamped output satisfies the determinism contract (impl-plan §12).

Edge cases owned by M5a (edge-cases.md §2): empty file → zero elements, not an error (2.1); GFM
tables → ``TableData`` (2.9); no headings → empty heading path (2.11); frontmatter only → metadata
captured, zero body elements (2.12); code/inline code preserved verbatim (2.13); unicode/emoji/CJK
preserved exactly, BOM stripped (2.14); deterministic output (2.15). No typed parser errors are
introduced in M5a — markdown is permissive; corrupt/binary edges are deferred to M5b (PDF).

Self-registers on the default registry as ``"markdown"`` via ``@register``; the entry point
``openrag.parsers.markdown`` points at this class for external discovery.
"""

from __future__ import annotations

from typing import Any

import yaml
from markdown_it import MarkdownIt
from markdown_it.token import Token
from mdit_py_plugins.front_matter import front_matter_plugin
from pydantic import BaseModel

from open_rag.config.models import MarkdownParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument, TableData
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

__all__ = ["MarkdownParser"]

# Stable parser version — part of the determinism contract (impl-plan §12). A change here bumps
# the strategy_version namespace downstream, so never edit silently.
_PARSER_VERSION = "markdown-it-py:0.1"


@register("parser", "markdown", config_model=MarkdownParserConfig)
class MarkdownParser(Parser):
    """Parse markdown bytes into a ``ParsedDocument`` with structure + line numbers."""

    __config_model__: type[BaseModel] = MarkdownParserConfig

    def __init__(self, cfg: MarkdownParserConfig) -> None:
        self._cfg = cfg
        # commonmark preset (no raw-HTML/linkify/strikethrough we don't need); enable the bundled
        # GFM table rule. Built once — MarkdownIt is stateless across parse() calls.
        self._md = MarkdownIt("commonmark").enable("table")
        if cfg.frontmatter:
            self._md.use(front_matter_plugin)

    @property
    def parser_version(self) -> str:
        return _PARSER_VERSION

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        # utf-8-sig strips a leading BOM (U+FEFF) which would otherwise break leading-`#` heading
        # detection; strict decode preserves unicode/emoji/CJK exactly (edge 2.14). Non-UTF-8 input
        # raising UnicodeDecodeError is acceptable for M5a (encoding detection is M5c/TXT-owned).
        text = raw.decode("utf-8-sig")
        tokens = self._md.parse(text, {})
        elements, toc, frontmatter = _extract_elements(tokens, ref.path)
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self.parser_version,
            content_hash=ref.content_hash,
            elements=elements,
            toc=toc or None,
            is_complete=True,
            metadata=frontmatter,
        )


def _line_range(t: Token) -> tuple[int | None, int | None]:
    """1-indexed (start, end) from a 0-indexed, end-exclusive ``token.map``; (None, None) if absent.

    ``map[1]`` is the end-exclusive 0-indexed line, which equals the 1-indexed number of the last
    content line — so a one-line paragraph at index 2 (``map=[2,3]``) yields (3, 3).
    """
    if t.map is None:
        return None, None
    return t.map[0] + 1, t.map[1]


def _extract_elements(
    tokens: list[Token], source: str
) -> tuple[list[Element], list[dict[str, Any]], dict[str, Any]]:
    """Walk markdown-it-py's flat token list into (elements, toc, frontmatter_metadata).

    Returns a heading ``toc`` (one entry per heading) and any parsed frontmatter dict; the caller
    decides whether ``toc`` is empty→``None``. Inline text is always read from the ``inline``
    token's ``.content`` (faithful raw source preserving ``**bold**``/`` `code` `` markup), never
    from a walk over ``children`` (which would drop emphasis/code delimiters).
    """
    elements: list[Element] = []
    toc: list[dict[str, Any]] = []
    frontmatter: dict[str, Any] = {}
    # Heading stack: (level, text, element_id). Maintains the ancestor chain so each element carries
    # its full heading_path and the nearest heading's element_id as parent_id.
    stack: list[tuple[int, str, str]] = []
    idx = 0
    i = 0
    n = len(tokens)

    def _next_inline(j: int) -> str:
        """Content of the inline token expected at index ``j`` ("" if absent/non-inline)."""
        tok = tokens[j] if j < n else None
        return tok.content if tok is not None and tok.type == "inline" else ""

    def _ancestor_meta() -> tuple[str | None, list[str], str | None]:
        """(section, heading_path, parent_id) for a non-heading element under the current stack."""
        if stack:
            _, top_text, top_eid = stack[-1]
            return top_text, [s[1] for s in stack], top_eid
        return None, [], None

    while i < n:
        t = tokens[i]
        ttype = t.type

        if ttype == "heading_open":
            level = int(t.tag[1])
            htext = _next_inline(i + 1)
            eid = f"e{idx}"
            idx += 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent_id = stack[-1][2] if stack else None
            heading_path = [s[1] for s in stack] + [htext]
            line_start, line_end = _line_range(t)
            elements.append(
                Element(
                    element_id=eid,
                    kind="heading",
                    text=htext,
                    metadata=ElementMetadata(
                        source=source,
                        section=htext,
                        heading_path=heading_path,
                        heading_level=level,
                        line_start=line_start,
                        line_end=line_end,
                        parent_id=parent_id,
                    ),
                    level=level,
                )
            )
            toc.append({"level": level, "text": htext, "line_start": line_start})
            stack.append((level, htext, eid))
            i += 3  # heading_open, inline, heading_close

        elif ttype == "paragraph_open":
            ptext = _next_inline(i + 1)
            eid = f"e{idx}"
            idx += 1
            section, heading_path, parent_id = _ancestor_meta()
            line_start, line_end = _line_range(t)
            elements.append(
                Element(
                    element_id=eid,
                    kind="text",
                    text=ptext,
                    metadata=ElementMetadata(
                        source=source,
                        section=section,
                        heading_path=heading_path,
                        line_start=line_start,
                        line_end=line_end,
                        parent_id=parent_id,
                    ),
                )
            )
            i += 3  # paragraph_open, inline, paragraph_close

        elif ttype in ("fence", "code_block"):
            eid = f"e{idx}"
            idx += 1
            lang = t.info.strip() or None
            extra: dict[str, Any] = {"language": lang} if lang else {}
            section, heading_path, parent_id = _ancestor_meta()
            line_start, line_end = _line_range(t)
            elements.append(
                Element(
                    element_id=eid,
                    kind="code",
                    text=t.content,  # verbatim, including trailing newline
                    metadata=ElementMetadata(
                        source=source,
                        section=section,
                        heading_path=heading_path,
                        line_start=line_start,
                        line_end=line_end,
                        parent_id=parent_id,
                        extra=extra,
                    ),
                )
            )
            i += 1

        elif ttype in ("bullet_list_open", "ordered_list_open"):
            close_type = ttype.replace("_open", "_close")
            start_level = t.level
            items: list[str] = []
            j = i + 1
            while j < n and not (tokens[j].type == close_type and tokens[j].level == start_level):
                if tokens[j].type == "inline":
                    items.append(tokens[j].content)
                j += 1
            eid = f"e{idx}"
            idx += 1
            section, heading_path, parent_id = _ancestor_meta()
            line_start, line_end = _line_range(t)
            elements.append(
                Element(
                    element_id=eid,
                    kind="list",
                    text="\n".join(items),
                    metadata=ElementMetadata(
                        source=source,
                        section=section,
                        heading_path=heading_path,
                        line_start=line_start,
                        line_end=line_end,
                        parent_id=parent_id,
                    ),
                )
            )
            i = j + 1

        elif ttype == "table_open":
            start_level = t.level
            rows: list[list[str]] = []
            row: list[str] | None = None
            j = i + 1
            while j < n and not (
                tokens[j].type == "table_close" and tokens[j].level == start_level
            ):
                tt = tokens[j]
                if tt.type == "tr_open":
                    row = []
                elif tt.type in ("th_open", "td_open"):
                    if row is not None:
                        row.append(_next_inline(j + 1))
                elif tt.type == "tr_close":
                    if row is not None:
                        rows.append(row)
                    row = None
                j += 1
            eid = f"e{idx}"
            idx += 1
            section, heading_path, parent_id = _ancestor_meta()
            line_start, line_end = _line_range(t)
            elements.append(
                Element(
                    element_id=eid,
                    kind="table",
                    text="\n".join(" | ".join(r) for r in rows),
                    metadata=ElementMetadata(
                        source=source,
                        section=section,
                        heading_path=heading_path,
                        line_start=line_start,
                        line_end=line_end,
                        parent_id=parent_id,
                    ),
                    table=TableData(rows=rows),  # GFM tables have no spans/caption/html
                )
            )
            i = j + 1

        elif ttype == "front_matter":
            data = yaml.safe_load(t.content)
            if isinstance(data, dict):
                frontmatter.update({str(k): v for k, v in data.items()})
            i += 1

        else:
            # Skip: inline (consumed via peek), *_close, list_item_*, thead/tbody/tr/th/td_*,
            # table_close, hr, blockquote_open/close (inner paragraphs are emitted on their own),
            # and any other structural token. With html=False there are no html_block tokens.
            i += 1

    return elements, toc, frontmatter
