"""Edge-case unit tests for ``MarkdownParser`` (M5a, edge-cases.md §2).

Covers the M5a-owned edges: empty file (2.1), GFM tables (2.9), no headings (2.11), frontmatter
only (2.12), code/inline code (2.13), unicode/emoji/BOM (2.14), determinism (2.15). The shared
``ParserContract`` (tests/contracts/test_markdown_parser_contract.py) covers the contract-level
determinism + completeness assertions; these tests assert the markdown-specific structure.
"""

from __future__ import annotations

from open_rag.config.models import MarkdownParserConfig
from open_rag.core import DocumentRef, ParsedDocument, to_json
from open_rag.parsers.markdown import MarkdownParser


def _ref(raw: bytes) -> DocumentRef:
    return DocumentRef(
        doc_id="d1", path="/d1.md", size=len(raw), mtime=0.0, ctime=0.0, content_hash="rawhash"
    )


def _parser() -> MarkdownParser:
    return MarkdownParser(MarkdownParserConfig())


# 2.1 — empty file → zero elements, not an error.
def test_parser_empty_file() -> None:
    pd = _parser().parse(_ref(b""), b"")
    assert pd.is_complete is True
    assert pd.elements == []
    assert pd.toc is None
    assert pd.metadata == {}
    assert pd.doc_id == "d1"
    assert pd.source == "/d1.md"
    assert pd.content_hash == "rawhash"
    assert pd.parser_version == "markdown-it-py:0.1"


# 2.9 — GFM table → TableData with header + body rows.
def test_md_tables() -> None:
    raw = b"| a | b |\n|---|---|\n| 1 | 2 |\n"
    pd = _parser().parse(_ref(raw), raw)
    assert len(pd.elements) == 1
    el = pd.elements[0]
    assert el.kind == "table"
    assert el.table is not None
    assert el.table.rows == [["a", "b"], ["1", "2"]]
    assert el.table.spans == []
    assert el.table.html is None
    assert el.table.caption is None
    assert el.metadata.line_start == 1
    assert el.metadata.line_end == 3
    assert el.metadata.heading_path == []
    assert el.metadata.section is None
    assert el.metadata.parent_id is None


# 2.11 — no headings (flat doc) → empty heading hierarchy, not an error.
def test_md_no_headings() -> None:
    raw = b"just a paragraph\n\nanother paragraph\n"
    pd = _parser().parse(_ref(raw), raw)
    assert pd.is_complete is True
    assert len(pd.elements) == 2
    assert all(e.kind == "text" for e in pd.elements)
    assert all(e.metadata.heading_path == [] for e in pd.elements)
    assert all(e.metadata.section is None for e in pd.elements)
    assert all(e.metadata.heading_level is None for e in pd.elements)
    assert all(e.metadata.parent_id is None for e in pd.elements)
    assert pd.toc is None


# 2.12 — frontmatter only → metadata captured, zero body elements.
def test_md_frontmatter_only() -> None:
    raw = b"---\ntitle: Hello\ntags: [a, b]\n---\n"
    pd = _parser().parse(_ref(raw), raw)
    assert pd.is_complete is True
    assert pd.metadata == {"title": "Hello", "tags": ["a", "b"]}
    assert pd.elements == []
    assert pd.toc is None


def test_md_frontmatter_disabled_not_captured() -> None:
    raw = b"---\ntitle: Hello\ntags: [a, b]\n---\n"
    pd = MarkdownParser(MarkdownParserConfig(frontmatter=False)).parse(_ref(raw), raw)
    assert pd.is_complete is True
    # frontmatter is not captured when disabled; the body still parses as normal markdown.
    assert pd.metadata == {}
    assert len(pd.elements) >= 1


# 2.13 — code blocks / inline code preserved verbatim.
def test_md_code_blocks() -> None:
    raw = b"```python\nprint(1)\n```\n\n    indented code\n\nUse `code` here.\n"
    pd = _parser().parse(_ref(raw), raw)
    code_els = [e for e in pd.elements if e.kind == "code"]
    assert len(code_els) == 2
    assert code_els[0].text == "print(1)\n"
    assert code_els[0].metadata.extra.get("language") == "python"
    assert code_els[1].text == "indented code\n"
    assert code_els[1].metadata.extra.get("language") is None
    text_els = [e for e in pd.elements if e.kind == "text"]
    assert any("`code`" in e.text for e in text_els)


# 2.14 — unicode / emoji / CJK preserved exactly; BOM stripped.
def test_parser_unicode_emoji() -> None:
    raw = "# T́itle ✨ 😀\n\nPara with CJK 中文 and emoji 🚀\n".encode()
    pd = _parser().parse(_ref(raw), raw)
    assert pd.elements[0].kind == "heading"
    assert pd.elements[0].text == "T́itle ✨ 😀"
    assert pd.elements[1].kind == "text"
    assert pd.elements[1].text == "Para with CJK 中文 and emoji 🚀"


def test_parser_strips_bom() -> None:
    raw = b"\xef\xbb\xbf# H\n\nbody\n"
    pd = _parser().parse(_ref(raw), raw)
    # BOM stripped → the leading `#` is at column 0, so this is a heading, not a paragraph.
    assert pd.elements[0].kind == "heading"
    assert pd.elements[0].text == "H"
    assert pd.elements[1].kind == "text"
    assert pd.elements[1].text == "body"


# 2.15 — determinism: same input + same parser_version → identical elements + order.
def test_parser_deterministic() -> None:
    raw = (
        b"---\ntitle: Doc\n---\n\n"
        b"# Title\n\n"
        b"Intro paragraph.\n\n"
        b"## Section\n\n"
        b"Some text.\n\n"
        b"```python\nprint(1)\n```\n\n"
        b"- item one\n- item two\n\n"
        b"| a | b |\n|---|---|\n| 1 | 2 |\n"
    )
    parser = _parser()
    a = parser.parse(_ref(raw), raw)
    b = parser.parse(_ref(raw), raw)
    assert to_json(a, ParsedDocument) == to_json(b, ParsedDocument)
    assert [(e.element_id, e.kind) for e in a.elements] == [
        (e.element_id, e.kind) for e in b.elements
    ]
    # sequential element ids
    assert [e.element_id for e in a.elements] == [f"e{i}" for i in range(len(a.elements))]
    # heading hierarchy: the paragraph under "## Section" carries the full path + the heading's id.
    section_heading = next(e for e in a.elements if e.kind == "heading" and e.text == "Section")
    para = next(e for e in a.elements if e.kind == "text" and e.text == "Some text.")
    assert para.metadata.parent_id == section_heading.element_id
    assert para.metadata.heading_path == ["Title", "Section"]
    assert para.metadata.section == "Section"
    # frontmatter captured into metadata
    assert a.metadata == {"title": "Doc"}
    assert a.toc is not None and a.toc[0]["text"] == "Title"
