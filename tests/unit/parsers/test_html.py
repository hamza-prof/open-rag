"""Unit tests for ``HTMLParser`` (M5c; edges 2.1/2.4/2.5/2.14/2.15)."""

from __future__ import annotations

import pytest

pytest.importorskip("trafilatura", reason="HTMLParser needs the [parsers] extra")
pytest.importorskip("bs4", reason="HTMLParser needs the [parsers] extra")

from open_rag.config.models import HtmlParserConfig  # noqa: E402
from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError  # noqa: E402
from open_rag.parsers.html import HTMLParser  # noqa: E402

_DOC = b"""<html><head><title>Page Title</title>
<meta name="author" content="Jane Doe"></head>
<body>
<nav><a href="/">Home</a> <a href="/x">Nav junk</a></nav>
<div id="content">
<h1>Main Title</h1><p>First para.</p>
<h2>Sub</h2><p>Second para.</p>
<ul><li>item one</li><li>item two</li></ul>
<pre>code line\nwith  spaces</pre>
<table><caption>Tbl</caption><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table>
</div>
<footer>Footer junk</footer>
</body></html>"""


def _ref() -> DocumentRef:
    return DocumentRef(
        doc_id="d1", path="/d.html", size=0, mtime=0.0, ctime=0.0, content_hash="rawhash"
    )


def _parser(boilerplate: bool = False) -> HTMLParser:
    return HTMLParser(HtmlParserConfig(include_boilerplate=boilerplate))


def test_structure_kinds_and_order() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert [e.kind for e in pd.elements] == [
        "heading",
        "text",
        "heading",
        "text",
        "list",
        "code",
        "table",
    ]


def test_heading_stack_semantics() -> None:
    pd = _parser().parse(_ref(), _DOC)
    h1, t1, h2, t2 = pd.elements[0], pd.elements[1], pd.elements[2], pd.elements[3]
    assert h1.text == "Main Title" and h1.level == 1
    assert h1.metadata.heading_path == ["Main Title"]
    assert t1.metadata.section == "Main Title"
    assert t1.metadata.parent_id == h1.element_id
    assert h2.metadata.heading_path == ["Main Title", "Sub"]
    assert t2.metadata.section == "Sub"
    assert t2.metadata.heading_path == ["Main Title", "Sub"]


def test_toc_has_one_entry_per_heading() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert pd.toc == [{"level": 1, "text": "Main Title"}, {"level": 2, "text": "Sub"}]


def test_list_and_code_elements() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert pd.elements[4].text == "item one\nitem two"
    assert pd.elements[5].text == "code line\nwith  spaces"  # <pre> verbatim


def test_table_element_with_caption() -> None:
    pd = _parser().parse(_ref(), _DOC)
    tbl = pd.elements[6].table
    assert tbl is not None
    assert tbl.rows == [["x", "y"], ["1", "2"]]
    assert tbl.caption == "Tbl"


def test_boilerplate_pruned_by_default() -> None:
    pd = _parser().parse(_ref(), _DOC)
    texts = " ".join(e.text for e in pd.elements)
    assert "Nav junk" not in texts and "Footer junk" not in texts


def test_boilerplate_kept_when_configured() -> None:
    pd = _parser(boilerplate=True).parse(_ref(), _DOC)
    texts = " ".join(e.text for e in pd.elements)
    assert "Nav junk" in texts and "Footer junk" in texts


def test_trafilatura_metadata_captured() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert pd.metadata.get("author") == "Jane Doe"
    assert pd.metadata.get("title")  # non-empty (from <title> or <h1>)


def test_main_article_root_preferred() -> None:
    html = b"""<html><body><article><p>in article</p></article>
    <p>outside article</p></body></html>"""
    pd = _parser().parse(_ref(), html)
    texts = [e.text for e in pd.elements]
    assert "in article" in texts and "outside article" not in texts


def test_header_wrapped_heading_survives_pruning() -> None:
    # <header> wrapping the article's <h1> is a common real-world pattern:
    # pruning must not delete the document's main heading (review finding #1).
    html = b"""<html><body><article>
    <header><h1>Real Title</h1><p>byline</p></header>
    <p>body text</p></article></body></html>"""
    pd = _parser().parse(_ref(), html)
    headings = [e.text for e in pd.elements if e.kind == "heading"]
    assert headings == ["Real Title"]
    assert pd.toc == [{"level": 1, "text": "Real Title"}]
    assert "body text" in " ".join(e.text for e in pd.elements)


def test_boilerplate_without_headings_still_pruned() -> None:
    html = b"<html><body><header><p>nav junk</p></header><p>body text</p></body></html>"
    pd = _parser().parse(_ref(), html)
    texts = " ".join(e.text for e in pd.elements)
    assert "nav junk" not in texts and "body text" in texts


def test_deeply_nested_html_raises_typed_error() -> None:
    # 4000 nested <div>s blow the interpreter recursion limit in _walk; the
    # error must be typed, not an escaping RecursionError (review finding #2).
    depth = 4000
    html = (
        "<html><body>" + "<div>" * depth + "<p>deep</p>" + "</div>" * depth + "</body></html>"
    ).encode()
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), html)


def test_empty_html_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"<html><body></body></html>")
    assert pd.is_complete is True
    assert pd.elements == []


def test_whitespace_only_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"   \n\t ")
    assert pd.is_complete is True
    assert pd.elements == []


def test_binary_blob_raises_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), b"<html>\x00\x01\x02</html>")


def test_non_utf8_html_decoded() -> None:
    raw = "<html><body><p>café résumé</p></body></html>".encode("latin-1")
    pd = _parser().parse(_ref(), raw)
    assert "café" in pd.elements[0].text


def test_unicode_emoji_cjk_preserved() -> None:
    raw = "<html><body><p>emoji 🎉 CJK 你好</p></body></html>".encode()
    pd = _parser().parse(_ref(), raw)
    assert pd.elements[0].text == "emoji 🎉 CJK 你好"


def test_parser_version_stable_and_stamped() -> None:
    parser = _parser()
    assert parser.parser_version.startswith("trafilatura:")
    assert parser.parser_version.endswith(":B=0")
    pd = parser.parse(_ref(), b"<p>hi</p>")
    assert pd.parser_version == parser.parser_version
    assert _parser(boilerplate=True).parser_version.endswith(":B=1")
