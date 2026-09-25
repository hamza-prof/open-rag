"""Unit tests for ``DocxParser`` (M5c; edges 2.4/2.14/2.15 + synthetic pages)."""

from __future__ import annotations

import io
import zipfile
from io import BytesIO
from typing import TYPE_CHECKING

import pytest

docx = pytest.importorskip("docx", reason="DocxParser needs the [parsers] extra")  # noqa: F841
from docx import Document  # noqa: E402
from docx.enum.text import WD_BREAK  # noqa: E402

from open_rag.config.models import DocxParserConfig  # noqa: E402
from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.docx import DocxParser  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError, EmptyDocumentError  # noqa: E402

if TYPE_CHECKING:
    pass


def _ref() -> DocumentRef:
    return DocumentRef(
        doc_id="d1", path="/d.docx", size=0, mtime=0.0, ctime=0.0, content_hash="rawhash"
    )


def _parser(tables: bool = True) -> DocxParser:
    return DocxParser(DocxParserConfig(include_tables=tables))


def _doc_bytes(build) -> bytes:
    document = Document()
    build(document)
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


def _rich_doc(document: Document) -> None:
    document.add_heading("Title Heading", level=1)
    document.add_paragraph("Body para.")
    document.add_heading("Sub", level=2)
    document.add_paragraph("Second para.")
    table = document.add_table(rows=2, cols=2)
    for row, cells in enumerate((("a", "b"), ("c", "d"))):
        for col, text in enumerate(cells):
            table.cell(row, col).text = text
    document.add_paragraph("After break.")


def test_structure_kinds_and_order() -> None:
    pd = _parser().parse(_ref(), _doc_bytes(_rich_doc))
    assert [e.kind for e in pd.elements] == ["heading", "text", "heading", "text", "table", "text"]


def test_heading_stack_semantics() -> None:
    pd = _parser().parse(_ref(), _doc_bytes(_rich_doc))
    h1, t1, h2, t2 = pd.elements[0], pd.elements[1], pd.elements[2], pd.elements[3]
    assert h1.level == 1 and h1.metadata.heading_path == ["Title Heading"]
    assert t1.metadata.section == "Title Heading"
    assert t1.metadata.parent_id == h1.element_id
    assert h2.metadata.heading_path == ["Title Heading", "Sub"]
    assert t2.metadata.section == "Sub"


def test_table_rows_extracted() -> None:
    pd = _parser().parse(_ref(), _doc_bytes(_rich_doc))
    assert pd.elements[4].table is not None
    assert pd.elements[4].table.rows == [["a", "b"], ["c", "d"]]


def test_tables_skipped_when_configured() -> None:
    pd = _parser(tables=False).parse(_ref(), _doc_bytes(_rich_doc))
    assert all(e.kind != "table" for e in pd.elements)


def test_synthetic_page_numbers_at_explicit_breaks() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("Before.")
        p = document.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)  # explicit page break paragraph
        document.add_paragraph("After.")

    pd = _parser().parse(_ref(), _doc_bytes(build))
    assert [e.metadata.page_number for e in pd.elements] == [1, 2]
    assert pd.metadata["num_pages"] == 2


def test_empty_break_paragraph_not_emitted() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("Before.")
        document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        document.add_paragraph("After.")

    pd = _parser().parse(_ref(), _doc_bytes(build))
    assert [e.text for e in pd.elements] == ["Before.", "After."]


def test_garbage_bytes_raise_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), b"not a docx at all")


def test_zip_but_not_docx_raises_corrupt() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("not-docx.txt", "hello")
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), buf.getvalue())


def test_contentless_docx_raises_empty() -> None:
    with pytest.raises(EmptyDocumentError):
        _parser().parse(_ref(), _doc_bytes(lambda document: None))


def test_unicode_emoji_cjk_preserved() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("emoji 🎉 CJK 你好 RTL مرحبا")

    pd = _parser().parse(_ref(), _doc_bytes(build))
    assert pd.elements[0].text == "emoji 🎉 CJK 你好 RTL مرحبا"


def test_parser_version_stable_and_stamped() -> None:
    parser = _parser()
    assert parser.parser_version.startswith("python-docx:")
    assert parser.parser_version.endswith(":T=1")
    pd = parser.parse(_ref(), _doc_bytes(_rich_doc))
    assert pd.parser_version == parser.parser_version
    assert _parser(tables=False).parser_version.endswith(":T=0")
