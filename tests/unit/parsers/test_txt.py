"""Unit tests for ``TxtParser`` (M5c; edges 2.1/2.4/2.5/2.14/2.15)."""

from __future__ import annotations

import pytest

pytest.importorskip("charset_normalizer", reason="TxtParser needs the [parsers] extra")

from open_rag.config.models import TxtParserConfig  # noqa: E402
from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError  # noqa: E402
from open_rag.parsers.txt import TxtParser  # noqa: E402


def _ref() -> DocumentRef:
    return DocumentRef(
        doc_id="d1", path="/d.txt", size=0, mtime=0.0, ctime=0.0, content_hash="rawhash"
    )


def _parser() -> TxtParser:
    return TxtParser(TxtParserConfig())


def test_paragraph_splitting_and_line_numbers() -> None:
    text = "p1 line1\np1 line2\n\np2\n\n\np3"
    pd = _parser().parse(_ref(), text.encode())
    assert [e.kind for e in pd.elements] == ["text", "text", "text"]
    assert pd.elements[0].text == "p1 line1\np1 line2"
    assert (pd.elements[0].metadata.line_start, pd.elements[0].metadata.line_end) == (1, 2)
    assert (pd.elements[1].metadata.line_start, pd.elements[1].metadata.line_end) == (4, 4)
    assert (pd.elements[2].metadata.line_start, pd.elements[2].metadata.line_end) == (7, 7)
    assert all(e.metadata.section is None for e in pd.elements)
    assert all(e.metadata.source == "/d.txt" for e in pd.elements)


def test_crlf_normalized() -> None:
    pd = _parser().parse(_ref(), b"a\r\nb\r\n\r\nc")
    assert [e.text for e in pd.elements] == ["a\nb", "c"]


def test_empty_input_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"")
    assert pd.is_complete is True
    assert pd.elements == []


def test_whitespace_only_input_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"  \n\n \t\n")
    assert pd.is_complete is True
    assert pd.elements == []


def test_single_paragraph_no_trailing_newline() -> None:
    pd = _parser().parse(_ref(), b"only line")
    assert len(pd.elements) == 1
    assert (pd.elements[0].metadata.line_start, pd.elements[0].metadata.line_end) == (1, 1)


def test_binary_blob_raises_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), b"txt\x00\x01\x02binary")


def test_non_utf8_encodings_round_trip() -> None:
    # latin-1 at a realistic length (see test_encoding.py: a short phrase falls
    # below charset-normalizer's coherence threshold); 'é' (0xE9) is identical
    # across the latin-1-family codecs it can answer at this length.
    pd = _parser().parse(
        _ref(),
        "This is a longer café résumé text about planning and scheduling the weekly "
        "meetings.".encode("latin-1"),
    )
    assert "café" in pd.elements[0].text
    # UTF-16 with BOM:
    pd16 = _parser().parse(_ref(), "Hello wörld".encode("utf-16"))
    assert pd16.elements[0].text == "Hello wörld"


def test_unicode_emoji_cjk_rtl_preserved() -> None:
    text = "emoji 🎉 and CJK 你好 and RTL مرحبا"
    pd = _parser().parse(_ref(), text.encode())
    assert pd.elements[0].text == text


def test_utf8_bom_stripped() -> None:
    pd = _parser().parse(_ref(), "hello".encode("utf-8-sig"))
    assert pd.elements[0].text == "hello"


def test_parser_version_stable_and_stamped() -> None:
    parser = _parser()
    assert parser.parser_version.startswith("charset-normalizer:")
    pd = parser.parse(_ref(), b"hello")
    assert pd.parser_version == parser.parser_version
    assert ":para" in parser.parser_version
