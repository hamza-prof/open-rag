"""Tests for the shared text-decode helper (M5c, edges 2.4/2.5/2.14)."""

from __future__ import annotations

import pytest

pytest.importorskip("charset_normalizer", reason="decode_bytes needs the [parsers] extra")

from open_rag.parsers._encoding import decode_bytes  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError  # noqa: E402


def test_empty_bytes_decode_to_empty_string() -> None:
    assert decode_bytes(b"", "/d.txt") == ""


def test_ascii_passthrough() -> None:
    assert decode_bytes(b"hello world", "/d.txt") == "hello world"


def test_utf8_cjk_preserved_exactly() -> None:
    raw = "你好世界，这是一个测试。🎉".encode()
    assert decode_bytes(raw, "/d.txt") == "你好世界，这是一个测试。🎉"


def test_utf8_bom_stripped() -> None:
    assert decode_bytes("hello".encode("utf-8-sig"), "/d.txt") == "hello"


def test_utf16_detected_and_bom_consumed() -> None:
    raw = "Hello wörld".encode("utf-16")  # little-endian with BOM
    assert decode_bytes(raw, "/d.txt") == "Hello wörld"


def test_latin1_family_detected() -> None:
    # Realistic length: a short phrase falls below charset-normalizer's coherence
    # threshold and can match an unrelated encoding (cp1006) — inherent ambiguity,
    # accepted. At sentence length it answers cp1250/cp1252/latin-1, and the 'é'
    # code point (0xE9) maps identically in all of them, so assert on it rather than
    # on the exact detected encoding.
    raw = (
        "This is a longer café résumé text about planning and scheduling the weekly meetings."
    ).encode("latin-1")
    decoded = decode_bytes(raw, "/d.txt")
    assert "café" in decoded and "résumé" in decoded


def test_rtl_text_preserved() -> None:
    raw = "مرحبا بالعالم".encode()
    assert decode_bytes(raw, "/d.txt") == "مرحبا بالعالم"


def test_nul_byte_blob_raises_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        decode_bytes(b"text\x00with\x00nuls", "/d.txt")


def test_binary_blob_raises_corrupt() -> None:
    # No NULs, but no confident charset either -> still refused, never mojibake.
    with pytest.raises(CorruptDocumentError):
        decode_bytes(bytes([1, 2, 3, 4, 5, 6, 7, 14, 15, 20, 127, 129]) * 8, "/d.txt")
