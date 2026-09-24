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
    # charset-normalizer 3.4.9 misdetects short latin-1 samples (cp1006/iso8859-10),
    # so a long sample that verifiably answers cp1250 is used instead; é/ç map
    # identically in cp1250 and latin-1, so assert on those (accepted ambiguity,
    # documented in _encoding.py — never assert on the detected encoding itself).
    raw = "café résumé élève être naïve façade côté déçu hôtel garçon".encode("latin-1")
    decoded = decode_bytes(raw, "/d.txt")
    assert "café" in decoded and "façade" in decoded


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
