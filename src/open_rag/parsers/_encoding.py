"""Shared text-decoding helper for the text-first parsers (M5c: TXT + HTML).

Best-effort decode via charset-normalizer: binary input raises
``CorruptDocumentError`` (edge 2.4) instead of decoding to garbage, a UTF-8/UTF-16
BOM is stripped (edge 2.5), and CJK/emoji/RTL text survives exactly (edge 2.14;
RTL-aware *extraction* stays deferred per edge-cases.md).

Detection is best-effort: latin-1-family bytes may decode as cp1250 (e.g. ``ï`` ->
``ď``) — an inherent ambiguity of encoding detection, accepted for Phase 1.

charset-normalizer lives in the optional ``[parsers]`` extra; the import is lazy
(same rule as ``parsers/pdf.py``). This module is stdlib-light: importing it must
work in the docling-free skeleton install (``.[dev]`` without ``[parsers]``).
"""

from __future__ import annotations

from open_rag.parsers.errors import CorruptDocumentError

__all__ = ["decode_bytes"]

_MISSING = (
    "text decoding requires charset-normalizer — install with: pip install 'open-rag[parsers]'"
)

# A NUL byte never occurs in real text but is ubiquitous in binaries; a single one
# fails fast before paying the (comparatively expensive) detection pass.
_MAX_NUL_BYTES = 0


def _has_utf16_32_bom(raw: bytes) -> bool:
    return raw[:2] in (b"\xff\xfe", b"\xfe\xff") or raw[:4] in (
        b"\x00\x00\xfe\xff",
        b"\xff\xfe\x00\x00",
    )


def decode_bytes(raw: bytes, path: str) -> str:
    """Best-effort decode ``raw`` into text; binary input raises instead of mojibake.

    Empty input decodes to ``""`` — an empty text document is *valid* (markdown 2.1
    rule), not an error.
    """
    if not raw:
        return ""
    # A UTF-16/32 BOM marks NUL-bearing *text* (edge 2.5): those encodings store
    # most characters with 0x00 bytes, so the NUL guard would refuse them. BOM-prefixed
    # input skips the sniff and goes straight to detection.
    if not _has_utf16_32_bom(raw) and raw.count(0) > _MAX_NUL_BYTES:
        raise CorruptDocumentError(f"{path}: binary data, not text")
    try:
        from charset_normalizer import from_bytes
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(_MISSING) from exc
    match = from_bytes(raw).best()
    if match is None:
        raise CorruptDocumentError(f"{path}: no confident encoding detected (binary data?)")
    # str(match) is the decoded string; output(encoding) would re-encode to bytes.
    return str(match).lstrip("﻿")
