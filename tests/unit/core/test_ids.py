"""Deterministic id/hash helpers for the OpenRAG core.

Covers: text normalization (NFKC + whitespace collapse), content hashing, content-addressed
``doc_id`` (UUIDv5), ``chunk_id`` (doc-namespaced, section-baked, chunk_index-excluded) and
``pos_key``. Cross-ref edge-cases.md §4.12 (chunk_id cross-doc collision).
"""

from __future__ import annotations

import hashlib
import inspect
import uuid

import pytest

from open_rag.core import ids

# -- normalize_text -----------------------------------------------------------


def test_normalize_text_collapses_whitespace() -> None:
    assert ids.normalize_text("  a \t b\n  c ") == "a b c"


def test_normalize_text_nfkc() -> None:
    # U+FB01 LATIN SMALL LIGATURE FI -> "fi" under NFKC, applied BEFORE whitespace collapse.
    assert ids.normalize_text("ﬁ") == "fi"


def test_normalize_text_ideographic_space() -> None:
    # U+3000 is whitespace for str.split(); documented as accepted (CJK collapses to ASCII space).
    assert ids.normalize_text("a　b") == "a b"


def test_normalize_text_empty() -> None:
    assert ids.normalize_text("") == ""
    assert ids.normalize_text("   \t\n") == ""


# -- content_hash -------------------------------------------------------------


def test_content_hash_stable_across_whitespace() -> None:
    assert ids.content_hash("a b") == ids.content_hash("a  b")
    assert ids.content_hash("a b") == ids.content_hash("a\tb")
    assert ids.content_hash("a b") == ids.content_hash("  a   b  ")


def test_content_hash_empty_matches_sha256_of_empty_bytes() -> None:
    assert ids.content_hash("") == hashlib.sha256(b"").hexdigest()


def test_content_hash_cjk_emoji_deterministic() -> None:
    text = "日本語 😀 🇯🇵"
    h1 = ids.content_hash(text)
    h2 = ids.content_hash(text)
    assert h1 == h2
    # Hash is over UTF-8 of the *normalized* text.
    assert h1 == hashlib.sha256(ids.normalize_text(text).encode("utf-8")).hexdigest()


def test_content_hash_is_64_hex() -> None:
    assert len(ids.content_hash("x")) == 64
    assert all(c in "0123456789abcdef" for c in ids.content_hash("x"))


# -- doc_id_from_content ------------------------------------------------------


def test_doc_id_from_content_deterministic() -> None:
    h = "abc123"
    assert ids.doc_id_from_content(h) == ids.doc_id_from_content(h)
    assert ids.doc_id_from_content(h) != ids.doc_id_from_content("different")


def test_doc_id_from_content_is_uuid5() -> None:
    h = "abc123"
    expected = str(uuid.uuid5(ids.OPENRAG_NAMESPACE, h))
    assert ids.doc_id_from_content(h) == expected
    # UUIDv5 carries the version nibble (4) in position 14 -> "5" at index 14.
    got = ids.doc_id_from_content(h)
    assert got[14] == "5"
    assert len(got) == 36
    assert got.count("-") == 4


# -- chunk_id -----------------------------------------------------------------


def test_chunk_id_format() -> None:
    cid = ids.chunk_id("sv1", "doc1", "sec1", "abc")
    assert cid.startswith("sv1::doc1::")
    tail = cid.split("::", 2)[2]
    assert len(tail) == 16
    assert all(c in "0123456789abcdef" for c in tail)


def test_chunk_id_strategy_version_is_namespace() -> None:
    # A strategy_version bump creates a new id namespace (no silent drift).
    assert ids.chunk_id("sv1", "doc1", "sec1", "abc") != ids.chunk_id("sv2", "doc1", "sec1", "abc")


def test_chunk_id_includes_section() -> None:
    base = ("sv1", "doc1", "abc")
    a = ids.chunk_id("sv1", "doc1", "secA", "abc")
    b = ids.chunk_id("sv1", "doc1", "secB", "abc")
    assert a != b
    # None section must not collide with a literal section named "None".
    none_sec = ids.chunk_id("sv1", "doc1", None, "abc")
    assert none_sec != ids.chunk_id("sv1", "doc1", "None", "abc")
    _ = base  # silence unused


def test_chunk_id_namespaced_by_doc() -> None:
    # Edge 4.12: identical content under two docs -> different chunk_id (no cross-doc collision).
    h = "abc"
    a = ids.chunk_id("sv1", "docA", "sec1", h)
    b = ids.chunk_id("sv1", "docB", "sec1", h)
    assert a != b


def test_chunk_id_deterministic() -> None:
    a = ids.chunk_id("sv1", "doc1", "sec1", "abc")
    b = ids.chunk_id("sv1", "doc1", "sec1", "abc")
    assert a == b


def test_chunk_id_ignores_chunk_index() -> None:
    # chunk_index is metadata, NOT part of the id (reordering within a section is stable).
    params = inspect.signature(ids.chunk_id).parameters
    assert "chunk_index" not in params
    assert "section" in params


# -- pos_key ------------------------------------------------------------------


def test_pos_key_format() -> None:
    assert ids.pos_key("doc1", "sec1", 3) == "doc1::sec1::3"


def test_pos_key_none_section_is_empty_not_string_none() -> None:
    assert ids.pos_key("doc1", None, 0) == "doc1::::0"


def test_pos_key_deterministic() -> None:
    assert ids.pos_key("d", "s", 1) == ids.pos_key("d", "s", 1)


# -- combined determinism -----------------------------------------------------


@pytest.mark.parametrize(
    "fn",
    [
        lambda: ids.content_hash("hello world"),
        lambda: ids.chunk_id("sv1", "doc1", "sec", "abc"),
        lambda: ids.pos_key("doc1", "sec1", 5),
        lambda: ids.doc_id_from_content("abc"),
    ],
)
def test_ids_deterministic(fn: object) -> None:
    assert fn() == fn()  # type: ignore[operator]
