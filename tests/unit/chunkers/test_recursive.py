"""Unit tests for ``RecursiveChunker`` (M7, the default strategy).

Token-measured (pinned tiktoken ``cl100k_base``), element-aware packing; oversized
runs split down the separator hierarchy (element boundary → ``". "`` → ``" "`` →
char) with ``overlap`` tokens carried between pieces of the same source run.
Cross-ref ``docs/phase-1/edge-cases.md`` §4: 4.5, 4.6, 4.7, 4.11 + element awareness.
"""

from __future__ import annotations

import string

from tests.unit.chunkers._builders import el, make_parsed

DEFAULTS = {"chunk_size": 64, "overlap": 8}


def make_chunker(**overrides: int | str) -> RecursiveChunker:  # noqa: F821
    from open_rag.chunkers.recursive import RecursiveChunker
    from open_rag.config.models import RecursiveChunkerConfig

    return RecursiveChunker(RecursiveChunkerConfig(**{**DEFAULTS, **overrides}))


def letters(n: int) -> str:
    """``n`` single-letter words — each exactly one cl100k token."""
    return " ".join(string.ascii_lowercase[i % 26] for i in range(n))


def sentences(n_sent: int, words_per: int) -> str:
    """``n_sent`` sentences, each ``words_per`` 1-token words + a trailing ``.``."""
    out = []
    for i in range(n_sent):
        words = [string.ascii_lowercase[(i * words_per + j) % 26] for j in range(words_per)]
        out.append(" ".join(words) + ".")
    return " ".join(out)


# ---------------------------------------------------------------------------
# Edge 4.5 — empty document → []; no empty chunks
# ---------------------------------------------------------------------------


def test_empty_doc_yields_empty_list() -> None:
    assert make_chunker().chunk(make_parsed()) == []


def test_whitespace_only_elements_skipped() -> None:
    first = el("  ")
    second = el("real text")
    parsed = make_parsed(first, second)
    chunks = make_chunker().chunk(parsed)
    assert len(chunks) == 1
    assert chunks[0].text == "real text"


# ---------------------------------------------------------------------------
# Edge 4.6 — single huge paragraph: split, no chunk over budget
# ---------------------------------------------------------------------------


def test_huge_paragraph_never_over_budget() -> None:
    big = " ".join(f"word{i}" for i in range(2000))  # ≫ 64 tokens
    parsed = make_parsed(el(big))
    chunks = make_chunker(chunk_size=64, overlap=8).chunk(parsed)
    assert len(chunks) > 1
    over = [c for c in chunks if c.token_count is None or c.token_count > 64]
    assert not over


def test_pieces_split_at_sentence_boundary_when_possible() -> None:
    # 6 sentences of ~21 tokens; budget 64 → ~3 sentences per piece
    big = sentences(9, 20)
    parsed = make_parsed(el(big))
    chunks = make_chunker(chunk_size=64, overlap=0).chunk(parsed)
    assert len(chunks) > 1
    for piece in chunks[:-1]:
        assert piece.text.endswith(".")  # never ends mid-sentence
        assert piece.token_count is not None and piece.token_count <= 64


# ---------------------------------------------------------------------------
# Edge 4.7 — unicode boundaries: no split mid-codepoint/emoji
# ---------------------------------------------------------------------------


def test_unicode_and_emoji_stay_whole() -> None:
    big = ("好东西 🎉✨ " * 120) + "tail"
    parsed = make_parsed(el(big))
    chunks = make_chunker(chunk_size=48, overlap=0).chunk(parsed)
    assert len(chunks) > 1
    for piece in chunks:
        assert "�" not in piece.text  # no replacement chars, ever
        assert piece.text.split()  # non-empty
    joined = " ".join(piece.text for piece in chunks)
    assert "好东西" in joined
    assert "🎉✨" in joined


# ---------------------------------------------------------------------------
# Edge 4.11 — stable chunk IDs + order across re-runs
# ---------------------------------------------------------------------------


def test_stable_ids_and_deterministic_roundtrip() -> None:
    from open_rag.core import Chunk

    first_el = el("alpha beta")
    second_el = el("x" * 500)
    parsed = make_parsed(first_el, second_el)
    one: list[Chunk] = make_chunker().chunk(parsed)
    two: list[Chunk] = make_chunker().chunk(parsed)
    assert [c.chunk_id for c in one] == [c.chunk_id for c in two]
    assert one == two


# ---------------------------------------------------------------------------
# Element awareness (user decision: all three chunkers)
# ---------------------------------------------------------------------------


def test_heading_is_hard_boundary() -> None:
    heading = el("Sec", kind="heading", heading_path=["Sec"], heading_level=1)
    before = el("before")
    after = el("after")
    parsed = make_parsed(before, heading, after)
    chunks = make_chunker().chunk(parsed)
    spanning = [c for c in chunks if "before" in c.text and "after" in c.text]
    assert not spanning
    assert chunks[-1].section == "Sec"
    assert chunks[-1].heading_path == ["Sec"]


def test_code_and_table_are_atomic() -> None:
    from open_rag.core import Element, ElementMetadata, TableData

    code = el("a = 1\nb = 2\n", kind="code")
    table = Element(
        element_id="e-t",
        kind="table",
        text="| a | b |",
        metadata=ElementMetadata(source="/d1.md"),
        table=TableData(rows=[["a", "b"]]),
    )
    lead = el("lead")
    mid = el("mid")
    end = el("end")
    parsed = make_parsed(lead, code, mid, table, end)
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    code_chunks = [c for c in chunks if c.content_type == "code"]
    table_chunks = [c for c in chunks if c.content_type == "table"]
    assert len(code_chunks) == 1
    assert len(table_chunks) == 1
    assert code_chunks[0].text == "a = 1\nb = 2\n"
    leaking = [c for c in table_chunks if "mid" in c.text]
    assert not leaking


# ---------------------------------------------------------------------------
# Overlap (within an oversized element's split only)
# ---------------------------------------------------------------------------


def test_overlap_carries_tail_between_pieces() -> None:
    big = letters(400)  # 1 token per word
    parsed = make_parsed(el(big))
    chunks = make_chunker(chunk_size=32, overlap=8).chunk(parsed)
    assert len(chunks) > 2
    w0 = chunks[0].text.split()
    w1 = chunks[1].text.split()
    assert w1[:8] == w0[-8:]


def test_single_oversize_word_char_split() -> None:
    # One spaceless "word" (emoji in the middle — a torn codepoint would show
    # as U+FFFD); the last-resort char splitter must stay lossless + in budget.
    word = "x" * 40 + "🙂" * 10 + "y" * 40
    parsed = make_parsed(el(word))
    chunks = make_chunker(chunk_size=8, overlap=0).chunk(parsed)
    assert len(chunks) > 1
    for piece in chunks:
        assert piece.token_count is not None and piece.token_count <= 8
        assert "�" not in piece.text
    assert "".join(piece.text for piece in chunks) == word


def test_no_overlap_across_distinct_elements() -> None:
    first = el("first element words")
    second = el("second element words")
    parsed = make_parsed(first, second)
    chunks = make_chunker(chunk_size=8, overlap=4).chunk(parsed)
    if len(chunks) > 1:
        assert chunks[1].text.startswith("second")
