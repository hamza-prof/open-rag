"""Unit tests for ``FixedChunker`` (M7) — token-windowed, element-aware packing.

Cross-ref ``docs/phase-1/edge-cases.md`` §4: 4.4, 4.5, 4.6, 4.11, plus the
element-awareness rules (heading boundary / code / table atomicity — user decision
2026-09-27: element-aware in all three chunkers).
"""

from __future__ import annotations

import string

from tests.unit.chunkers._builders import el, make_parsed

DEFAULTS = {"chunk_size": 64, "overlap": 0}


def make_chunker(**overrides: int) -> "FixedChunker":  # noqa: F821
    from open_rag.chunkers.fixed import FixedChunker
    from open_rag.config.models import FixedChunkerConfig

    return FixedChunker(FixedChunkerConfig(**{**DEFAULTS, **overrides}))


def letters(n: int) -> str:
    """``n`` single-letter words — each exactly one cl100k token."""
    return " ".join(string.ascii_lowercase[i % 26] for i in range(n))


# ---------------------------------------------------------------------------
# Edge 4.4 — doc smaller than chunk_size → single chunk, no padding error
# ---------------------------------------------------------------------------


def test_doc_smaller_than_size_single_chunk() -> None:
    first = el("one two three")
    second = el("four five")
    parsed = make_parsed(first, second)
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    assert len(chunks) == 1
    assert "one two three" in chunks[0].text
    assert "four five" in chunks[0].text


# ---------------------------------------------------------------------------
# Edge 4.5 — empty document → []; no empty chunks ever emitted
# ---------------------------------------------------------------------------


def test_empty_doc_yields_empty_list() -> None:
    assert make_chunker().chunk(make_parsed()) == []


def test_whitespace_only_elements_skipped() -> None:
    parsed = make_parsed(el("   "), el("\t\n"), el("real text"))
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    assert len(chunks) == 1
    assert chunks[0].text == "real text"


# ---------------------------------------------------------------------------
# Edge 4.6 — single huge paragraph: split, no chunk over budget
# ---------------------------------------------------------------------------


def test_huge_paragraph_never_over_budget() -> None:
    big = " ".join(f"word{i}" for i in range(2000))  # ≫ 64 tokens
    parsed = make_parsed(el(big))
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    assert len(chunks) > 1
    over = [c for c in chunks if c.token_count is None or c.token_count > 64]
    assert not over


# ---------------------------------------------------------------------------
# Edge 4.11 — stable chunk IDs + order across re-runs (the reproducibility gate)
# ---------------------------------------------------------------------------


def test_stable_ids_across_reruns() -> None:
    parsed = make_parsed(el("alpha beta"), el("gamma delta"), el("epsilon zeta"))
    first = [(c.chunk_id, c.pos_key) for c in make_chunker().chunk(parsed)]
    second = [(c.chunk_id, c.pos_key) for c in make_chunker().chunk(parsed)]
    assert first == second


def test_deterministic_full_roundtrip() -> None:
    from open_rag.core import Chunk

    parsed = make_parsed(el("alpha beta"), el("x" * 500))
    one: list[Chunk] = make_chunker().chunk(parsed)
    two: list[Chunk] = make_chunker().chunk(parsed)
    assert one == two


# ---------------------------------------------------------------------------
# Element awareness (user decision: all three chunkers)
# ---------------------------------------------------------------------------


def test_heading_is_hard_boundary() -> None:
    heading = el("The Section", kind="heading", heading_path=["The Section"], heading_level=2)
    parsed = make_parsed(el("before text"), heading, el("after text"))
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    # 4.8: no chunk contains text from both sides of the heading
    spanning = [c for c in chunks if "before text" in c.text and "after text" in c.text]
    assert not spanning
    # the heading's text starts the new section's chunk; `section` = heading text
    tail = chunks[-1]
    assert tail.section == "The Section"
    assert tail.text.startswith("The Section")
    assert tail.heading_path == ["The Section"]


def test_code_block_is_atomic_unit() -> None:  # edge 4.9 (intact when it fits)
    parsed = make_parsed(el("intro text"), el("x = 1\ny = 2\n", kind="code"), el("outro text"))
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    code_chunks = [c for c in chunks if c.content_type == "code"]
    assert len(code_chunks) == 1
    assert code_chunks[0].text == "x = 1\ny = 2\n"


def test_table_is_atomic_unit() -> None:  # edge 4.10
    from open_rag.core import Element, ElementMetadata, TableData

    table = Element(
        element_id="e-t",
        kind="table",
        text="| a | b |\n| 1 | 2 |",
        metadata=ElementMetadata(source="/d1.md"),
        table=TableData(rows=[["a", "b"], ["1", "2"]]),
    )
    parsed = make_parsed(el("intro"), table)
    chunks = make_chunker(chunk_size=64).chunk(parsed)
    table_chunks = [c for c in chunks if c.content_type == "table"]
    assert len(table_chunks) == 1
    leaking = [c for c in table_chunks if "intro" in c.text]
    assert not leaking


# ---------------------------------------------------------------------------
# Chunk stamping conventions (FakeChunker precedent, plan §stamping)
# ---------------------------------------------------------------------------


def test_chunks_carry_provenance_and_ids() -> None:
    from open_rag.core.ids import chunk_id, content_hash, pos_key

    heading = el("Sec", kind="heading", heading_path=["Sec"], heading_level=1)
    body = el("body words")
    parsed = make_parsed(heading, body)
    chunks = make_chunker().chunk(parsed)

    assert len(chunks) == 1  # heading + its body pack together under one section
    c = chunks[0]
    h = content_hash(c.text)
    assert c.chunk_id == chunk_id(c.strategy_version, "d1", c.section, h)
    assert c.pos_key == pos_key("d1", c.section, c.chunk_index)
    assert c.strategy == "fixed"
    assert c.strategy_version == "fixed:0.1"
    assert c.chunker_version == "fixed:0.1"
    assert c.doc_id == "d1"
    assert c.source == "/d1.md"
    assert c.parser_version == "p:0.1"
    assert c.token_count is not None and c.token_count > 0


def test_chunk_index_contiguous_zero_based() -> None:
    heading = el("Sec", kind="heading", heading_path=["Sec"], heading_level=1)
    parsed = make_parsed(el("a one"), heading, el("b two"), el("c three"))
    chunks = make_chunker(chunk_size=8).chunk(parsed)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


# ---------------------------------------------------------------------------
# Overlap (within an oversized element's split only)
# ---------------------------------------------------------------------------


def test_overlap_applies_to_oversize_split_pieces() -> None:
    parsed = make_parsed(el(letters(400)))  # 1 token per letter-word
    chunks = make_chunker(chunk_size=32, overlap=8).chunk(parsed)
    assert len(chunks) > 2
    w0 = chunks[0].text.split()
    w1 = chunks[1].text.split()
    assert w1[:8] == w0[-8:]  # consecutive pieces carry the overlap tail
    over = [c for c in chunks if c.token_count is not None and c.token_count > 32]
    assert not over


def test_no_overlap_across_distinct_elements() -> None:
    parsed = make_parsed(el("first element words"), el("second element words"))
    chunks = make_chunker(chunk_size=8, overlap=4).chunk(parsed)
    if len(chunks) > 1:
        # distinct elements never bleed into each other via overlap
        assert chunks[1].text.startswith("second")