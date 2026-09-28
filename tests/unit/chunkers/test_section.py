"""Unit tests for ``SectionChunker`` (M7) — heading-scoped, no crossing.

Cross-ref ``docs/phase-1/edge-cases.md`` §4: 4.8 (no heading crossing),
4.9 (code intact), 4.10 (tables as units), 4.4, 4.5, 4.11.
"""

from __future__ import annotations

import string

from tests.unit.chunkers._builders import el, make_parsed


def make_chunker(**overrides: int) -> "SectionChunker":  # noqa: F821
    from open_rag.chunkers.section import SectionChunker
    from open_rag.config.models import SectionChunkerConfig

    return SectionChunker(SectionChunkerConfig(**{"max_chunk_size": 64, **overrides}))


def letters(n: int) -> str:
    return " ".join(string.ascii_lowercase[i % 26] for i in range(n))


def heading(text: str, level: int = 1) -> "Element":  # noqa: F821
    return el(text, kind="heading", heading_path=[text], heading_level=level)


# ---------------------------------------------------------------------------
# Edge 4.8 — a chunk never crosses a heading boundary
# ---------------------------------------------------------------------------


def test_no_chunk_crosses_heading() -> None:
    h1 = heading("Alpha")
    h2 = heading("Beta")
    parsed = make_parsed(h1, el("alpha body"), h2, el("beta body"))
    chunks = make_chunker().chunk(parsed)
    assert len(chunks) == 2
    spanning = [c for c in chunks if "alpha body" in c.text and "beta body" in c.text]
    assert not spanning
    assert chunks[0].section == "Alpha"
    assert chunks[1].section == "Beta"


def test_same_text_under_two_sections_gets_distinct_ids() -> None:
    same = "identical words"
    h1 = heading("One")
    h2 = heading("Two")
    parsed = make_parsed(h1, el(same), h2, el(same))
    chunks = make_chunker().chunk(parsed)
    assert len(chunks) == 2
    assert chunks[0].chunk_id != chunks[1].chunk_id  # section is baked into the id
    assert chunks[0].section == "One"
    assert chunks[1].section == "Two"


# ---------------------------------------------------------------------------
# Edge 4.9 — code blocks intact; oversize code splits at line boundaries only
# ---------------------------------------------------------------------------


def test_code_block_intact_when_it_fits() -> None:
    code = el("x = 1\ny = 2\nz = 3\n", kind="code")
    parsed = make_parsed(heading("Sec"), code)
    chunks = make_chunker().chunk(parsed)
    assert len(chunks) == 1
    assert chunks[0].content_type == "code"
    assert chunks[0].text == "x = 1\ny = 2\nz = 3\n"


def test_oversize_code_splits_at_line_boundaries() -> None:
    lines = "\n".join(f"x{i} = {i}" for i in range(200))  # ≫ 64 tokens
    parsed = make_parsed(heading("Sec"), el(lines, kind="code"))
    chunks = make_chunker().chunk(parsed)
    assert len(chunks) > 1
    original_lines = set(lines.split("\n"))
    for piece in chunks:
        # every line in every piece is a whole original line (never cut mid-line)
        for line in piece.text.split("\n"):
            if line.strip():
                assert line in original_lines


# ---------------------------------------------------------------------------
# Edge 4.10 — tables are units, never mixed with surrounding text
# ---------------------------------------------------------------------------


def test_table_is_unit() -> None:
    from open_rag.core import Element, ElementMetadata, TableData

    table = Element(
        element_id="e-t",
        kind="table",
        text="| a | b |\n| 1 | 2 |",
        metadata=ElementMetadata(source="/d1.md", section="Sec"),
        table=TableData(rows=[["a", "b"], ["1", "2"]]),
    )
    parsed = make_parsed(heading("Sec"), el("before table"), table, el("after table"))
    chunks = make_chunker().chunk(parsed)
    table_chunks = [c for c in chunks if c.content_type == "table"]
    assert len(table_chunks) == 1
    assert "| a | b |" in table_chunks[0].text
    mixed = [c for c in table_chunks if "before" in c.text or "after" in c.text]
    assert not mixed


# ---------------------------------------------------------------------------
# Edge 4.4 — section smaller than max → one chunk; 4.5 — empty → []
# ---------------------------------------------------------------------------


def test_small_section_single_chunk() -> None:
    parsed = make_parsed(heading("Sec"), el("a"), el("b"))
    chunks = make_chunker(max_chunk_size=64).chunk(parsed)
    assert len(chunks) == 1
    assert chunks[0].section == "Sec"


def test_empty_doc_yields_empty_list() -> None:
    assert make_chunker().chunk(make_parsed()) == []


def test_no_headings_single_none_section() -> None:
    parsed = make_parsed(el("plain"), el("words"))
    chunks = make_chunker().chunk(parsed)
    assert len(chunks) == 1
    assert chunks[0].section is None


def test_oversize_section_splits_within() -> None:
    parsed = make_parsed(heading("Sec"), el(letters(400)))
    chunks = make_chunker(max_chunk_size=32).chunk(parsed)
    assert len(chunks) > 1
    assert all(c.section == "Sec" for c in chunks)
    over = [c for c in chunks if c.token_count is None or c.token_count > 32]
    assert not over


# ---------------------------------------------------------------------------
# Edge 4.11 — stable IDs; no overlap between consecutive chunks
# ---------------------------------------------------------------------------


def test_stable_ids_across_reruns() -> None:
    h = heading("Sec")
    parsed = make_parsed(h, el("a"), el("b"), el("c" * 300))
    first = [(c.chunk_id, c.pos_key) for c in make_chunker().chunk(parsed)]
    second = [(c.chunk_id, c.pos_key) for c in make_chunker().chunk(parsed)]
    assert first == second


def test_no_overlap_between_chunks() -> None:
    h = heading("Sec")
    parsed = make_parsed(h, el(letters(200)))
    chunks = make_chunker(max_chunk_size=32).chunk(parsed)
    assert len(chunks) > 1
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.text[:40] != prev.text[-40:]


def test_chunk_index_contiguous_and_provenance() -> None:
    h = heading("Sec")
    parsed = make_parsed(h, el("a"), el("b"))
    chunks = make_chunker().chunk(parsed)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.strategy == "section"
        assert c.strategy_version == "section:0.1"
        assert c.chunker_version == "section:0.1"
        assert c.doc_id == "d1"
        assert c.source == "/d1.md"
        assert c.parser_version == "p:0.1"
        assert c.heading_path == ["Sec"]