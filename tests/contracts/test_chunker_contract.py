"""Chunker contract suite (M3). Every chunker plugin must pass ``ChunkerContract``."""

from __future__ import annotations

import pytest

from open_rag.core import Element, ElementMetadata, ParsedDocument


class ChunkerContract:
    """Shared assertions for any ``BaseChunker``. Subclass + override ``chunker`` to run it."""

    @pytest.fixture
    def chunker(self):  # noqa: ANN202
        raise NotImplementedError

    @pytest.fixture
    def parsed(self):
        return ParsedDocument(
            doc_id="d1",
            source="/d1.txt",
            parser_version="p:0.1",
            content_hash="abc",
            elements=[
                Element(
                    element_id="e0",
                    kind="text",
                    text="first chunk",
                    metadata=ElementMetadata(source="/d1.txt"),
                ),
                Element(
                    element_id="e1",
                    kind="text",
                    text="second chunk",
                    metadata=ElementMetadata(source="/d1.txt"),
                ),
            ],
            is_complete=True,
        )

    def test_empty_parsed_yields_no_chunks(self, chunker):
        empty = ParsedDocument(
            doc_id="d", source="/d", parser_version="p", content_hash="x", is_complete=True
        )
        assert chunker.chunk(empty) == []

    def test_chunks_have_required_fields(self, chunker, parsed):
        chunks = chunker.chunk(parsed)
        assert chunks, "expected at least one chunk"
        for c in chunks:
            assert c.chunk_id
            assert c.pos_key
            assert c.content_hash
            assert c.strategy
            assert c.strategy_version

    def test_chunk_index_contiguous_zero_based(self, chunker, parsed):
        chunks = chunker.chunk(parsed)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_never_emits_empty_text(self, chunker, parsed):
        for c in chunker.chunk(parsed):
            assert c.text, "chunk text must be non-empty"

    def test_deterministic_chunk_id_order(self, chunker, parsed):
        a = [c.chunk_id for c in chunker.chunk(parsed)]
        b = [c.chunk_id for c in chunker.chunk(parsed)]
        assert a == b


@pytest.mark.contract
class TestFakeChunkerContract(ChunkerContract):
    @pytest.fixture
    def chunker(self):
        from tests.contracts.fakes import FakeChunker, FakeChunkerConfig

        return FakeChunker(FakeChunkerConfig())
