"""``SectionChunker`` against the shared ``ChunkerContract`` (M7)."""

from __future__ import annotations

import pytest

from open_rag.chunkers.section import SectionChunker
from open_rag.config.models import SectionChunkerConfig
from tests.contracts.test_chunker_contract import ChunkerContract


@pytest.mark.contract
class TestSectionChunkerContract(ChunkerContract):
    @pytest.fixture
    def chunker(self):
        return SectionChunker(SectionChunkerConfig(max_chunk_size=64))
