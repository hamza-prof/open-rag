"""``RecursiveChunker`` against the shared ``ChunkerContract`` (M7)."""

from __future__ import annotations

import pytest

from open_rag.chunkers.recursive import RecursiveChunker
from open_rag.config.models import RecursiveChunkerConfig
from tests.contracts.test_chunker_contract import ChunkerContract


@pytest.mark.contract
class TestRecursiveChunkerContract(ChunkerContract):
    @pytest.fixture
    def chunker(self):
        return RecursiveChunker(RecursiveChunkerConfig(chunk_size=64, overlap=8))
