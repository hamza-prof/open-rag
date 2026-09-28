"""``FixedChunker`` against the shared ``ChunkerContract`` (M7)."""

from __future__ import annotations

import pytest

from open_rag.chunkers.fixed import FixedChunker
from open_rag.config.models import FixedChunkerConfig

from tests.contracts.test_chunker_contract import ChunkerContract


@pytest.mark.contract
class TestFixedChunkerContract(ChunkerContract):
    @pytest.fixture
    def chunker(self):
        return FixedChunker(FixedChunkerConfig(chunk_size=64))