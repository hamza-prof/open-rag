"""Contract suite for ``DefaultMetadataExtractor`` (M6). Zero third-party deps."""

from __future__ import annotations

import pytest

from open_rag.config.models import DefaultMetadataConfig
from open_rag.metadata.default import DefaultMetadataExtractor
from tests.contracts.test_metadata_contract import MetadataContract


@pytest.mark.contract
class TestDefaultMetadataContract(MetadataContract):
    @pytest.fixture
    def extractor(self):  # noqa: ANN202
        return DefaultMetadataExtractor(DefaultMetadataConfig())
