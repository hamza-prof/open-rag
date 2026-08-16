"""MetadataExtractor contract suite (M3). Every extractor plugin must pass ``MetadataContract``."""

from __future__ import annotations

import pytest

from open_rag.core import ParsedDocument


class MetadataContract:
    """Shared assertions for any ``MetadataExtractor``. Subclass + override ``extractor``."""

    @pytest.fixture
    def extractor(self):  # noqa: ANN202
        raise NotImplementedError

    @pytest.fixture
    def parsed(self):
        return ParsedDocument(
            doc_id="d1",
            source="/d1.txt",
            parser_version="p:0.1",
            content_hash="x",
            is_complete=True,
        )

    def test_extractor_version_nonempty(self, extractor):
        assert extractor.extractor_version

    def test_extract_returns_dict(self, extractor, parsed):
        assert isinstance(extractor.extract(parsed), dict)

    def test_extract_never_raises_on_well_formed(self, extractor, parsed):
        extractor.extract(parsed)  # must not raise

    def test_extract_idempotent(self, extractor, parsed):
        assert extractor.extract(parsed) == extractor.extract(parsed)


@pytest.mark.contract
class TestFakeMetadataContract(MetadataContract):
    @pytest.fixture
    def extractor(self):
        from tests.contracts.fakes import FakeMetadataConfig, FakeMetadataExtractor

        return FakeMetadataExtractor(FakeMetadataConfig())
