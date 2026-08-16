"""Parser contract suite (M3). Every parser plugin must pass ``ParserContract``."""

from __future__ import annotations

import pytest

from open_rag.core import DocumentRef, ParsedDocument, to_json


class ParserContract:
    """Shared assertions for any ``Parser``. Subclass + override ``parser`` to run it."""

    @pytest.fixture
    def parser(self):  # noqa: ANN202
        raise NotImplementedError

    @pytest.fixture
    def ref(self):
        return DocumentRef(
            doc_id="d1", path="/d1.txt", size=5, mtime=0.0, ctime=0.0, content_hash="rawhash"
        )

    def test_parser_version_nonempty(self, parser):
        assert parser.parser_version

    def test_parse_returns_complete_parsed_doc(self, parser, ref):
        pd = parser.parse(ref, b"hello")
        assert pd.is_complete is True
        assert pd.doc_id == ref.doc_id
        assert pd.source == ref.path
        assert pd.content_hash == ref.content_hash

    def test_parse_deterministic_json(self, parser, ref):
        a = to_json(parser.parse(ref, b"hello"), ParsedDocument)
        b = to_json(parser.parse(ref, b"hello"), ParsedDocument)
        assert a == b


@pytest.mark.contract
class TestFakeParserContract(ParserContract):
    @pytest.fixture
    def parser(self):
        from tests.contracts.fakes import FakeParser, FakeParserConfig

        return FakeParser(FakeParserConfig())
