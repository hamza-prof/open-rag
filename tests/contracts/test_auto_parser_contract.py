"""Contract suite for ``AutoParser``: it must behave like any other ``Parser``."""

from __future__ import annotations

import pytest

from open_rag.config.models import AutoParserConfig
from open_rag.core import DocumentRef
from open_rag.parsers.auto import AutoParser
from tests.contracts.test_parser_contract import ParserContract


@pytest.mark.contract
class TestAutoParserContract(ParserContract):
    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return AutoParser(AutoParserConfig())

    @pytest.fixture
    def ref(self):
        # .md routes to the markdown parser (a core dependency, no [parsers] extra needed)
        return DocumentRef(
            doc_id="d1", path="/d1.md", size=5, mtime=0.0, ctime=0.0, content_hash="rawhash"
        )
