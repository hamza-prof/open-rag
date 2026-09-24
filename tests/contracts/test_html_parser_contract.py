"""Contract suite for ``HTMLParser`` (M5c). Subclasses the shared ``ParserContract``."""

from __future__ import annotations

import pytest

pytest.importorskip("trafilatura", reason="HTMLParser needs the [parsers] extra")
pytest.importorskip("bs4", reason="HTMLParser needs the [parsers] extra")

from open_rag.parsers.html import HTMLParser  # noqa: E402

from open_rag.config.models import HtmlParserConfig  # noqa: E402
from tests.contracts.test_parser_contract import ParserContract  # noqa: E402


@pytest.mark.contract
class TestHtmlParserContract(ParserContract):
    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return HTMLParser(HtmlParserConfig())
