"""Contract suite for ``TxtParser`` (M5c). Subclasses the shared ``ParserContract``."""

from __future__ import annotations

import pytest

pytest.importorskip("charset_normalizer", reason="TxtParser needs the [parsers] extra")

from open_rag.config.models import TxtParserConfig  # noqa: E402
from open_rag.parsers.txt import TxtParser  # noqa: E402
from tests.contracts.test_parser_contract import ParserContract  # noqa: E402


@pytest.mark.contract
class TestTxtParserContract(ParserContract):
    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return TxtParser(TxtParserConfig())
