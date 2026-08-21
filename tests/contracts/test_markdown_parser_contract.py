"""Contract suite for ``MarkdownParser`` (M5a).

Subclasses the shared ``ParserContract`` and overrides only the ``parser`` fixture — the three
contract tests (parser_version nonempty; ``parse(b"hello")`` returns a complete ``ParsedDocument``
with propagated ``doc_id``/``source``/``content_hash``; two parses produce identical JSON) are
inherited and must pass for the real markdown parser.
"""

from __future__ import annotations

import pytest

from open_rag.config.models import MarkdownParserConfig
from open_rag.parsers.markdown import MarkdownParser
from tests.contracts.test_parser_contract import ParserContract


@pytest.mark.contract
class TestMarkdownParserContract(ParserContract):
    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return MarkdownParser(MarkdownParserConfig())
