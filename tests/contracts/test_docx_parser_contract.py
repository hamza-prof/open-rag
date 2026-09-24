"""Contract suite for ``DocxParser`` (M5c). Subclasses the shared ``ParserContract``."""

from __future__ import annotations

from io import BytesIO

import pytest

docx = pytest.importorskip("docx", reason="DocxParser needs the [parsers] extra")  # noqa: F841

from open_rag.parsers.docx import DocxParser  # noqa: E402

from open_rag.config.models import DocxParserConfig  # noqa: E402
from tests.contracts.test_parser_contract import ParserContract  # noqa: E402


def _sample_docx() -> bytes:
    document = docx.Document()
    document.add_paragraph("hello")
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


@pytest.mark.contract
class TestDocxParserContract(ParserContract):
    sample_bytes = _sample_docx()

    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return DocxParser(DocxParserConfig())
