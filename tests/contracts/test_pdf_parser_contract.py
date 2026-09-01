"""Contract suite for ``PDFParser`` (M5b).

Subclasses the shared ``ParserContract`` and overrides the ``parser`` fixture plus
``sample_bytes`` — a binary parser must reject non-PDF bytes (edge 2.2), so the
contract's parse tests run on a real minimal PDF (tests/fixtures/pdf/hello.pdf) instead
of ``b"hello"``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("docling", reason="PDF parser needs the [parsers] extra")

from open_rag.config.models import PdfParserConfig  # noqa: E402
from open_rag.parsers.pdf import PDFParser  # noqa: E402
from tests.contracts.test_parser_contract import ParserContract  # noqa: E402

_HELLO = Path(__file__).resolve().parents[1] / "fixtures" / "pdf" / "hello.pdf"


@pytest.mark.contract
class TestPdfParserContract(ParserContract):
    sample_bytes: bytes = _HELLO.read_bytes()

    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return PDFParser(PdfParserConfig())
