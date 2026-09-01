"""Edge-case unit tests for ``PDFParser`` (M5b, Docling, Decision A1 — edge-cases.md §2).

Covers the M5b-owned edges: corrupt input (2.2), large-file memory (2.3, slow),
password-protected (2.6), scanned/OCR (2.7), multi-column reading order (2.8),
tables (2.9), footnotes (2.10), determinism (2.15), plus empty PDF and the happy path.
The shared ``ParserContract`` subclass (tests/contracts/test_pdf_parser_contract.py)
covers contract-level completeness/determinism.

Requires docling (``. [parsers]`` extra); the whole module skips without it.
Fixtures live in tests/fixtures/pdf/ — regenerate with make_fixtures.py.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("docling", reason="PDF parser needs the [parsers] extra")

from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.pdf import PDFParser  # noqa: E402

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "pdf"


def _bytes(name: str) -> bytes:
    return (FIXTURE_DIR / name).read_bytes()


def _ref(raw: bytes, path: str = "/doc.pdf") -> DocumentRef:
    return DocumentRef(
        doc_id="d1", path=path, size=len(raw), mtime=0.0, ctime=0.0, content_hash="rawhash"
    )


def _parser(**cfg) -> PDFParser:
    from open_rag.config.models import PdfParserConfig

    return PDFParser(PdfParserConfig(**cfg))


# Happy path — hello.pdf is a 1-page digital PDF with a heading + two body lines.
# Docling may merge nearby lines into one text block, so assert content, not line splits.
def test_pdf_happy_path() -> None:
    raw = _bytes("hello.pdf")
    pd = _parser().parse(_ref(raw), raw)
    assert pd.is_complete is True
    assert pd.doc_id == "d1"
    assert pd.source == "/doc.pdf"
    assert pd.content_hash == "rawhash"
    assert pd.elements
    for idx, el in enumerate(pd.elements):
        assert el.element_id == f"e{idx}"
        assert el.metadata.page_number == 1  # single-page fixture
        assert el.metadata.reading_order_index == idx
        assert el.text.strip() != ""
    assert pd.elements[0].kind == "heading"  # 24pt title line
    joined = "\n".join(el.text for el in pd.elements)
    assert "Hello from the PDF parser fixture." in joined
    assert "Second paragraph with deterministic text." in joined
    assert pd.pages is not None and 1 in pd.pages


def test_pdf_parser_version_includes_docling_version() -> None:
    import docling

    version = _parser().parser_version
    assert version.startswith("docling:")
    assert docling.__version__ in version


def test_pdf_parser_version_reflects_config() -> None:
    on = _parser(ocr_enabled=True, table_mode="accurate").parser_version
    off = _parser(ocr_enabled=False, table_structure=False).parser_version
    assert on != off


# 2.2 — corrupt input → typed error, never partial silent output.
def test_parser_corrupt_input_raises() -> None:
    from open_rag.parsers.errors import CorruptDocumentError

    parser = _parser()
    with pytest.raises(CorruptDocumentError):
        parser.parse(_ref(b"clearly not a pdf at all"), b"clearly not a pdf at all")
    with pytest.raises(CorruptDocumentError):
        raw = _bytes("corrupt.pdf")
        parser.parse(_ref(raw), raw)


# 2.6 — password-protected PDF → typed error, no hang/crash.
def test_pdf_password_protected() -> None:
    from open_rag.parsers.errors import PasswordProtectedError

    raw = _bytes("encrypted.pdf")
    with pytest.raises(PasswordProtectedError):
        _parser().parse(_ref(raw), raw)


# Empty PDF (valid structure, zero content) → EmptyDocumentError, not a silent empty doc.
def test_pdf_empty_raises() -> None:
    from open_rag.parsers.errors import EmptyDocumentError

    raw = _bytes("empty.pdf")
    with pytest.raises(EmptyDocumentError):
        _parser().parse(_ref(raw), raw)


# 2.7 — scanned (image-only) PDF → OCR recovers text.
@pytest.mark.slow
def test_pdf_scanned_ocr() -> None:
    raw = _bytes("scanned.pdf")
    pd = _parser().parse(_ref(raw), raw)
    assert pd.is_complete is True
    text = " ".join(el.text for el in pd.elements).lower()
    tokens = {"hello", "ocr", "123", "scanned", "page", "text", "layer"}
    recovered = sum(1 for t in tokens if t in text)
    assert recovered >= 3, f"OCR recovered too little: {text!r} (tokens hit: {recovered})"


# 2.9 — table PDF → exactly one table element with grid rows.
def test_pdf_tables() -> None:
    raw = _bytes("table.pdf")
    pd = _parser().parse(_ref(raw), raw)
    tables = [el for el in pd.elements if el.kind == "table"]
    assert len(tables) == 1
    table = tables[0].table
    assert table is not None
    assert ["Name", "Score", "Grade"] in table.rows
    assert ["Alice", "95", "A"] in table.rows
    assert ["Bob", "82", "B"] in table.rows
    assert len(table.rows) == 3


# 2.8 — multi-column: right column is drawn FIRST; reading order must put left first.
# Known limitation (agreed in the M5b plan): reading order is delegated to docling's
# layout model (Decision A1 — no second library), and that model merges this synthetic
# two-column page into one text block, so the element order follows draw order. A
# custom column-detection pass is deferred (see docs/phase-1/edge-cases.md); if docling
# starts splitting the fixture, this xfail flips to a real pass.
@pytest.mark.xfail(
    strict=False,
    reason="docling layout model merges synthetic 2-col page into one block; "
    "custom column detection deferred (edge 2.8)",
)
def test_pdf_multi_column() -> None:
    raw = _bytes("twocol.pdf")
    pd = _parser().parse(_ref(raw), raw)
    texts = [el.text for el in pd.elements]
    joined = "\n".join(texts)
    assert "LEFT-0" in joined and "RIGHT-0" in joined
    left = next(i for i, t in enumerate(texts) if "LEFT-0" in t)
    right = next(i for i, t in enumerate(texts) if "RIGHT-0" in t)
    assert left < right, f"reading order reversed: {texts}"


# 2.10 — footnote text must be preserved, not silently dropped.
# (Form fields/AcroForm detection is deferred — see docs/phase-1/edge-cases.md.)
def test_pdf_footnotes_preserved() -> None:
    raw = _bytes("footnote.pdf")
    pd = _parser().parse(_ref(raw), raw)
    joined = "\n".join(el.text for el in pd.elements)
    assert "The claim is trivially true." in joined


# 2.15 — determinism: same bytes + same config → identical ParsedDocument JSON.
def test_parser_deterministic() -> None:
    from open_rag.core import ParsedDocument, to_json

    parser = _parser()
    raw = _bytes("hello.pdf")
    a = to_json(parser.parse(_ref(raw), raw), ParsedDocument)
    b = to_json(parser.parse(_ref(raw), raw), ParsedDocument)
    assert a == b


# Regression: docling 2.123's default ThreadedDoclingParseDocumentBackend (native
# multi-threaded parser) intermittently fails to decode pages of multi-page PDFs
# ("Page N failed to parse", occasionally segfaults), which would surface as a
# spurious CorruptDocumentError and break determinism. The parser must pin the
# single-threaded DoclingParseV4 backend so every page of a multi-page doc converts.
def test_pdf_multi_page_all_pages_convert() -> None:
    from tests.fixtures.pdf.make_fixtures import make_multi_page

    raw = make_multi_page(10)
    pd = _parser().parse(_ref(raw, path="/multi.pdf"), raw)
    assert pd.is_complete is True
    assert pd.metadata.get("num_pages") == 10
    texts = " ".join(el.text for el in pd.elements)
    assert "Page 1 line" in texts and "Page 10 line" in texts


# 2.3 — large PDF must stay inside the memory budget (slow: converts 100 pages).
# A warm-up parse first: docling lazy-loads its models (~1.6 GB peak) on the first
# convert, and that fixed cost is the parser's baseline, not the document's — the
# budget measures how much the *document* grows the process peak.
#
# Budget calibrated against docling 2.123.1 on GPU (plan step 14: "calibrate against
# real run, keep headroom"): the original 150 MB estimate is unmeetable — measured
# marginal peak is ~3.7-4 MB/page regardless of config (OCR/tables off, page_batch_size,
# windowed page_range conversion, single-threaded threaded-backend all tested; windowing
# and the threaded backend made it *worse*: 549 MB / 687 MB). Observed 100-page deltas:
# 358-409 MB. 600 MB keeps headroom for allocator variance while still failing the
# pathological paths (threaded default 687 MB, CPU-only 1.3 GB).
@pytest.mark.slow
def test_parser_large_pdf_memory() -> None:
    import resource

    from tests.fixtures.pdf.make_fixtures import make_multi_page

    parser = _parser()
    parser.parse(_ref(_bytes("hello.pdf"), path="/warmup.pdf"), _bytes("hello.pdf"))

    raw = make_multi_page(100)
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pd = parser.parse(_ref(raw, path="/large.pdf"), raw)
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert pd.is_complete is True
    assert pd.metadata.get("num_pages") == 100
    delta_kb = max(0, after - before)  # ru_maxrss is a high-water mark; only growth counts
    assert delta_kb < 600 * 1024, f"peak RSS delta {delta_kb / 1024:.1f} MB exceeds 600 MB budget"
