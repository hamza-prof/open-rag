"""Sanity tests for the checked-in PDF fixtures (M5b).

Runs WITHOUT docling — proves the on-disk fixtures the parser tests consume are
present and well-formed. Regenerate with ``python tests/fixtures/pdf/make_fixtures.py``
(requires pypdf + Pillow).
"""

from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "pdf"

FIXTURES = [
    "hello.pdf",
    "empty.pdf",
    "corrupt.pdf",
    "encrypted.pdf",
    "scanned.pdf",
    "twocol.pdf",
    "table.pdf",
    "footnote.pdf",
]


def test_fixture_dir_exists() -> None:
    assert FIXTURE_DIR.is_dir(), f"missing fixture dir {FIXTURE_DIR} (run make_fixtures.py)"


def test_all_fixtures_present_and_pdf_shaped() -> None:
    for name in FIXTURES:
        path = FIXTURE_DIR / name
        assert path.is_file(), f"missing fixture {name}"
        data = path.read_bytes()
        assert data.startswith(b"%PDF-"), f"{name} does not start with %PDF- header"
        assert len(data) > 20, f"{name} suspiciously small ({len(data)} bytes)"


def test_encrypted_fixture_marked_encrypted() -> None:
    data = (FIXTURE_DIR / "encrypted.pdf").read_bytes()
    assert b"/Encrypt" in data, "encrypted.pdf must contain an /Encrypt dictionary"


def test_corrupt_fixture_not_parseable_shaped() -> None:
    data = (FIXTURE_DIR / "corrupt.pdf").read_bytes()
    assert b"%%EOF" not in data, "corrupt.pdf must be truncated (no EOF marker)"
