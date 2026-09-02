# M5c: Parsers — HTML, DOCX, TXT Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the three remaining built-in `Parser` plugins — `HTMLParser`, `DocxParser`, `TxtParser` — each passing the shared `ParserContract` plus M5c-owned edge cases (binary-as-text, encoding detection, unicode, determinism).

**Architecture:** Each parser is a self-registering plugin (`@register`) following the M5b `pdf.py` pattern: heavy libs lazy-imported inside `__init__`/`parse` so the module (and `@register`) loads in the docling-free skeleton install. A tiny shared helper `parsers/_encoding.py` provides charset-normalizer-based decoding for both text-first parsers (HTML, TXT). Structure extraction mirrors `markdown.py`'s heading-stack walk.

**Tech Stack:** trafilatura 2.2.0 (HTML metadata), beautifulsoup4 + lxml (HTML structure), python-docx 1.2.0 (DOCX), charset-normalizer 3.4.x (encoding detection). All already in the `[parsers]` extra.

**Spec:** The approved design (chat, 2026-09-02) is embedded in "Approved design decisions" below; `docs/phase-1/plan.md` §"Task M5c" is the milestone-of-record (one deviation from it, approved: hybrid trafilatura+bs4 instead of trafilatura-only).

## Global Constraints

- CI installs `[dev]` only — **all third-party imports must be lazy** (inside `__init__`/`parse`/function body), with an `ImportError` whose message says: `pip install 'open-rag[parsers]'`. Module top level imports only stdlib + `open_rag.*` (+ `TYPE_CHECKING` blocks).
- mypy is `strict = true` with `packages = ["open_rag"]`; every new untyped/absent-in-CI lib needs a `[[tool.mypy.overrides]]` entry in `pyproject.toml` (same as docling in M5b).
- ruff: line-length 100, rules `E,F,I,UP,B,SIM,ANN`; `ruff format --check` must pass.
- Determinism contract (impl-plan §12): same bytes + same `parser_version` → identical `to_json(ParsedDocument)`. No network fetches, no wall-clock values, no dict-ordering hazards in output.
- `parser_version` embeds library versions + every output-affecting config bit. Never edit the format silently afterward.
- Typed errors only, from `open_rag.parsers.errors` (`CorruptDocumentError`, `EmptyDocumentError`); original exception chained via `raise ... from`.
- Empty-input asymmetry (approved): HTML and TXT treat 0-byte/whitespace-only input as a **valid empty `ParsedDocument`** (`is_complete=True`, `elements=[]`, markdown 2.1 rule). DOCX is a binary format: structurally-valid-but-contentless raises `EmptyDocumentError` (PDF rule). Binary garbage raises `CorruptDocumentError` for all three.
- `ElementMetadata.source` = `ref.path` (markdown precedent — NOT the PDF `"pdf"` literal).
- Element ids: `f"e{idx}"` with `idx = len(elements)` at append time (markdown precedent).
- TDD: write the failing test first, watch it fail, implement, watch it pass, commit. No `TODO`/`skip`/`xfail` left behind.
- Commit trailer rule: no `Co-Authored-By` line; attribute to Hamza only.

## Approved design decisions (the spec this plan implements)

1. **HTML — hybrid trafilatura + bs4** (user-approved deviation from plan.md's trafilatura-only): trafilatura `bare_extraction(with_metadata=True)` supplies document metadata (title/author/sitename/language/date → `ParsedDocument.metadata`); bs4/lxml walks a boilerplate-pruned DOM producing heading/text/list/table/code elements with a heading stack (`heading_path`/`section`/`parent_id`), so M7's `SectionChunker` gets real structure. `include_boilerplate=False` (default) prunes known boilerplate tags and prefers `<main>`/`<article>` as content root; `True` keeps everything and roots at `<body>`.
2. **DOCX — page-break synthetic page numbers** (user-approved): `page_number` starts at 1 and increments at each explicit page break (`w:br w:type="page"`); documented as approximate (python-docx cannot see Word's rendered pagination). `iter_inner_content()` preserves paragraph/table order; heading styles → headings with the heading stack.
3. **TXT — paragraph elements** (user-approved): blank-line-separated paragraphs each become a `text` element with 1-indexed `line_start`/`line_end`. No headings; `section=None`.
4. **Encoding detection is best-effort**: charset-normalizer `from_bytes(raw).best()`; no confident match → `CorruptDocumentError` (never decode to mojibake). Known, accepted ambiguity: latin-1-family bytes may decode as cp1250 (e.g. `ï` → `ď`) — inherent to encoding detection, documented in `_encoding.py`'s docstring. RTL *text* is preserved exactly; RTL-aware *extraction* stays deferred (edge-cases.md note).
5. A NUL byte never occurs in real text → fast binary sniff before detection: any NUL ⇒ `CorruptDocumentError` (edge 2.4).

## File Structure

- Create `src/open_rag/parsers/_encoding.py` — shared `decode_bytes(raw, path) -> str` (NUL sniff → charset-normalizer → BOM strip). Consumed by `html.py` and `txt.py`.
- Create `src/open_rag/parsers/txt.py` — `TxtParser`.
- Create `src/open_rag/parsers/html.py` — `HTMLParser`.
- Create `src/open_rag/parsers/docx.py` — `DocxParser`.
- Test `tests/unit/parsers/test_encoding.py`, `test_txt.py`, `test_html.py`, `test_docx.py`.
- Test (contracts) `tests/contracts/test_txt_parser_contract.py`, `test_html_parser_contract.py`, `test_docx_parser_contract.py`.
- Modify `tests/unit/parsers/test_builtin_parsers.py` — registration/config-model/module-imports-without-extra tests per parser.
- Modify `pyproject.toml` — extend the existing mypy override `module` list.
- Modify `docs/phase-1/edge-cases.md`, `docs/phase-1/progress.md`, `docs/phase-1/plan.md` (M5c section → hybrid), root `PROGRESS.md`.

Scaffolding that already exists — do NOT recreate: `HtmlParserConfig` (`include_boilerplate: bool = False`), `DocxParserConfig` (`include_tables: bool = True`), `TxtParserConfig` (empty) in `src/open_rag/config/models.py`; entry points `openrag.parsers.{html,docx,txt}` in `pyproject.toml`; `[parsers]` extra deps.

Each parser implements the `Parser` ABC (`src/open_rag/interfaces/parser.py`): abstract `parser_version` property + `parse(ref: DocumentRef, raw: bytes) -> ParsedDocument`.

---

### Task 1: Shared encoding helper `parsers/_encoding.py`

**Files:**
- Create: `src/open_rag/parsers/_encoding.py`
- Test: `tests/unit/parsers/test_encoding.py`

**Interfaces:**
- Consumes: `open_rag.parsers.errors.CorruptDocumentError`.
- Produces: `decode_bytes(raw: bytes, path: str) -> str` — raises `CorruptDocumentError` on binary input (NUL sniff or no confident charset match), returns `""` for empty input, never returns a string starting with U+FEFF. Tasks 2 and 3 call this as `from open_rag.parsers._encoding import decode_bytes`.

- [ ] **Step 1: Write the failing tests**

```python
"""Tests for the shared text-decode helper (M5c, edges 2.4/2.5/2.14)."""

from __future__ import annotations

import pytest

pytest.importorskip("charset_normalizer", reason="decode_bytes needs the [parsers] extra")

from open_rag.parsers._encoding import decode_bytes  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError  # noqa: E402


def test_empty_bytes_decode_to_empty_string() -> None:
    assert decode_bytes(b"", "/d.txt") == ""


def test_ascii_passthrough() -> None:
    assert decode_bytes(b"hello world", "/d.txt") == "hello world"


def test_utf8_cjk_preserved_exactly() -> None:
    raw = "你好世界，这是一个测试。🎉".encode("utf-8")
    assert decode_bytes(raw, "/d.txt") == "你好世界，这是一个测试。🎉"


def test_utf8_bom_stripped() -> None:
    assert decode_bytes("hello".encode("utf-8-sig"), "/d.txt") == "hello"


def test_utf16_detected_and_bom_consumed() -> None:
    raw = "Hello wörld".encode("utf-16")  # little-endian with BOM
    assert decode_bytes(raw, "/d.txt") == "Hello wörld"


def test_latin1_family_detected() -> None:
    # charset-normalizer may answer cp1250/cp1252/latin-1 for these bytes (inherent
    # ambiguity, accepted); the 'é' code point (0xE9) maps identically in all of
    # them, so assert on it rather than on the exact detected encoding.
    raw = "café résumé".encode("latin-1")
    decoded = decode_bytes(raw, "/d.txt")
    assert "café" in decoded and "résumé" in decoded


def test_rtl_text_preserved() -> None:
    raw = "مرحبا بالعالم".encode("utf-8")
    assert decode_bytes(raw, "/d.txt") == "مرحبا بالعالم"


def test_nul_byte_blob_raises_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        decode_bytes(b"text\x00with\x00nuls", "/d.txt")


def test_binary_blob_raises_corrupt() -> None:
    # No NULs, but no confident charset either -> still refused, never mojibake.
    with pytest.raises(CorruptDocumentError):
        decode_bytes(bytes([1, 2, 3, 4, 5, 6, 7, 14, 15, 20, 127, 129]) * 8, "/d.txt")
```

Note: if the last test's exact bytes happen to yield a confident match on your charset-normalizer version, replace the blob with one that returns `None` from `from_bytes(blob).best()` — verify with a quick REPL probe first and keep whatever blob you verified in the test.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `pytest tests/unit/parsers/test_encoding.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'open_rag.parsers._encoding'`.

- [ ] **Step 3: Implement `decode_bytes`**

```python
"""Shared text-decoding helper for the text-first parsers (M5c: TXT + HTML).

Best-effort decode via charset-normalizer: binary input raises
``CorruptDocumentError`` (edge 2.4) instead of decoding to garbage, a UTF-8/UTF-16
BOM is stripped (edge 2.5), and CJK/emoji/RTL text survives exactly (edge 2.14;
RTL-aware *extraction* stays deferred per edge-cases.md).

Detection is best-effort: latin-1-family bytes may decode as cp1250 (e.g. ``ï`` ->
``ď``) — an inherent ambiguity of encoding detection, accepted for Phase 1.

charset-normalizer lives in the optional ``[parsers]`` extra; the import is lazy
(same rule as ``parsers/pdf.py``). This module is stdlib-light: importing it must
work in the docling-free skeleton install (``.[dev]`` without ``[parsers]``).
"""

from __future__ import annotations

from open_rag.parsers.errors import CorruptDocumentError

__all__ = ["decode_bytes"]

_MISSING = "text decoding requires charset-normalizer — install with: pip install 'open-rag[parsers]'"

# A NUL byte never occurs in real text but is ubiquitous in binaries; a single one
# fails fast before paying the (comparatively expensive) detection pass.
_MAX_NUL_BYTES = 0


def decode_bytes(raw: bytes, path: str) -> str:
    """Best-effort decode ``raw`` into text; binary input raises instead of mojibake.

    Empty input decodes to ``""`` — an empty text document is *valid* (markdown 2.1
    rule), not an error.
    """
    if not raw:
        return ""
    if raw.count(0) > _MAX_NUL_BYTES:
        raise CorruptDocumentError(f"{path}: binary data, not text")
    try:
        from charset_normalizer import from_bytes
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(_MISSING) from exc
    match = from_bytes(raw).best()
    if match is None:
        raise CorruptDocumentError(f"{path}: no confident encoding detected (binary data?)")
    return match.output().lstrip("\ufeff")
```

(`match.output()` is the CharsetMatch's own decoded string; the ``lstrip`` removes a leftover UTF-8 BOM — write it as the escape ``"\ufeff"``, not an invisible literal, so it survives copy/paste. UTF-16/32 BOMs are consumed by their codecs.)

- [ ] **Step 4: Run the tests to verify they pass**

Run: `pytest tests/unit/parsers/test_encoding.py -v`
Expected: 9 PASS.

- [ ] **Step 5: Lint gates**

Run: `ruff check src/open_rag/parsers/_encoding.py tests/unit/parsers/test_encoding.py && ruff format --check src/open_rag/parsers/_encoding.py tests/unit/parsers/test_encoding.py && mypy src/open_rag`
Expected: all clean. If mypy complains about `charset_normalizer` (absent stubs), add `"charset_normalizer.*"` to the existing `[[tool.mypy.overrides]]` module list in `pyproject.toml` now.

- [ ] **Step 6: Commit**

```bash
git add src/open_rag/parsers/_encoding.py tests/unit/parsers/test_encoding.py pyproject.toml
git commit -m "feat(M5c): shared charset-normalizer decode helper for text parsers"
```

---

### Task 2: `TxtParser`

**Files:**
- Create: `src/open_rag/parsers/txt.py`
- Create: `tests/contracts/test_txt_parser_contract.py`
- Create: `tests/unit/parsers/test_txt.py`
- Modify: `tests/unit/parsers/test_builtin_parsers.py` (append TXT registration tests)

**Interfaces:**
- Consumes: `Parser` ABC, `TxtParserConfig`, `decode_bytes` (Task 1), `DocumentRef`/`ParsedDocument`/`Element`/`ElementMetadata` from `open_rag.core`.
- Produces: `TxtParser` registered as `parser:txt`; `parse` returns `ParsedDocument(is_complete=True)` whose elements are per-paragraph `kind="text"` elements with `line_start`/`line_end` (1-indexed, end-inclusive). Later milestones (M6/M7) rely on `parser_version` and `Element.metadata.source == ref.path`.

- [ ] **Step 1: Write the failing contract suite**

```python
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
```

(Inherits: `parser_version` nonempty; `parse(b"hello")` complete with propagated `doc_id`/`source`/`content_hash`; double-parse `to_json` equality. Default `sample_bytes = b"hello"` works — plain text is valid TXT.)

- [ ] **Step 2: Write the failing unit tests**

```python
"""Unit tests for ``TxtParser`` (M5c; edges 2.1/2.4/2.5/2.14/2.15)."""

from __future__ import annotations

import pytest

pytest.importorskip("charset_normalizer", reason="TxtParser needs the [parsers] extra")

from open_rag.config.models import TxtParserConfig  # noqa: E402
from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError  # noqa: E402
from open_rag.parsers.txt import TxtParser  # noqa: E402


def _ref() -> DocumentRef:
    return DocumentRef(doc_id="d1", path="/d.txt", size=0, mtime=0.0, ctime=0.0, content_hash="rawhash")


def _parser() -> TxtParser:
    return TxtParser(TxtParserConfig())


def test_paragraph_splitting_and_line_numbers() -> None:
    text = "p1 line1\np1 line2\n\np2\n\n\np3"
    pd = _parser().parse(_ref(), text.encode("utf-8"))
    assert [e.kind for e in pd.elements] == ["text", "text", "text"]
    assert pd.elements[0].text == "p1 line1\np1 line2"
    assert (pd.elements[0].metadata.line_start, pd.elements[0].metadata.line_end) == (1, 2)
    assert (pd.elements[1].metadata.line_start, pd.elements[1].metadata.line_end) == (4, 4)
    assert (pd.elements[2].metadata.line_start, pd.elements[2].metadata.line_end) == (7, 7)
    assert all(e.metadata.section is None for e in pd.elements)
    assert all(e.metadata.source == "/d.txt" for e in pd.elements)


def test_crlf_normalized() -> None:
    pd = _parser().parse(_ref(), "a\r\nb\r\n\r\nc".encode("utf-8"))
    assert [e.text for e in pd.elements] == ["a\nb", "c"]


def test_empty_input_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"")
    assert pd.is_complete is True
    assert pd.elements == []


def test_whitespace_only_input_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"  \n\n \t\n")
    assert pd.is_complete is True
    assert pd.elements == []


def test_single_paragraph_no_trailing_newline() -> None:
    pd = _parser().parse(_ref(), b"only line")
    assert len(pd.elements) == 1
    assert (pd.elements[0].metadata.line_start, pd.elements[0].metadata.line_end) == (1, 1)


def test_binary_blob_raises_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), b"txt\x00\x01\x02binary")


def test_non_utf8_encodings_round_trip() -> None:
    # latin-1: 'é' (0xE9) survives every latin-1-family detection variant.
    pd = _parser().parse(_ref(), "café résumé".encode("latin-1"))
    assert "café" in pd.elements[0].text
    # UTF-16 with BOM:
    pd16 = _parser().parse(_ref(), "Hello wörld".encode("utf-16"))
    assert pd16.elements[0].text == "Hello wörld"


def test_unicode_emoji_cjk_rtl_preserved() -> None:
    text = "emoji 🎉 and CJK 你好 and RTL مرحبا"
    pd = _parser().parse(_ref(), text.encode("utf-8"))
    assert pd.elements[0].text == text


def test_utf8_bom_stripped() -> None:
    pd = _parser().parse(_ref(), "hello".encode("utf-8-sig"))
    assert pd.elements[0].text == "hello"


def test_parser_version_stable_and_stamped() -> None:
    parser = _parser()
    assert parser.parser_version.startswith("charset-normalizer:")
    pd = parser.parse(_ref(), b"hello")
    assert pd.parser_version == parser.parser_version
    assert ":para" in parser.parser_version
```

Add to `tests/unit/parsers/test_builtin_parsers.py`:

```python
import open_rag.parsers.txt  # noqa: F401  -- triggers @register on import (no heavy deps)

from open_rag.config.models import TxtParserConfig
from open_rag.parsers.txt import TxtParser


def test_txt_registered_on_default_registry() -> None:
    assert "txt" in default_registry.names("parser")


def test_txt_exposes_config_model() -> None:
    assert TxtParser.__config_model__ is TxtParserConfig


def test_txt_module_imports_without_parsers_extra() -> None:
    import importlib

    import open_rag.parsers.txt as txt_mod

    importlib.reload(txt_mod)  # re-executes module top level incl. @register
    assert txt_mod.TxtParser.__config_model__ is TxtParserConfig


def test_build_txt_from_raw_config() -> None:
    pytest.importorskip("charset_normalizer", reason="TxtParser needs the [parsers] extra")
    parser = default_registry.build("parser", "txt", {"type": "txt"})
    import open_rag.parsers.txt as txt_mod

    assert isinstance(parser, txt_mod.TxtParser)
    assert parser.parser_version.startswith("charset-normalizer:")
```

(Place the module import and class import with the existing imports at the top of the file; keep the new functions in an `# M5c` section after the PDF ones. `pytest` is already imported inside a function in that file — import it at module top for yours if not already.)

- [ ] **Step 3: Run all new tests to verify they fail**

Run: `pytest tests/unit/parsers/test_txt.py tests/unit/parsers/test_builtin_parsers.py tests/contracts/test_txt_parser_contract.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'open_rag.parsers.txt'` (and the contract file's import fails the same way).

- [ ] **Step 4: Implement `TxtParser`**

```python
"""``TxtParser`` — plain-text parser plugin (M5c).

Splits decoded text into blank-line-separated paragraphs, one ``kind="text"``
``Element`` per paragraph with 1-indexed ``line_start``/``line_end``. No headings,
tables, or structure — ``section`` is always ``None``. Decoding goes through the
shared ``decode_bytes`` helper (charset-normalizer): binary input raises
``CorruptDocumentError`` (edge 2.4), non-UTF-8/BOM/CJK/RTL input decodes correctly
(edge 2.5, RTL-aware extraction deferred per edge-cases.md), unicode/emoji survive
exactly (edge 2.14), and empty input is a *valid* empty document (markdown 2.1 rule).

Self-registers as ``parser: txt``; entry point ``openrag.parsers.txt``. All
third-party imports are lazy — the module loads in the skeleton ``.[dev]`` install.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version

from pydantic import BaseModel

from open_rag.config.models import TxtParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

__all__ = ["TxtParser"]

# Stable parser version — part of the determinism contract (impl-plan §12). A change
# here bumps the strategy_version namespace downstream, so never edit silently.
_PARSER_VERSION = "charset-normalizer:{libver}:para"


@register("parser", "txt", config_model=TxtParserConfig)
class TxtParser(Parser):
    """Parse plain-text bytes into paragraph ``Element``s."""

    __config_model__: type[BaseModel] = TxtParserConfig

    def __init__(self, cfg: TxtParserConfig) -> None:
        self._cfg = cfg
        try:
            lib_version = _pkg_version("charset-normalizer")
        except PackageNotFoundError:  # pragma: no cover - lib present if we ever get here
            lib_version = "?"
        self._version = _PARSER_VERSION.format(libver=lib_version)

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from open_rag.parsers._encoding import decode_bytes

        text = decode_bytes(raw, ref.path)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=_paragraph_elements(text, ref.path),
            is_complete=True,
        )


def _paragraph_elements(text: str, source: str) -> list[Element]:
    """Blank-line-split ``text`` into paragraph elements with 1-indexed line ranges."""
    elements: list[Element] = []
    lines = text.split("\n")
    para: list[str] = []
    start = 0
    for line_no, line in enumerate(lines, start=1):
        if line.strip():
            if not para:
                start = line_no
            para.append(line)
        elif para:
            elements.append(_paragraph_element(para, start, line_no - 1, source, len(elements)))
            para = []
    if para:  # final paragraph with no blank line after it
        elements.append(_paragraph_element(para, start, len(lines), source, len(elements)))
    return elements


def _paragraph_element(
    para: list[str], line_start: int, line_end: int, source: str, idx: int
) -> Element:
    return Element(
        element_id=f"e{idx}",
        kind="text",
        text="\n".join(para),
        metadata=ElementMetadata(source=source, line_start=line_start, line_end=line_end),
    )
```

- [ ] **Step 5: Run all new tests to verify they pass**

Run: `pytest tests/unit/parsers/test_txt.py tests/unit/parsers/test_builtin_parsers.py tests/contracts/test_txt_parser_contract.py -v`
Expected: all PASS (TXT contract = 3 inherited tests; unit = 10; builtin += 4).

- [ ] **Step 6: Lint gates**

Run: `ruff check src/open_rag tests && ruff format --check src/open_rag tests && mypy src/open_rag`
Expected: clean.

- [ ] **Step 7: Commit**

```bash
git add src/open_rag/parsers/txt.py tests/contracts/test_txt_parser_contract.py tests/unit/parsers/test_txt.py tests/unit/parsers/test_builtin_parsers.py
git commit -m "feat(M5c): TxtParser — charset-normalizer decode, paragraph elements"
```

---

### Task 3: `HTMLParser` (hybrid trafilatura + bs4)

**Files:**
- Create: `src/open_rag/parsers/html.py`
- Create: `tests/contracts/test_html_parser_contract.py`
- Create: `tests/unit/parsers/test_html.py`
- Modify: `tests/unit/parsers/test_builtin_parsers.py` (append HTML registration tests)
- Modify: `pyproject.toml` (mypy overrides for `trafilatura.*`, `bs4.*`)

**Interfaces:**
- Consumes: `Parser` ABC, `HtmlParserConfig` (`include_boilerplate: bool = False`), `decode_bytes` (Task 1), `DocumentRef`/`Element`/`ElementMetadata`/`TableData`/`ParsedDocument`.
- Produces: `HTMLParser` registered as `parser:html`. Elements: `heading` (h1–h6, with `level`, `heading_path`, `section`, `parent_id`), `text` (`<p>` and stray block-level text), `list` (`ul`/`ol`, newline-joined item texts), `code` (`<pre>`, verbatim), `table` (`TableData.rows` + `caption`). `ParsedDocument.metadata` carries non-None trafilatura fields under keys `title`/`author`/`sitename`/`language`/`date`; `toc` = one entry per heading (`{"level", "text"}`).

- [ ] **Step 1: Write the failing contract suite**

```python
"""Contract suite for ``HTMLParser`` (M5c). Subclasses the shared ``ParserContract``."""

from __future__ import annotations

import pytest

pytest.importorskip("trafilatura", reason="HTMLParser needs the [parsers] extra")
pytest.importorskip("bs4", reason="HTMLParser needs the [parsers] extra")

from open_rag.config.models import HtmlParserConfig  # noqa: E402
from open_rag.parsers.html import HTMLParser  # noqa: E402
from tests.contracts.test_parser_contract import ParserContract  # noqa: E402


@pytest.mark.contract
class TestHtmlParserContract(ParserContract):
    @pytest.fixture
    def parser(self):  # noqa: ANN202
        return HTMLParser(HtmlParserConfig())
```

(Default `sample_bytes = b"hello"` — a bare text node is valid lenient HTML.)

- [ ] **Step 2: Write the failing unit tests**

```python
"""Unit tests for ``HTMLParser`` (M5c; edges 2.1/2.4/2.5/2.14/2.15)."""

from __future__ import annotations

import pytest

pytest.importorskip("trafilatura", reason="HTMLParser needs the [parsers] extra")
pytest.importorskip("bs4", reason="HTMLParser needs the [parsers] extra")

from open_rag.config.models import HtmlParserConfig  # noqa: E402
from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError  # noqa: E402
from open_rag.parsers.html import HTMLParser  # noqa: E402

_DOC = b"""<html><head><title>Page Title</title>
<meta name="author" content="Jane Doe"></head>
<body>
<nav><a href="/">Home</a> <a href="/x">Nav junk</a></nav>
<div id="content">
<h1>Main Title</h1><p>First para.</p>
<h2>Sub</h2><p>Second para.</p>
<ul><li>item one</li><li>item two</li></ul>
<pre>code line\nwith  spaces</pre>
<table><caption>Tbl</caption><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table>
</div>
<footer>Footer junk</footer>
</body></html>"""


def _ref() -> DocumentRef:
    return DocumentRef(doc_id="d1", path="/d.html", size=0, mtime=0.0, ctime=0.0, content_hash="rawhash")


def _parser(boilerplate: bool = False) -> HTMLParser:
    return HTMLParser(HtmlParserConfig(include_boilerplate=boilerplate))


def test_structure_kinds_and_order() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert [e.kind for e in pd.elements] == [
        "heading", "text", "heading", "text", "list", "code", "table",
    ]


def test_heading_stack_semantics() -> None:
    pd = _parser().parse(_ref(), _DOC)
    h1, t1, h2, t2 = pd.elements[0], pd.elements[1], pd.elements[2], pd.elements[3]
    assert h1.text == "Main Title" and h1.level == 1
    assert h1.metadata.heading_path == ["Main Title"]
    assert t1.metadata.section == "Main Title"
    assert t1.metadata.parent_id == h1.element_id
    assert h2.metadata.heading_path == ["Main Title", "Sub"]
    assert t2.metadata.section == "Sub"
    assert t2.metadata.heading_path == ["Main Title", "Sub"]


def test_toc_has_one_entry_per_heading() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert pd.toc == [{"level": 1, "text": "Main Title"}, {"level": 2, "text": "Sub"}]


def test_list_and_code_elements() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert pd.elements[4].text == "item one\nitem two"
    assert pd.elements[5].text == "code line\nwith  spaces"  # <pre> verbatim


def test_table_element_with_caption() -> None:
    pd = _parser().parse(_ref(), _DOC)
    tbl = pd.elements[6].table
    assert tbl is not None
    assert tbl.rows == [["x", "y"], ["1", "2"]]
    assert tbl.caption == "Tbl"


def test_boilerplate_pruned_by_default() -> None:
    pd = _parser().parse(_ref(), _DOC)
    texts = " ".join(e.text for e in pd.elements)
    assert "Nav junk" not in texts and "Footer junk" not in texts


def test_boilerplate_kept_when_configured() -> None:
    pd = _parser(boilerplate=True).parse(_ref(), _DOC)
    texts = " ".join(e.text for e in pd.elements)
    assert "Nav junk" in texts and "Footer junk" in texts


def test_trafilatura_metadata_captured() -> None:
    pd = _parser().parse(_ref(), _DOC)
    assert pd.metadata.get("author") == "Jane Doe"
    assert pd.metadata.get("title")  # non-empty (from <title> or <h1>)


def test_main_article_root_preferred() -> None:
    html = b"""<html><body><article><p>in article</p></article>
    <p>outside article</p></body></html>"""
    pd = _parser().parse(_ref(), html)
    texts = [e.text for e in pd.elements]
    assert "in article" in texts and "outside article" not in texts


def test_empty_html_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"<html><body></body></html>")
    assert pd.is_complete is True
    assert pd.elements == []


def test_whitespace_only_is_valid_empty_document() -> None:
    pd = _parser().parse(_ref(), b"   \n\t ")
    assert pd.is_complete is True
    assert pd.elements == []


def test_binary_blob_raises_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), b"<html>\x00\x01\x02</html>")


def test_non_utf8_html_decoded() -> None:
    raw = "<html><body><p>café résumé</p></body></html>".encode("latin-1")
    pd = _parser().parse(_ref(), raw)
    assert "café" in pd.elements[0].text


def test_unicode_emoji_cjk_preserved() -> None:
    raw = "<html><body><p>emoji 🎉 CJK 你好</p></body></html>".encode("utf-8")
    pd = _parser().parse(_ref(), raw)
    assert pd.elements[0].text == "emoji 🎉 CJK 你好"


def test_parser_version_stable_and_stamped() -> None:
    parser = _parser()
    assert parser.parser_version.startswith("trafilatura:")
    assert parser.parser_version.endswith(":B=0")
    pd = parser.parse(_ref(), b"<p>hi</p>")
    assert pd.parser_version == parser.parser_version
    assert _parser(boilerplate=True).parser_version.endswith(":B=1")
```

Append to `tests/unit/parsers/test_builtin_parsers.py` (mirroring the TXT block):

```python
import open_rag.parsers.html  # noqa: F401  -- triggers @register on import (no heavy deps)

from open_rag.config.models import HtmlParserConfig
from open_rag.parsers.html import HTMLParser


def test_html_registered_on_default_registry() -> None:
    assert "html" in default_registry.names("parser")


def test_html_exposes_config_model() -> None:
    assert HTMLParser.__config_model__ is HtmlParserConfig


def test_html_module_imports_without_parsers_extra() -> None:
    import importlib

    import open_rag.parsers.html as html_mod

    importlib.reload(html_mod)
    assert html_mod.HTMLParser.__config_model__ is HtmlParserConfig


def test_build_html_from_raw_config() -> None:
    pytest.importorskip("trafilatura", reason="HTMLParser needs the [parsers] extra")
    parser = default_registry.build("parser", "html", {"type": "html"})
    import open_rag.parsers.html as html_mod

    assert isinstance(parser, html_mod.HTMLParser)
    assert parser.parser_version.startswith("trafilatura:")
```

- [ ] **Step 3: Run all new tests to verify they fail**

Run: `pytest tests/unit/parsers/test_html.py tests/unit/parsers/test_builtin_parsers.py tests/contracts/test_html_parser_contract.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'open_rag.parsers.html'`.

- [ ] **Step 4: Implement `HTMLParser`**

```python
"""``HTMLParser`` — hybrid trafilatura + bs4 HTML parser plugin (M5c, user-approved).

trafilatura ``bare_extraction(with_metadata=True)`` supplies document metadata
(title/author/sitename/language/date) — non-``None`` values land in
``ParsedDocument.metadata``. bs4/lxml walks a pruned DOM to build structured
elements (heading/text/list/code/table) with a heading stack, mirroring
``markdown.py``'s semantics so the section chunker (M7) gets real structure —
the approved deviation from plan.md's trafilatura-only sketch (trafilatura
flattens headings/tables into plain text).

``include_boilerplate=False`` (default) decomposes known boilerplate tags and
prefers ``<main>``/``<article>`` as the content root; ``True`` keeps everything
and roots at ``<body>``. Decoding goes through the shared ``decode_bytes`` helper
(edges 2.4/2.5/2.14); empty HTML is a valid empty document (markdown 2.1 rule).

Deterministic: fixed lxml tree, fixed tag tables, no network. Inline markup at
block level (a bare ``<span>`` beside text inside a ``<div>``) is emitted as its
own text element rather than merged — simple, deterministic, content-preserving.
Nested tables count their inner rows inside the outer cell text (documented
limitation). Self-registers as ``parser: html``; all third-party imports lazy.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as _pkg_version
from typing import Any

from pydantic import BaseModel

from open_rag.config.models import HtmlParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument, TableData
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

__all__ = ["HTMLParser"]

_PARSER_VERSION = "trafilatura:{tver}:bs4:{bver}:B={boilerplate}"

_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
# Decomposed when include_boilerplate=False (edge: boilerplate removal).
_PRUNE_TAGS = (
    "script", "style", "nav", "header", "footer", "aside", "noscript",
    "form", "template", "iframe", "svg", "button",
)
_MISSING = "HTMLParser requires trafilatura + beautifulsoup4 — install with: pip install 'open-rag[parsers]'"


def _pkg(name: str) -> str:
    try:
        return _pkg_version(name)
    except PackageNotFoundError:  # pragma: no cover - lib present if we ever get here
        return "?"


@register("parser", "html", config_model=HtmlParserConfig)
class HTMLParser(Parser):
    """Hybrid trafilatura-metadata + bs4-structure HTML parser."""

    __config_model__: type[BaseModel] = HtmlParserConfig

    def __init__(self, cfg: HtmlParserConfig) -> None:
        self._cfg = cfg
        self._version = _PARSER_VERSION.format(
            tver=_pkg("trafilatura"),
            bver=_pkg("beautifulsoup4"),
            boilerplate=int(cfg.include_boilerplate),
        )

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from open_rag.parsers._encoding import decode_bytes

        html = decode_bytes(raw, ref.path)
        soup = self._soup(html)
        if not self._cfg.include_boilerplate:
            for tag in soup.find_all(_PRUNE_TAGS):
                tag.decompose()
        root = self._content_root(soup)
        elements: list[Element] = []
        toc: list[dict[str, Any]] = []
        _walk(root, ref.path, [], elements, toc)
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=elements,
            toc=toc or None,
            is_complete=True,
            metadata=self._metadata(html),
        )

    @staticmethod
    def _soup(html: str) -> Any:
        try:
            from bs4 import BeautifulSoup
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc
        return BeautifulSoup(html, "lxml")

    def _content_root(self, soup: Any) -> Any:
        if not self._cfg.include_boilerplate:
            for name in ("main", "article"):
                found = soup.find(name)
                if found is not None:
                    return found
        return soup.body or soup

    @staticmethod
    def _metadata(html: str) -> dict[str, Any]:
        """Best-effort trafilatura metadata; absent fields are dropped, never None."""
        try:
            from trafilatura import bare_extraction
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc
        doc = bare_extraction(html, with_metadata=True, include_comments=False)
        if doc is None:
            # Verified against trafilatura 2.2.0: bare_extraction returns None for
            # empty or too-thin HTML — no metadata is not an error.
            return {}
        meta: dict[str, Any] = {}
        for key, value in (
            ("title", doc.title),
            ("author", doc.author),
            ("sitename", doc.sitename),
            ("language", doc.language),
        ):
            if value:
                meta[key] = value
        if doc.date is not None:
            meta["date"] = doc.date.isoformat() if hasattr(doc.date, "isoformat") else str(doc.date)
        return meta


# (stack entries are (level, text, element_id); shared across the recursion)
def _meta(stack: list[tuple[int, str, str]], source: str) -> ElementMetadata:
    return ElementMetadata(
        source=source,
        section=stack[-1][1] if stack else None,
        heading_path=[s[1] for s in stack],
        parent_id=stack[-1][2] if stack else None,
    )


def _walk(
    node: Any,
    source: str,
    stack: list[tuple[int, str, str]],
    elements: list[Element],
    toc: list[dict[str, Any]],
) -> None:
    """Document-order walk: known block tags emit elements, everything else recurses."""
    for child in node.children:
        name = getattr(child, "name", None)
        if name is None:  # bare text directly inside a container
            text = str(child).strip()
            if text:
                elements.append(
                    Element(
                        element_id=f"e{len(elements)}",
                        kind="text",
                        text=text,
                        metadata=_meta(stack, source),
                    )
                )
        elif name in _HEADING_TAGS:
            level = _HEADING_TAGS[name]
            text = child.get_text(" ", strip=True)
            eid = f"e{len(elements)}"
            while stack and stack[-1][0] >= level:
                stack.pop()
            elements.append(
                Element(
                    element_id=eid,
                    kind="heading",
                    text=text,
                    metadata=ElementMetadata(
                        source=source,
                        section=text,
                        heading_path=[s[1] for s in stack] + [text],
                        heading_level=level,
                        parent_id=stack[-1][2] if stack else None,
                    ),
                    level=level,
                )
            )
            toc.append({"level": level, "text": text})
            stack.append((level, text, eid))
        elif name == "p":
            text = child.get_text(" ", strip=True)
            if text:
                elements.append(
                    Element(
                        element_id=f"e{len(elements)}",
                        kind="text",
                        text=text,
                        metadata=_meta(stack, source),
                    )
                )
        elif name == "pre":
            elements.append(
                Element(
                    element_id=f"e{len(elements)}",
                    kind="code",
                    text=child.get_text(),  # verbatim, whitespace-significant
                    metadata=_meta(stack, source),
                )
            )
        elif name in ("ul", "ol"):
            items = [li.get_text(" ", strip=True) for li in child.find_all("li", recursive=False)]
            if any(items):
                elements.append(
                    Element(
                        element_id=f"e{len(elements)}",
                        kind="list",
                        text="\n".join(items),
                        metadata=_meta(stack, source),
                    )
                )
        elif name == "table":
            _table_element(child, stack, source, elements)
        else:  # div/section/blockquote/figure/... — keep descending
            _walk(child, source, stack, elements, toc)


def _table_element(
    node: Any,
    stack: list[tuple[int, str, str]],
    source: str,
    elements: list[Element],
) -> None:
    rows = [
        [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
        for tr in node.find_all("tr")
    ]
    rows = [r for r in rows if r]
    if not rows:
        return
    caption = node.find("caption")
    elements.append(
        Element(
            element_id=f"e{len(elements)}",
            kind="table",
            text="\n".join(" | ".join(r) for r in rows),
            metadata=_meta(stack, source),
            table=TableData(
                rows=rows,
                caption=caption.get_text(" ", strip=True) if caption else None,
            ),
        )
    )
```

Three implementation notes:
- `soup.find_all(_PRUNE_TAGS)` with a tuple is the bs4 multi-name form — correct.
- The `test_boilerplate_kept_when_configured` expectation "Nav junk in texts" holds because with `include_boilerplate=True` the root is `<body>` (no pruning, no main/article preference) and the nav links' text becomes a bare-text element.
- `bare_extraction` **returns `None`** (not a Document) for empty or too-thin HTML — verified on trafilatura 2.2.0, even `<p>hi</p>` yields `None`. The `_metadata` guard turns that into `{}`; without it, empty-HTML parsing would crash in `doc.title`.

- [ ] **Step 5: Add mypy overrides, then run all new tests**

In `pyproject.toml`, extend the existing override (do not add a new block):

```toml
[[tool.mypy.overrides]]
module = [
  "docling.*",
  "docling_core.*",
  "charset_normalizer.*",
  "trafilatura.*",
  "bs4.*",
  "docx.*",
]
ignore_missing_imports = true
```

(`docx.*` is pre-added for Task 4; harmless if Task 4 hasn't run yet.)

Run: `pytest tests/unit/parsers/test_html.py tests/unit/parsers/test_builtin_parsers.py tests/contracts/test_html_parser_contract.py -v`
Expected: all PASS. If `test_trafilatura_metadata_captured` fails because trafilatura returns `None` author/title on this exact document, adjust the fixture (keep `<meta name="author">` — it is the stable extraction path) rather than the assertion.

- [ ] **Step 6: Lint gates**

Run: `ruff check src/open_rag tests && ruff format --check src/open_rag tests && mypy src/open_rag`
Expected: clean.

- [ ] **Step 7: Commit**

```bash
git add src/open_rag/parsers/html.py tests/contracts/test_html_parser_contract.py tests/unit/parsers/test_html.py tests/unit/parsers/test_builtin_parsers.py pyproject.toml
git commit -m "feat(M5c): HTMLParser — trafilatura metadata + bs4 structure (hybrid)"
```

---

### Task 4: `DocxParser`

**Files:**
- Create: `src/open_rag/parsers/docx.py`
- Create: `tests/contracts/test_docx_parser_contract.py`
- Create: `tests/unit/parsers/test_docx.py`
- Modify: `tests/unit/parsers/test_builtin_parsers.py` (append DOCX registration tests)

**Interfaces:**
- Consumes: `Parser` ABC, `DocxParserConfig` (`include_tables: bool = True`), `DocumentRef`/`Element`/`ElementMetadata`/`TableData`/`ParsedDocument`, `open_rag.parsers.errors.{CorruptDocumentError, EmptyDocumentError}`.
- Produces: `DocxParser` registered as `parser:docx`. Elements in body order: `heading` (styles matching `Heading (\d)`), `text` (other non-empty paragraphs), `table` (`TableData.rows`; skipped when `include_tables=False`). `page_number` on each element = synthetic page (1-based, incremented at each `w:br[@w:type="page"]`); `ParsedDocument.metadata["num_pages"]` = final count. Garbage bytes → `CorruptDocumentError`; valid package with zero extractable content → `EmptyDocumentError`.

- [ ] **Step 1: Write the failing contract suite**

The shared `ParserContract` reads `self.sample_bytes` as a **class attribute**; a docx must be built with python-docx, so skip the whole module without the lib and build the sample bytes in a module-level helper (verified shape: `Document().add_paragraph("hello")` saved to `BytesIO`).

```python
"""Contract suite for ``DocxParser`` (M5c). Subclasses the shared ``ParserContract``."""

from __future__ import annotations

from io import BytesIO

import pytest

docx = pytest.importorskip("docx", reason="DocxParser needs the [parsers] extra")  # noqa: F841

from open_rag.config.models import DocxParserConfig  # noqa: E402
from open_rag.parsers.docx import DocxParser  # noqa: E402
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
```

(`sample_bytes` is evaluated at class-creation time, which runs after the module-level `importorskip` — the whole module skips in a docx-less CI.)

- [ ] **Step 2: Write the failing unit tests**

```python
"""Unit tests for ``DocxParser`` (M5c; edges 2.4/2.14/2.15 + synthetic pages)."""

from __future__ import annotations

import io
import zipfile
from io import BytesIO

import pytest

docx = pytest.importorskip("docx", reason="DocxParser needs the [parsers] extra")  # noqa: F841
from docx import Document  # noqa: E402
from docx.enum.text import WD_BREAK  # noqa: E402
from docx.table import Table  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402

from open_rag.config.models import DocxParserConfig  # noqa: E402
from open_rag.core import DocumentRef  # noqa: E402
from open_rag.parsers.docx import DocxParser  # noqa: E402
from open_rag.parsers.errors import CorruptDocumentError, EmptyDocumentError  # noqa: E402


def _ref() -> DocumentRef:
    return DocumentRef(doc_id="d1", path="/d.docx", size=0, mtime=0.0, ctime=0.0, content_hash="rawhash")


def _parser(tables: bool = True) -> DocxParser:
    return DocxParser(DocxParserConfig(include_tables=tables))


def _doc_bytes(build) -> bytes:
    document = Document()
    build(document)
    buf = BytesIO()
    document.save(buf)
    return buf.getvalue()


def _rich_doc(document: Document) -> None:
    document.add_heading("Title Heading", level=1)
    document.add_paragraph("Body para.")
    document.add_heading("Sub", level=2)
    document.add_paragraph("Second para.")
    table = document.add_table(rows=2, cols=2)
    for row, cells in enumerate((("a", "b"), ("c", "d"))):
        for col, text in cells:
            table.cell(row, col).text = text
    document.add_paragraph("After break.")


def test_structure_kinds_and_order() -> None:
    pd = _parser().parse(_ref(), _doc_bytes(_rich_doc))
    assert [e.kind for e in pd.elements] == ["heading", "text", "heading", "text", "table", "text"]


def test_heading_stack_semantics() -> None:
    pd = _parser().parse(_ref(), _doc_bytes(_rich_doc))
    h1, t1, h2, t2 = pd.elements[0], pd.elements[1], pd.elements[2], pd.elements[3]
    assert h1.level == 1 and h1.metadata.heading_path == ["Title Heading"]
    assert t1.metadata.section == "Title Heading"
    assert t1.metadata.parent_id == h1.element_id
    assert h2.metadata.heading_path == ["Title Heading", "Sub"]
    assert t2.metadata.section == "Sub"


def test_table_rows_extracted() -> None:
    pd = _parser().parse(_ref(), _doc_bytes(_rich_doc))
    assert pd.elements[4].table is not None
    assert pd.elements[4].table.rows == [["a", "b"], ["c", "d"]]


def test_tables_skipped_when_configured() -> None:
    pd = _parser(tables=False).parse(_ref(), _doc_bytes(_rich_doc))
    assert all(e.kind != "table" for e in pd.elements)


def test_synthetic_page_numbers_at_explicit_breaks() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("Before.")
        p = document.add_paragraph()
        p.add_run().add_break(WD_BREAK.PAGE)  # explicit page break paragraph
        document.add_paragraph("After.")

    pd = _parser().parse(_ref(), _doc_bytes(build))
    assert [e.metadata.page_number for e in pd.elements] == [1, 2]
    assert pd.metadata["num_pages"] == 2


def test_empty_break_paragraph_not_emitted() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("Before.")
        document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
        document.add_paragraph("After.")

    pd = _parser().parse(_ref(), _doc_bytes(build))
    assert [e.text for e in pd.elements] == ["Before.", "After."]


def test_garbage_bytes_raise_corrupt() -> None:
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), b"not a docx at all")


def test_zip_but_not_docx_raises_corrupt() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("not-docx.txt", "hello")
    with pytest.raises(CorruptDocumentError):
        _parser().parse(_ref(), buf.getvalue())


def test_contentless_docx_raises_empty() -> None:
    with pytest.raises(EmptyDocumentError):
        _parser().parse(_ref(), _doc_bytes(lambda document: None))


def test_unicode_emoji_cjk_preserved() -> None:
    def build(document: Document) -> None:
        document.add_paragraph("emoji 🎉 CJK 你好 RTL مرحبا")

    pd = _parser().parse(_ref(), _doc_bytes(build))
    assert pd.elements[0].text == "emoji 🎉 CJK 你好 RTL مرحبا"


def test_parser_version_stable_and_stamped() -> None:
    parser = _parser()
    assert parser.parser_version.startswith("python-docx:")
    assert parser.parser_version.endswith(":T=1")
    pd = parser.parse(_ref(), _doc_bytes(_rich_doc))
    assert pd.parser_version == parser.parser_version
    assert _parser(tables=False).parser_version.endswith(":T=0")
```

Append to `tests/unit/parsers/test_builtin_parsers.py` (mirroring the TXT/HTML blocks):

```python
import open_rag.parsers.docx  # noqa: F401  -- triggers @register on import (no heavy deps)

from open_rag.config.models import DocxParserConfig
from open_rag.parsers.docx import DocxParser


def test_docx_registered_on_default_registry() -> None:
    assert "docx" in default_registry.names("parser")


def test_docx_exposes_config_model() -> None:
    assert DocxParser.__config_model__ is DocxParserConfig


def test_docx_module_imports_without_parsers_extra() -> None:
    import importlib

    import open_rag.parsers.docx as docx_mod

    importlib.reload(docx_mod)
    assert docx_mod.DocxParser.__config_model__ is DocxParserConfig


def test_build_docx_from_raw_config() -> None:
    pytest.importorskip("docx", reason="DocxParser needs the [parsers] extra")
    parser = default_registry.build("parser", "docx", {"type": "docx"})
    import open_rag.parsers.docx as docx_mod

    assert isinstance(parser, docx_mod.DocxParser)
    assert parser.parser_version.startswith("python-docx:")
```

- [ ] **Step 3: Run all new tests to verify they fail**

Run: `pytest tests/unit/parsers/test_docx.py tests/unit/parsers/test_builtin_parsers.py tests/contracts/test_docx_parser_contract.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'open_rag.parsers.docx'`.

- [ ] **Step 4: Implement `DocxParser`**

```python
"""``DocxParser`` — python-docx parser plugin (M5c).

``iter_inner_content()`` walks the body in document order, yielding
``Paragraph``/``Table`` alternation (headings, body text, tables stay interleaved).
``Heading N`` styles become ``kind="heading"`` with a heading stack; other
non-empty paragraphs become ``text``; tables become ``TableData`` grids when
``include_tables`` is on.

Synthetic pages (user-approved design): python-docx cannot see Word's rendered
pagination, so ``page_number`` starts at 1 and increments at each *explicit* page
break (``w:br[@w:type="page"]``). Real page count is usually higher — approximate
by construction, and only used as best-effort metadata.

Binary-format asymmetry (approved): structurally-valid-but-contentless docx
raises ``EmptyDocumentError`` (PDF rule); unreadable bytes (not a zip / not an
OPC package) raise ``CorruptDocumentError`` (edge 2.4). Deterministic (2.15/2.14):
fixed style-name matching, no wall-clock values. Self-registers as
``parser: docx``; the python-docx import is lazy (skeleton-safe).
"""

from __future__ import annotations

import re
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from io import BytesIO
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from open_rag.config.models import DocxParserConfig
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument, TableData
from open_rag.interfaces.parser import Parser
from open_rag.registry.registry import register

if TYPE_CHECKING:  # typing only — no python-docx import at module level (skeleton rule)
    from docx import Document as _DocxDocument  # noqa: N813

__all__ = ["DocxParser"]

_PARSER_VERSION = "python-docx:{libver}:T={tables}"
_HEADING_STYLE = re.compile(r"Heading (\d+)$")
_MISSING = "DocxParser requires python-docx — install with: pip install 'open-rag[parsers]'"


@register("parser", "docx", config_model=DocxParserConfig)
class DocxParser(Parser):
    """python-docx-backed DOCX parser with synthetic page numbers."""

    __config_model__: type[BaseModel] = DocxParserConfig

    def __init__(self, cfg: DocxParserConfig) -> None:
        self._cfg = cfg
        try:
            lib_version = _pkg_version("python-docx")
        except PackageNotFoundError:  # pragma: no cover - lib present if we ever get here
            lib_version = "?"
        self._version = _PARSER_VERSION.format(libver=lib_version, tables=int(cfg.include_tables))

    @property
    def parser_version(self) -> str:
        return self._version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        from open_rag.parsers.errors import CorruptDocumentError, EmptyDocumentError

        try:
            from docx import Document
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(_MISSING) from exc
        try:
            document: _DocxDocument = Document(BytesIO(raw))
            items = list(document.iter_inner_content())
        except Exception as exc:
            raise CorruptDocumentError(f"{ref.path}: not a readable .docx: {exc}") from exc

        elements: list[Element] = []
        toc: list[dict[str, Any]] = []
        # Heading stack: (level, text, element_id) — same semantics as markdown.py.
        stack: list[tuple[int, str, str]] = []
        page = 1
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        for item in items:
            if isinstance(item, Paragraph):
                this_page = page
                page += _page_breaks(item)
                text = item.text
                if not text.strip():
                    continue
                level = _heading_level(item)
                eid = f"e{len(elements)}"
                if level is None:
                    elements.append(
                        Element(
                            element_id=eid,
                            kind="text",
                            text=text,
                            metadata=_stack_meta(stack, ref.path, page_number=this_page),
                        )
                    )
                    continue
                while stack and stack[-1][0] >= level:
                    stack.pop()
                elements.append(
                    Element(
                        element_id=eid,
                        kind="heading",
                        text=text,
                        metadata=ElementMetadata(
                            source=ref.path,
                            section=text,
                            heading_path=[s[1] for s in stack] + [text],
                            heading_level=level,
                            parent_id=stack[-1][2] if stack else None,
                            page_number=this_page,
                        ),
                        level=level,
                    )
                )
                toc.append({"level": level, "text": text})
                stack.append((level, text, eid))
            elif isinstance(item, Table) and self._cfg.include_tables:
                rows = [[cell.text for cell in row.cells] for row in item.rows]
                if any(any(c.strip() for c in r) for r in rows):
                    elements.append(
                        Element(
                            element_id=f"e{len(elements)}",
                            kind="table",
                            text="\n".join(" | ".join(r) for r in rows),
                            metadata=_stack_meta(stack, ref.path, page_number=page),
                            table=TableData(rows=rows),
                        )
                    )

        if not elements:
            raise EmptyDocumentError(f"{ref.path}: parsed successfully but contains no extractable content")
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self._version,
            content_hash=ref.content_hash,
            elements=elements,
            toc=toc or None,
            is_complete=True,
            metadata={"num_pages": page},
        )


def _page_breaks(paragraph: Any) -> int:
    """Explicit page breaks inside this paragraph (python-docx oxml xpath, 'w:' is pre-registered)."""
    return len(paragraph._p.xpath('.//w:br[@w:type="page"]'))  # noqa: SLF001


def _heading_level(paragraph: Any) -> int | None:
    """Heading level from the style name (``Heading N``), else ``None`` (plain paragraph)."""
    name = getattr(paragraph.style, "name", "") or ""
    match = _HEADING_STYLE.match(name)
    return int(match.group(1)) if match else None


def _stack_meta(
    stack: list[tuple[int, str, str]], source: str, page_number: int
) -> ElementMetadata:
    return ElementMetadata(
        source=source,
        section=stack[-1][1] if stack else None,
        heading_path=[s[1] for s in stack],
        parent_id=stack[-1][2] if stack else None,
        page_number=page_number,
    )
```

Implementation notes:
- `paragraph._p.xpath` is python-docx's supported lxml-xpath surface on oxml elements; `SLF001` is suppressed with that one inline `# noqa` (private access is inherent to break counting).
- Heading styles resolve via `paragraph.style.name` (built-in docs use ``Heading 1``…``Heading 9``; the `$` anchor rejects e.g. ``Heading 2 Char``). Custom-named styles mapping to heading levels are out of scope for M5c.
- `_cfg.include_tables=False` skips table items entirely — tables vanish from `elements` (they are not re-emitted as text; that keeps `parser_version` honest about output shape).

- [ ] **Step 5: Run all new tests to verify they pass**

Run: `pytest tests/unit/parsers/test_docx.py tests/unit/parsers/test_builtin_parsers.py tests/contracts/test_docx_parser_contract.py -v`
Expected: all PASS.

- [ ] **Step 6: Lint gates**

Run: `ruff check src/open_rag tests && ruff format --check src/open_rag tests && mypy src/open_rag`
Expected: clean.

- [ ] **Step 7: Commit**

```bash
git add src/open_rag/parsers/docx.py tests/contracts/test_docx_parser_contract.py tests/unit/parsers/test_docx.py tests/unit/parsers/test_builtin_parsers.py
git commit -m "feat(M5c): DocxParser — iter_inner_content order, heading stack, synthetic pages"
```

---

### Task 5: Docs, edge-case registry, and the full verification loop

**Files:**
- Modify: `docs/phase-1/edge-cases.md` (§2 rows 2.4, 2.5, 2.14, 2.15 + notes)
- Modify: `docs/phase-1/progress.md` (M5c milestone status, issues, exit-gate)
- Modify: `docs/phase-1/plan.md` (M5c section: hybrid wording + TXT/DOCX decisions)
- Modify: `PROGRESS.md` (one-line summary + decisions log)

**Interfaces:**
- Consumes: everything from Tasks 1–4.
- Produces: documentation truth. No code.

- [ ] **Step 1: Update `docs/phase-1/edge-cases.md`**

- Row 2.4: status → `passing for PDF (M5b) + HTML/DOCX/TXT (M5c: NUL sniff / BadZipFile → CorruptDocumentError)`; test names now include `test_binary_blob_raises_corrupt` (all three unit suites) and `test_garbage_bytes_raise_corrupt`/`test_zip_but_not_docx_raises_corrupt` (docx).
- Row 2.5: status → `passing (M5c: charset-normalizer via parsers/_encoding.py; latin-1/cp1250 ambiguity accepted)`. Keep the existing "RTL extraction deferred" note.
- Row 2.14: add M5c parsers to the status (e.g. `passing (M5a/M5b; M5c: html/txt/docx unicode+emoji+CJK preserved)`), listing `test_unicode_emoji_cjk_rtl_preserved` etc.
- Row 2.15: note the M5c parsers inherit the double-parse contract via their `ParserContract` suites.

- [ ] **Step 2: Update `docs/phase-1/plan.md` M5c section to match the approved design**

Replace the `**Interfaces:**` paragraph of "Task M5c" with the hybrid truth (keep it to the same 3-line density as siblings):

> **Interfaces:** Consumes `Parser`. Produces `HTMLParser` (hybrid: trafilatura `bare_extraction(with_metadata=True)` for metadata + bs4/lxml structural walk with heading stack and boilerplate pruning — user-approved deviation from trafilatura-only, which flattens structure), `DocxParser` (python-docx `iter_inner_content()` + `Heading N` styles + synthetic `page_number` at explicit `w:br[@w:type="page"]`), `TxtParser` (shared `parsers/_encoding.py` charset-normalizer decode; blank-line paragraph elements). Shared: `parsers/_encoding.py` (`decode_bytes`).

- [ ] **Step 3: Update `docs/phase-1/progress.md`**

Add an M5c section: status (complete), what was built (three parsers + shared decode helper), issues faced (any real ones — e.g. trafilatura `with_metadata=True` being required for title/author; charset-normalizer latin-1→cp1250 ambiguity; the `BadZipFile` mapping), decisions (hybrid HTML, synthetic DOCX pages, TXT paragraphs, empty-input asymmetry), and tick the M5c line in the milestone checklist / exit gate.

- [ ] **Step 4: Update root `PROGRESS.md`**

One line in the status section ("M5c complete — HTML (hybrid trafilatura+bs4), DOCX (python-docx, synthetic pages), TXT (charset-normalizer paragraphs); all pass ParserContract") and up to three decision-log entries (hybrid HTML; synthetic DOCX pages; encoding-detection ambiguity accepted). Do not duplicate the per-milestone detail.

- [ ] **Step 5: Full verification loop (the completion gate)**

```bash
# full suite with the [parsers] extra installed (this venv has it)
pytest
# lint + types
ruff check .
ruff format --check .
mypy src/open_rag
```

Expected: full `pytest` green (HTML/DOCX/TXT suites run here; nothing skipped except pre-existing skips), lint and mypy clean.

Then simulate CI's dev-only install (memory: CI installs `[dev]` only):

```bash
python -m venv /tmp/m5c-dev-venv
/tmp/m5c-dev-venv/bin/pip install -e ".[dev]"
/tmp/m5c-dev-venv/bin/python -m pytest tests/unit tests/contracts
/tmp/m5c-dev-venv/bin/python -m mypy src/open_rag
```

Expected: parser tests `skip` (importorskip), registration/module-import tests PASS (lazy imports proved), mypy clean (overrides proved). Remove the temp venv afterward (`rm -rf /tmp/m5c-dev-venv`).

- [ ] **Step 6: Verify no leftover markers**

Run: `grep -rn "TODO\|FIXME\|xfail" src/open_rag/parsers/ tests/unit/parsers/ tests/contracts/`
Expected: no hits in the M5c-touched files (pre-existing hits elsewhere are out of scope).

- [ ] **Step 7: Commit**

```bash
git add docs/phase-1/edge-cases.md docs/phase-1/progress.md docs/phase-1/plan.md PROGRESS.md
git commit -m "docs(M5c): M5c complete — progress, edge-case statuses, hybrid-HTML decision"
```

---

## Verification (end-to-end, after Task 5)

1. `pytest` — full suite green in the parser-enabled venv.
2. `pytest tests/contracts -m contract -v` — all five parser contract suites pass (fake, markdown, pdf, html, docx, txt).
3. `ruff check . && ruff format --check . && mypy src/open_rag` — clean.
4. Dev-only venv (CI simulation): parser tests skip cleanly; `open_rag.parsers.{html,docx,txt}` still import and self-register (proves lazy-import rule); mypy clean.
5. Registry sanity: `python -c "import open_rag.parsers.html, open_rag.parsers.docx, open_rag.parsers.txt; from open_rag.registry.registry import default_registry; print(sorted(default_registry.names('parser')))"` → `['docx', 'html', 'markdown', 'pdf', 'txt']` (plus any test fakes if registered — assert the five built-ins are present).