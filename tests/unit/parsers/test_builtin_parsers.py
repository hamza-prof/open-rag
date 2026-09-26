"""Tests that the built-in parser plugins self-register on ``default_registry`` (M5a).

Mirrors ``tests/unit/sources/test_builtin_sources.py``: the ``@register`` decorator on
``MarkdownParser`` wires it onto ``default_registry`` at import time, and the class exposes
``__config_model__`` so entry-point discovery could also find it. These tests verify that wiring
end-to-end: the name is present, ``registry.build`` produces a working instance from a raw config
dict, and ``parser_version`` is the stable string stamped into every ``ParsedDocument``.
"""

from __future__ import annotations

import open_rag.parsers.docx  # noqa: F401  -- triggers @register on import (no heavy deps)
import open_rag.parsers.html  # noqa: F401  -- triggers @register on import (no heavy deps)
import open_rag.parsers.markdown  # noqa: F401  -- triggers @register on import
import open_rag.parsers.pdf  # noqa: F401  -- triggers @register on import (docling-free module)
import open_rag.parsers.txt  # noqa: F401  -- triggers @register on import (no heavy deps)
from open_rag.config.models import (
    DocxParserConfig,
    HtmlParserConfig,
    MarkdownParserConfig,
    PdfParserConfig,
    TxtParserConfig,
)
from open_rag.parsers.docx import DocxParser
from open_rag.parsers.html import HTMLParser
from open_rag.parsers.markdown import MarkdownParser
from open_rag.parsers.pdf import PDFParser
from open_rag.parsers.txt import TxtParser
from open_rag.registry.registry import default_registry


def test_markdown_registered_on_default_registry() -> None:
    assert "markdown" in default_registry.names("parser")


def test_markdown_exposes_config_model() -> None:
    assert MarkdownParser.__config_model__ is MarkdownParserConfig


def test_build_markdown_from_raw_config() -> None:
    parser = default_registry.build("parser", "markdown", {"type": "markdown"})
    assert isinstance(parser, MarkdownParser)
    assert parser.parser_version == "markdown-it-py:0.1"


def test_build_markdown_frontmatter_disabled() -> None:
    parser = default_registry.build(
        "parser", "markdown", {"type": "markdown", "frontmatter": False}
    )
    assert isinstance(parser, MarkdownParser)


# M5b — PDFParser registers docling-free (lazy imports); building needs the [parsers] extra.


def test_pdf_registered_on_default_registry() -> None:
    assert "pdf" in default_registry.names("parser")


def test_pdf_exposes_config_model() -> None:
    assert PDFParser.__config_model__ is PdfParserConfig


def test_pdf_module_imports_without_docling() -> None:
    """Importing the module (and thus @register) must not require the [parsers] extra."""
    import importlib

    import open_rag.parsers.pdf as pdf_mod

    importlib.reload(pdf_mod)  # re-executes module top level incl. @register
    assert PDFParser.__config_model__ is PdfParserConfig


def test_build_pdf_from_raw_config() -> None:
    import pytest

    pytest.importorskip("docling", reason="PDF parser needs the [parsers] extra")
    parser = default_registry.build("parser", "pdf", {"type": "pdf"})
    # Resolve through the module: the reload test above re-executes the module and
    # re-registers a fresh class object, so the file-level `PDFParser` name can be stale.
    import open_rag.parsers.pdf as pdf_mod

    assert isinstance(parser, pdf_mod.PDFParser)
    assert parser.parser_version.startswith("docling:")


# M5c — TXT/HTML/DOCX register lib-free (lazy imports); building needs the [parsers] extra.


def test_txt_registered_on_default_registry() -> None:
    assert "txt" in default_registry.names("parser")


def test_txt_exposes_config_model() -> None:
    assert TxtParser.__config_model__ is TxtParserConfig


def test_txt_module_imports_without_parsers_extra() -> None:
    """Importing the module (and thus @register) must not require the [parsers] extra."""
    import importlib

    import open_rag.parsers.txt as txt_mod

    importlib.reload(txt_mod)  # re-executes module top level incl. @register
    assert txt_mod.TxtParser.__config_model__ is TxtParserConfig


def test_build_txt_from_raw_config() -> None:
    import pytest

    pytest.importorskip("charset_normalizer", reason="TxtParser needs the [parsers] extra")
    parser = default_registry.build("parser", "txt", {"type": "txt"})
    # Resolve through the module: the reload test above re-executes the module and
    # re-registers a fresh class object, so the file-level name can be stale.
    import open_rag.parsers.txt as txt_mod

    assert isinstance(parser, txt_mod.TxtParser)
    assert parser.parser_version.startswith("charset-normalizer:")


def test_html_registered_on_default_registry() -> None:
    assert "html" in default_registry.names("parser")


def test_html_exposes_config_model() -> None:
    assert HTMLParser.__config_model__ is HtmlParserConfig


def test_html_module_imports_without_parsers_extra() -> None:
    """Importing the module (and thus @register) must not require the [parsers] extra."""
    import importlib

    import open_rag.parsers.html as html_mod

    importlib.reload(html_mod)  # re-executes module top level incl. @register
    assert html_mod.HTMLParser.__config_model__ is HtmlParserConfig


def test_build_html_from_raw_config() -> None:
    import pytest

    pytest.importorskip("trafilatura", reason="HTMLParser needs the [parsers] extra")
    parser = default_registry.build("parser", "html", {"type": "html"})
    # Resolve through the module: the reload test above re-executes the module and
    # re-registers a fresh class object, so the file-level name can be stale.
    import open_rag.parsers.html as html_mod

    assert isinstance(parser, html_mod.HTMLParser)
    assert parser.parser_version.startswith("trafilatura:")


def test_docx_registered_on_default_registry() -> None:
    assert "docx" in default_registry.names("parser")


def test_docx_exposes_config_model() -> None:
    assert DocxParser.__config_model__ is DocxParserConfig


def test_docx_module_imports_without_parsers_extra() -> None:
    """Importing the module (and thus @register) must not require the [parsers] extra."""
    import importlib

    import open_rag.parsers.docx as docx_mod

    importlib.reload(docx_mod)  # re-executes module top level incl. @register
    assert docx_mod.DocxParser.__config_model__ is DocxParserConfig


def test_build_docx_from_raw_config() -> None:
    import pytest

    pytest.importorskip("docx", reason="DocxParser needs the [parsers] extra")
    parser = default_registry.build("parser", "docx", {"type": "docx"})
    # Resolve through the module: the reload test above re-executes the module and
    # re-registers a fresh class object, so the file-level name can be stale.
    import open_rag.parsers.docx as docx_mod

    assert isinstance(parser, docx_mod.DocxParser)
    assert parser.parser_version.startswith("python-docx:")
