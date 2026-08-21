"""Tests that the built-in parser plugins self-register on ``default_registry`` (M5a).

Mirrors ``tests/unit/sources/test_builtin_sources.py``: the ``@register`` decorator on
``MarkdownParser`` wires it onto ``default_registry`` at import time, and the class exposes
``__config_model__`` so entry-point discovery could also find it. These tests verify that wiring
end-to-end: the name is present, ``registry.build`` produces a working instance from a raw config
dict, and ``parser_version`` is the stable string stamped into every ``ParsedDocument``.
"""

from __future__ import annotations

import open_rag.parsers.markdown  # noqa: F401  -- triggers @register on import
from open_rag.config.models import MarkdownParserConfig
from open_rag.parsers.markdown import MarkdownParser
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
