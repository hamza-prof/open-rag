"""Unit tests for ``AutoParser`` — routes each document to a parser by file extension.

Edges: case-insensitive extensions, no extension, unknown extension, a route naming an
unregistered parser (fails at construction, not first use), sub-parsers built lazily (a heavy
parser like PDF is never constructed unless a PDF shows up) and cached.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from open_rag.config.models import AutoParserConfig, FakeParserConfig
from open_rag.core import DocumentRef, ParsedDocument
from open_rag.parsers.auto import AutoParser
from open_rag.parsers.errors import ParseError
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeParser


def _ref(path: str) -> DocumentRef:
    return DocumentRef(doc_id="d1", path=path, size=5, mtime=0.0, ctime=0.0, content_hash="h")


class _CountingParser(FakeParser):
    """FakeParser that records how many instances were built and tags its output."""

    built = 0

    def __init__(self, cfg: FakeParserConfig) -> None:
        super().__init__(cfg)
        type(self).built += 1


class _BoomCfg(BaseModel):
    type: str = "boom"


class _BoomParser(FakeParser):
    """Stands in for a heavy parser (PDF): constructing it must never happen unless needed."""

    def __init__(self, cfg: BaseModel) -> None:
        raise AssertionError("heavy parser constructed eagerly")


@pytest.fixture
def registry() -> PluginRegistry:
    _CountingParser.built = 0
    reg = PluginRegistry()
    reg.register("parser", "counting", _CountingParser, FakeParserConfig)
    reg.register("parser", "boom", _BoomParser, _BoomCfg)
    return reg


def _auto(registry: PluginRegistry, routes: dict[str, str]) -> AutoParser:
    return AutoParser(AutoParserConfig(by_extension=routes), registry=registry)


def test_routes_by_extension(registry: PluginRegistry) -> None:
    p = _auto(registry, {"md": "counting", "pdf": "boom"})
    out = p.parse(_ref("/docs/a.md"), b"hello")
    assert isinstance(out, ParsedDocument)
    assert out.doc_id == "d1"


def test_extension_match_is_case_insensitive(registry: PluginRegistry) -> None:
    p = _auto(registry, {"md": "counting"})
    assert p.parse(_ref("/docs/A.MD"), b"hello").doc_id == "d1"


def test_route_keys_accept_leading_dot_and_any_case(registry: PluginRegistry) -> None:
    p = _auto(registry, {".MD": "counting"})
    assert p.parse(_ref("/docs/a.md"), b"hello").doc_id == "d1"


def test_unknown_extension_raises_parse_error(registry: PluginRegistry) -> None:
    p = _auto(registry, {"md": "counting"})
    with pytest.raises(ParseError, match=r"\.png"):
        p.parse(_ref("/docs/img.png"), b"\x89PNG")


def test_no_extension_raises_parse_error(registry: PluginRegistry) -> None:
    p = _auto(registry, {"md": "counting"})
    with pytest.raises(ParseError, match="no file extension"):
        p.parse(_ref("/docs/Makefile"), b"all:")


def test_unregistered_parser_in_routes_fails_at_construction(registry: PluginRegistry) -> None:
    with pytest.raises(KeyError, match="nope"):
        _auto(registry, {"md": "nope"})


def test_sub_parsers_are_lazy(registry: PluginRegistry) -> None:
    # "boom" is routed but no .pdf is ever parsed -> it must never be constructed.
    p = _auto(registry, {"md": "counting", "pdf": "boom"})
    p.parse(_ref("/a.md"), b"x")
    assert _CountingParser.built == 1


def test_sub_parser_built_once_and_shared_across_extensions(registry: PluginRegistry) -> None:
    p = _auto(registry, {"md": "counting", "markdown": "counting"})
    p.parse(_ref("/a.md"), b"x")
    p.parse(_ref("/b.md"), b"y")
    p.parse(_ref("/c.markdown"), b"z")
    assert _CountingParser.built == 1


def test_parser_version_is_stable_and_reflects_routes(registry: PluginRegistry) -> None:
    a = _auto(registry, {"md": "counting", "pdf": "boom"})
    b = _auto(registry, {"pdf": "boom", "md": "counting"})  # same routes, other order
    c = _auto(registry, {"md": "counting"})
    assert a.parser_version == b.parser_version
    assert a.parser_version != c.parser_version
    assert a.parser_version.startswith("auto:")


def test_default_routes_cover_all_builtin_formats() -> None:
    routes = AutoParserConfig().by_extension
    for ext, name in {
        "md": "markdown",
        "markdown": "markdown",
        "pdf": "pdf",
        "html": "html",
        "htm": "html",
        "docx": "docx",
        "txt": "txt",
    }.items():
        assert routes[ext] == name


def test_supported_extensions(registry: PluginRegistry) -> None:
    p = _auto(registry, {".MD": "counting", "pdf": "boom"})
    assert p.supported_extensions == ["md", "pdf"]


def test_builds_from_default_registry_via_build() -> None:
    """Registered as ``auto``: the plugin model can build it from config alone."""
    from open_rag.registry.registry import default_registry

    default_registry.load_plugins("parser")
    parser = default_registry.build("parser", "auto", {"type": "auto"})
    assert isinstance(parser, AutoParser)
    assert parser.parse(_ref("/x.md"), b"# Title\n\nbody\n").doc_id == "d1"
