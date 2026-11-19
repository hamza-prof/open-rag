"""``AutoParser`` — picks the parser for each document from its file extension.

``type: auto`` lets one folder mix Markdown, PDF, HTML, DOCX and TXT: the routes
(``AutoParserConfig.by_extension``, ext -> parser ``type``) are checked against the registry
at construction (an unknown parser name fails at startup, not mid-run), and each routed parser
is built lazily on first use and cached. Building lazily means a heavy parser (PDF/Docling) is
only ever constructed when a matching file actually shows up.

A document with no extension or an unrouted extension raises ``ParseError``, so the indexer
reports it per document and carries on with the rest.

Self-registers as ``parser: auto``; entry point ``openrag.parsers.auto``.
"""

from __future__ import annotations

from pathlib import PurePath

from pydantic import BaseModel

from open_rag.config.models import AutoParserConfig
from open_rag.core import DocumentRef, ParsedDocument
from open_rag.interfaces.parser import Parser
from open_rag.parsers.errors import ParseError
from open_rag.registry.registry import PluginRegistry, default_registry, register

__all__ = ["AutoParser"]


def _norm(ext: str) -> str:
    return ext.lower().lstrip(".")


@register("parser", "auto", config_model=AutoParserConfig)
class AutoParser(Parser):
    """Route each document to the parser registered for its file extension."""

    __config_model__: type[BaseModel] = AutoParserConfig

    def __init__(self, cfg: AutoParserConfig, *, registry: PluginRegistry | None = None) -> None:
        self._registry = registry if registry is not None else default_registry
        if registry is None:
            self._registry.load_plugins("parser")
        self._routes = {_norm(ext): name for ext, name in cfg.by_extension.items()}
        for name in set(self._routes.values()):
            self._registry.get("parser", name)  # KeyError now, not on the first matching file
        self._parsers: dict[str, Parser] = {}
        routes = ",".join(f"{ext}={name}" for ext, name in sorted(self._routes.items()))
        self._version = f"auto:0.1({routes})"

    @property
    def parser_version(self) -> str:
        return self._version

    @property
    def supported_extensions(self) -> list[str]:
        return sorted(self._routes)

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        ext = _norm(PurePath(ref.path).suffix)
        if not ext:
            raise ParseError(f"{ref.path}: no file extension — cannot pick a parser")
        name = self._routes.get(ext)
        if name is None:
            supported = ", ".join(self.supported_extensions)
            raise ParseError(f"{ref.path}: no parser for .{ext} (supported: {supported})")
        parser = self._parsers.get(name)
        if parser is None:
            parser = self._registry.build("parser", name, {})  # each config defaults its own type
            self._parsers[name] = parser
        return parser.parse(ref, raw)
