"""Parser interface — convert raw document bytes into a ``ParsedDocument``.

Every parser stamps ``parser_version`` into the result (part of the
determinism contract, impl-plan §12). Concrete parsers (Markdown M5a,
PDF/Docling M5b, HTML/DOCX/TXT M5c) subclass ``Parser``; format-specific
errors (``EmptyDocumentError``/``PasswordProtectedError``) are defined in
M5, not here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from open_rag.core import DocumentRef, ParsedDocument
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["Parser", "ParserProtocol"]


class Parser(ABC):
    """Internal ABC for parsers. Built-in parsers subclass this."""

    @property
    @abstractmethod
    def parser_version(self) -> str: ...

    @abstractmethod
    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, Parser, ("parser_version", "parse"))


@runtime_checkable
class ParserProtocol(Protocol):
    """Public structural protocol — third-party parsers satisfy this without importing the ABC."""

    @property
    def parser_version(self) -> str: ...

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument: ...
