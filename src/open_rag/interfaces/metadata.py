"""MetadataExtractor interface — derive metadata from a ``ParsedDocument``.

Contract: never raises on a well-formed ``ParsedDocument``; missing fields yield defaults/``None``;
idempotent (``extract(p) == extract(p)``). The ``default`` extractor (M6) subclasses this.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from open_rag.core import ParsedDocument
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["MetadataExtractor", "MetadataExtractorProtocol"]


class MetadataExtractor(ABC):
    """Internal ABC for metadata extractors. Built-in extractors subclass this."""

    @property
    @abstractmethod
    def extractor_version(self) -> str: ...

    @abstractmethod
    def extract(self, parsed: ParsedDocument) -> dict[str, Any]: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, MetadataExtractor, ("extractor_version", "extract"))


@runtime_checkable
class MetadataExtractorProtocol(Protocol):
    """Public structural protocol — third-party extractors satisfy it
    without importing the ABC."""

    @property
    def extractor_version(self) -> str: ...

    def extract(self, parsed: ParsedDocument) -> dict[str, Any]: ...
