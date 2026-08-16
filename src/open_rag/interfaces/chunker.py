"""Chunker interface — split a ``ParsedDocument`` into ``Chunk``s.

M3 defines the **ABC surface only**: ``strategy``/``strategy_version``
abstractproperties + abstract ``chunk``. The shared normalize/hash/id
utilities already live in ``open_rag.core.ids`` and are *called* by concrete
chunkers in M7 — they are NOT re-implemented on ``BaseChunker`` here. M7 adds
the real util methods (``_make_chunk``, token counting) and the
``Recursive``/``Fixed``/``Section`` chunkers. ``SemanticChunker``
(non-deterministic) is deferred to Phase 1+/3.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from open_rag.core import Chunk, ParsedDocument
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["BaseChunker", "ChunkerProtocol"]


class BaseChunker(ABC):
    """Internal ABC for chunkers. Built-in chunkers subclass this."""

    @property
    @abstractmethod
    def strategy(self) -> str: ...

    @property
    @abstractmethod
    def strategy_version(self) -> str: ...

    @abstractmethod
    def chunk(self, parsed: ParsedDocument) -> list[Chunk]: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, BaseChunker, ("strategy", "strategy_version", "chunk"))


@runtime_checkable
class ChunkerProtocol(Protocol):
    """Public structural protocol — third-party chunkers satisfy this without importing the ABC."""

    @property
    def strategy(self) -> str: ...

    @property
    def strategy_version(self) -> str: ...

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]: ...
