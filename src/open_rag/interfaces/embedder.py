"""Embedder interface — produce ``Vector``s for chunk texts.

``embed`` is async. The contract: ``[]`` input → ``[]`` output (no API
call); ``len(out) == len(texts)``; every ``Vector.embed_dims == dim`` and
``Vector.embed_model == model_version``. Hosted APIs are not
byte-deterministic (Decision C) — vectors compare by cosine-with-tolerance;
Ollama local is deterministic. ``OllamaEmbedder`` (M8, primary) and
``OpenAIEmbedder`` (M8, interface proof) subclass this;
``EmbeddingDimensionError`` is defined in M8, not here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from open_rag.core import Vector
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["Embedder", "EmbedderProtocol"]


class Embedder(ABC):
    """Internal ABC for embedders. Built-in embedders subclass this."""

    @property
    @abstractmethod
    def model_version(self) -> str: ...

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[Vector]: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, Embedder, ("model_version", "dim", "embed"))


@runtime_checkable
class EmbedderProtocol(Protocol):
    """Public structural protocol — third-party embedders satisfy this without importing the ABC."""

    @property
    def model_version(self) -> str: ...

    @property
    def dim(self) -> int: ...

    async def embed(self, texts: list[str]) -> list[Vector]: ...
