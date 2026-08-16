"""VectorStore interface — persist vectors + payloads and run queries.

All mutating/query methods are async. Contract: idempotent upsert by id;
``delete`` of missing ids is a no-op; ``ensure_collection`` gates dimension +
model (raises on mismatch — the store is where dim drift is caught,
impl-plan §9.6); ``query`` returns ≤ ``top_k`` results with scores normalized
to [0, 1] **at the store layer** (Qdrant COSINE returns [-1, 1]; M9
normalizes via ``(s + 1) / 2``). ``QdrantVectorStore`` (M9) subclasses this;
the canonical ``Filter`` DSL transpile + payload indexes land in M9.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, runtime_checkable

from open_rag.core import ScoredDoc, Vector
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["VectorStore", "VectorStoreProtocol"]


class VectorStore(ABC):
    """Internal ABC for vector stores. Built-in stores subclass this."""

    @abstractmethod
    async def ensure_collection(self, dim: int, model_version: str) -> None: ...

    @abstractmethod
    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None: ...

    @abstractmethod
    async def delete(self, ids: list[str]) -> None: ...

    @abstractmethod
    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(
            cls,
            VectorStore,
            ("ensure_collection", "upsert", "delete", "query"),
        )


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Public structural protocol — third-party stores satisfy this without importing the ABC."""

    async def ensure_collection(self, dim: int, model_version: str) -> None: ...

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None: ...

    async def delete(self, ids: list[str]) -> None: ...

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]: ...
