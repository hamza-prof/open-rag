"""VectorStore interface — persist vectors + payloads and run queries.

All mutating/query methods are async. Contract: idempotent upsert by id;
``delete`` of missing ids is a no-op; ``ensure_collection`` gates dimension +
model (raises on mismatch — the store is where dim drift is caught,
impl-plan §9.6); ``query`` returns ≤ ``top_k`` results with scores normalized
to [0, 1] **at the store layer** (Qdrant COSINE returns [-1, 1]; normalized
via ``(s + 1) / 2``). M9 (``QdrantVectorStore``) adds the janitor/indexing
surface: ``delete_by_filter`` (M10 purge path, returns the count deleted),
``set_payload`` (M10 moved-doc zero-embed path), and ``list_ids`` (M10 janitor
orphan scan, scroll-convention pagination). The canonical ``Filter`` DSL
(Qdrant-shaped: ``must``/``must_not``/``should`` of ``{"field", "match"}`` /
``{"field", "range"}`` conditions) is transpiled per backend.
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

    @abstractmethod
    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        """Delete all points matching the canonical filter (``None`` = match-all).

        Returns the number of points deleted. M10 janitor/purge path.
        """
        ...

    @abstractmethod
    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        """Merge ``payload`` into the payloads of the given points.

        ``ids`` are chunk_ids; the store maps to point ids internally. Missing ids are a
        no-op. M10 moved-doc zero-embed path.
        """
        ...

    @abstractmethod
    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        """Return a page of stored chunk_ids plus the next offset (``None`` = end).

        ``offset`` is the last id of the previous page (scroll convention). M10 janitor
        orphan scan.
        """
        ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(
            cls,
            VectorStore,
            (
                "ensure_collection",
                "upsert",
                "delete",
                "query",
                "delete_by_filter",
                "set_payload",
                "list_ids",
            ),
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

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int: ...

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None: ...

    async def list_ids(
        self, limit: int, offset: str | None = None
    ) -> tuple[list[str], str | None]: ...
