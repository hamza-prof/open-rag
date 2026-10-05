"""Interface ABC + Protocol tests (M3).

Verifies the dual ABC/Protocol pattern: the ABC enforces concrete subclasses override every abstract
member at class-definition time (catches incomplete plugins early), the matching Protocol is
runtime-checkable, and a complete subclass passes `isinstance(x, Protocol)`.
"""

from __future__ import annotations

import pytest

from open_rag.core import Vector


def test_embedder_init_subclass_rejects_missing_override() -> None:
    from open_rag.interfaces.embedder import Embedder

    with pytest.raises(TypeError):

        class _BadEmbedder(Embedder):
            @property
            def model_version(self) -> str:
                return "x"

            @property
            def dim(self) -> int:
                return 8

            # `embed` missing -> TypeError at class definition (not at instantiation)


def test_embedder_complete_subclass_passes_protocol() -> None:
    from open_rag.interfaces.embedder import Embedder, EmbedderProtocol

    class _OkEmbedder(Embedder):
        @property
        def model_version(self) -> str:
            return "ok:0.1"

        @property
        def dim(self) -> int:
            return 4

        async def embed(self, texts: list[str]) -> list[Vector]:
            return [
                Vector(chunk_id="", values=[0.0] * 4, embed_dims=4, embed_model=self.model_version)
                for _ in texts
            ]

    e = _OkEmbedder()
    assert isinstance(e, EmbedderProtocol)
    assert e.dim == 4
    assert e.model_version == "ok:0.1"


def test_all_six_interfaces_expose_protocols() -> None:
    from open_rag.interfaces.chunker import ChunkerProtocol
    from open_rag.interfaces.embedder import EmbedderProtocol
    from open_rag.interfaces.metadata import MetadataExtractorProtocol
    from open_rag.interfaces.parser import ParserProtocol
    from open_rag.interfaces.source import DocumentSourceProtocol
    from open_rag.interfaces.store import VectorStoreProtocol

    for proto in (
        DocumentSourceProtocol,
        ParserProtocol,
        MetadataExtractorProtocol,
        ChunkerProtocol,
        EmbedderProtocol,
        VectorStoreProtocol,
    ):
        # runtime_checkable Protocols support isinstance against instances; the class itself
        # is a typing.Protocol subclass.
        assert hasattr(proto, "_is_runtime_protocol")


def test_vector_store_subclass_missing_new_method_is_rejected() -> None:
    from open_rag.interfaces.store import VectorStore

    with pytest.raises(TypeError):  # raised at class definition (enforce_overrides)

        class _MissingMethodStore(VectorStore):  # noqa: WPS431 -- test-only subclass
            async def ensure_collection(self, dim: int, model_version: str) -> None: ...
            async def upsert(self, vectors: list, payloads: list) -> None: ...
            async def delete(self, ids: list[str]) -> None: ...
            async def query(self, vector: list[float], top_k: int, *, filter=None) -> list: ...
            async def delete_by_filter(self, filter: dict | None) -> int: ...
            async def set_payload(self, ids: list[str], payload: dict) -> None: ...

            # list_ids deliberately missing
