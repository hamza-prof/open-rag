"""Built-in store plugin wiring — mirrors the M7/M8 registration tests across all 7 stores.

``@register`` wiring, ``__config_model__``, ``registry.build`` from raw dict config,
skeleton-install module import (lazy SDK imports).
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest

from open_rag.config.models import (
    ChromaStoreConfig,
    LanceDBStoreConfig,
    MilvusStoreConfig,
    PgVectorStoreConfig,
    PineconeStoreConfig,
    QdrantStoreConfig,
    WeaviateStoreConfig,
)
from open_rag.registry.registry import default_registry

_ALL_STORE_MODULES = [
    "open_rag.stores._errors",
    "open_rag.stores._base",
    "open_rag.stores._qdrant_internal",
    "open_rag.stores.qdrant",
    "open_rag.stores.chroma",
    "open_rag.stores.pgvector",
    "open_rag.stores.weaviate",
    "open_rag.stores.milvus",
    "open_rag.stores.lancedb",
    "open_rag.stores.pinecone",
]

_ALL_STORE_CASES: list[tuple[str, str, type, dict[str, Any]]] = [
    (
        "qdrant",
        "open_rag.stores.qdrant",
        QdrantStoreConfig,
        {"type": "qdrant", "host": "http://localhost", "collection": "c"},
    ),
    ("chroma", "open_rag.stores.chroma", ChromaStoreConfig, {"type": "chroma", "collection": "c"}),
    (
        "pgvector",
        "open_rag.stores.pgvector",
        PgVectorStoreConfig,
        {"type": "pgvector", "dsn": "postgresql://u:p@localhost/db", "collection": "c"},
    ),
    (
        "weaviate",
        "open_rag.stores.weaviate",
        WeaviateStoreConfig,
        {"type": "weaviate", "collection": "C"},
    ),
    ("milvus", "open_rag.stores.milvus", MilvusStoreConfig, {"type": "milvus", "collection": "c"}),
    (
        "lancedb",
        "open_rag.stores.lancedb",
        LanceDBStoreConfig,
        {"type": "lancedb", "collection": "c"},
    ),
    (
        "pinecone",
        "open_rag.stores.pinecone",
        PineconeStoreConfig,
        {"type": "pinecone", "api_key": "pc-key", "index_name": "idx", "namespace": "ns"},
    ),
]


@pytest.mark.parametrize("module_path", _ALL_STORE_MODULES)
def test_store_module_imports_in_skeleton_install(module_path: str) -> None:
    """Module import must not need optional SDKs or a running server (lazy imports)."""
    module = importlib.import_module(module_path)
    assert module is not None


@pytest.mark.parametrize(("name", "module_path", "cfg_cls", "raw_cfg"), _ALL_STORE_CASES)
def test_builtin_store_registered_and_builds(
    name: str, module_path: str, cfg_cls: type, raw_cfg: dict[str, Any]
) -> None:
    importlib.import_module(module_path)
    assert name in default_registry.names("store")
    spec = default_registry.get("store", name)
    assert spec.config_model is cfg_cls
    assert spec.cls.__config_model__ is cfg_cls
    plugin = default_registry.build("store", name, raw_cfg)
    assert isinstance(plugin, spec.cls)


def test_build_rejects_invalid_store_config() -> None:
    from pydantic import ValidationError

    import open_rag.stores.qdrant  # noqa: F401

    with pytest.raises(ValidationError):
        default_registry.build("store", "qdrant", {"type": "qdrant", "host": "http://x"})


def test_store_kind_in_plural_and_stages() -> None:
    from open_rag.registry.registry import _PLURAL, _STAGES

    assert _PLURAL["store"] == "stores"
    assert any(kind == "store" for _, kind in _STAGES)
