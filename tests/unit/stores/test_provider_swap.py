"""Provider-swap + entry-point proof across all 7 built-in ``VectorStore`` plugins.

The pipeline promise: ``store.type`` in config swaps providers with zero code edits. Every
provider builds through the same registry path, satisfies ``VectorStoreProtocol``, and loads
cleanly from the ``openrag.stores`` entry-point group.
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points
from typing import Any

import pytest

from open_rag.interfaces.store import VectorStoreProtocol
from open_rag.registry.registry import default_registry

_SWAP_CASES: list[tuple[str, str, dict[str, Any]]] = [
    (
        "qdrant",
        "open_rag.stores.qdrant",
        {"type": "qdrant", "host": "http://localhost", "collection": "swap-test"},
    ),
    ("chroma", "open_rag.stores.chroma", {"type": "chroma", "collection": "swap-test"}),
    (
        "pgvector",
        "open_rag.stores.pgvector",
        {"type": "pgvector", "dsn": "postgresql://u:p@localhost/db", "collection": "swap-test"},
    ),
    ("weaviate", "open_rag.stores.weaviate", {"type": "weaviate", "collection": "SwapTest"}),
    ("milvus", "open_rag.stores.milvus", {"type": "milvus", "collection": "swap-test"}),
    ("lancedb", "open_rag.stores.lancedb", {"type": "lancedb", "collection": "swap-test"}),
    (
        "pinecone",
        "open_rag.stores.pinecone",
        {"type": "pinecone", "api_key": "pc-key", "index_name": "swap", "namespace": "ns"},
    ),
]


@pytest.mark.parametrize(("name", "module_path", "raw"), _SWAP_CASES)
def test_store_type_swap_same_contract(name: str, module_path: str, raw: dict[str, Any]) -> None:
    importlib.import_module(module_path)
    store = default_registry.build("store", name, raw)
    assert isinstance(store, VectorStoreProtocol)


def test_registry_names_include_all_stores_and_fake() -> None:
    for _, module_path, _ in _SWAP_CASES:
        importlib.import_module(module_path)
    from tests.contracts.fakes import register_fakes

    register_fakes(default_registry)
    expected = {"qdrant", "chroma", "pgvector", "weaviate", "milvus", "lancedb", "pinecone", "fake"}
    assert expected <= set(default_registry.names("store"))


@pytest.mark.parametrize(("name", "module_path", "raw"), _SWAP_CASES)
def test_store_entry_point_loads_every_provider(
    name: str, module_path: str, raw: dict[str, Any]
) -> None:
    eps = {ep.name: ep for ep in entry_points(group="openrag.stores")}
    assert name in eps, f"openrag.stores entry point for {name!r} missing from pyproject"
    cls_ep = eps[name].load()
    mod = importlib.import_module(module_path)
    assert getattr(mod, cls_ep.__name__) is cls_ep
    built = default_registry.build("store", name, raw)
    assert isinstance(built, cls_ep)
    assert isinstance(built, VectorStoreProtocol)


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "qdrant", "host": "http://localhost", "collection": "a", "quantization": "scalar"},
        {"type": "qdrant", "host": "localhost", "collection": "b", "prefer_grpc": False},
    ],
)
def test_swap_configs_build(raw: dict[str, Any]) -> None:
    import open_rag.stores.qdrant  # noqa: F401

    store = default_registry.build("store", "qdrant", raw)
    assert store._cfg.collection in {"a", "b"}
