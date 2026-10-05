"""Provider-swap + entry-point proof (M9, Task 7).

The pipeline promise: ``store.type`` in config swaps providers with zero code edits. Here:
``qdrant`` builds from raw config through the same registry path ``fake`` does, satisfies
the structural ``VectorStoreProtocol``, and loads from the ``openrag.stores`` entry point.
"""

from __future__ import annotations

from importlib.metadata import entry_points

import pytest

from open_rag.interfaces.store import VectorStoreProtocol
from open_rag.registry.registry import default_registry


def test_store_type_swap_same_contract() -> None:
    import open_rag.stores.qdrant  # noqa: F401  -- registration side effect
    from open_rag.stores.qdrant import QdrantVectorStore

    raw = {"type": "qdrant", "host": "http://localhost", "collection": "swap-test"}
    store = default_registry.build("store", "qdrant", raw)
    assert isinstance(store, QdrantVectorStore)
    assert isinstance(store, VectorStoreProtocol)  # runtime-checkable structural check


def test_registry_names_include_qdrant_and_fake() -> None:
    import open_rag.stores.qdrant  # noqa: F401  -- registration side effect
    from tests.contracts.fakes import register_fakes

    register_fakes(default_registry)  # fake ships as a tests-only provider
    assert {"qdrant", "fake"} <= set(default_registry.names("store"))


def test_store_entry_point_loads_qdrant() -> None:
    eps = entry_points(group="openrag.stores")
    qdrant_ep = [ep for ep in eps if ep.name == "qdrant"]
    assert qdrant_ep, "openrag.stores entry point for qdrant must be declared in pyproject"
    cls_ep = qdrant_ep[0].load()
    from open_rag.stores.qdrant import QdrantVectorStore

    assert cls_ep is QdrantVectorStore or cls_ep.__name__ == "QdrantVectorStore"
    built = default_registry.build(
        "store", "qdrant", {"type": "qdrant", "host": "http://localhost", "collection": "c"}
    )
    assert isinstance(built, QdrantVectorStore)


@pytest.mark.parametrize(
    "raw",
    [
        {"type": "qdrant", "host": "http://localhost", "collection": "a", "quantization": "scalar"},
        {"type": "qdrant", "host": "localhost", "collection": "b", "prefer_grpc": False},
    ],
)
def test_swap_configs_build(raw: dict) -> None:  # noqa: ANN201
    import open_rag.stores.qdrant  # noqa: F401  -- registration side effect

    store = default_registry.build("store", "qdrant", raw)
    assert store._cfg.collection in {"a", "b"}
