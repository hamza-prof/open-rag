"""Built-in store plugin wiring (M9) — mirrors the M7/M8 registration tests.

``@register`` wiring, ``__config_model__``, ``registry.build`` from raw dict config,
skeleton-install module import (lazy SDK imports).
"""

from __future__ import annotations

import importlib

import pytest

from open_rag.config.models import QdrantStoreConfig
from open_rag.registry.registry import default_registry


@pytest.mark.parametrize(
    "module_path",
    [
        "open_rag.stores._errors",
        "open_rag.stores._qdrant_internal",
        "open_rag.stores.qdrant",
    ],
)
def test_store_module_imports_in_skeleton_install(module_path: str) -> None:
    """Module import must not need the SDK or a running server (lazy imports) — offline install."""
    module = importlib.import_module(module_path)
    assert module is not None


def test_builtin_store_registered() -> None:
    import open_rag.stores.qdrant  # noqa: F401  -- registration side effect

    assert "qdrant" in default_registry.names("store")


def test_builtin_store_exposes_config_model() -> None:
    import open_rag.stores.qdrant  # noqa: F401  -- registration side effect

    spec = default_registry.get("store", "qdrant")
    assert spec.config_model is QdrantStoreConfig
    assert spec.cls.__config_model__ is QdrantStoreConfig


def test_build_store_from_raw_config() -> None:
    import open_rag.stores.qdrant  # noqa: F401  -- registration side effect

    plugin = default_registry.build(
        "store", "qdrant", {"type": "qdrant", "host": "http://localhost", "collection": "c"}
    )
    from open_rag.stores.qdrant import QdrantVectorStore

    assert isinstance(plugin, QdrantVectorStore)
    assert plugin._cfg.collection == "c"


def test_build_rejects_invalid_store_config() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        default_registry.build("store", "qdrant", {"type": "qdrant", "host": "http://x"})


def test_store_kind_in_plural_and_stages() -> None:
    from open_rag.registry.registry import _PLURAL, _STAGES

    assert _PLURAL["store"] == "stores"
    assert any(kind == "store" for _, kind in _STAGES)
