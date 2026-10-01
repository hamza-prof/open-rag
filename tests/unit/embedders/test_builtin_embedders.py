"""Built-in embedder plugin wiring (M8) — mirrors the M7 registration tests.

Per implementation: ``@register`` wiring, ``__config_model__``, ``registry.build``
from raw dict config, skeleton-install module import (lazy SDK imports), and the
identity strings the id scheme depends on.
"""

from __future__ import annotations

import importlib

import pytest

from open_rag.config.models import OllamaEmbedderConfig, OpenAIEmbedderConfig
from open_rag.embedders.ollama import OllamaEmbedder
from open_rag.embedders.openai import OpenAIEmbedder
from open_rag.registry.registry import default_registry

BUILTINS = {
    "ollama": (OllamaEmbedder, OllamaEmbedderConfig),
    "openai": (OpenAIEmbedder, OpenAIEmbedderConfig),
}


@pytest.mark.parametrize("name", list(BUILTINS))
def test_builtin_embedder_registered(name: str) -> None:
    assert name in default_registry.names("embedder")


@pytest.mark.parametrize("name", list(BUILTINS))
def test_builtin_embedder_exposes_config_model(name: str) -> None:
    cls, config_model = BUILTINS[name]
    spec = default_registry.get("embedder", name)
    assert spec.config_model is config_model
    assert spec.cls is cls


def test_build_ollama_from_raw_config() -> None:
    plugin = default_registry.build(
        "embedder", "ollama", {"type": "ollama", "model": "nomic-embed-text"}
    )
    assert plugin.model_version == "ollama:nomic-embed-text"
    assert plugin.dim == 768


def test_build_rejects_invalid_embedder_config() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        default_registry.build("embedder", "ollama", {"type": "ollama", "dim": "not-int"})


@pytest.mark.parametrize(
    "module_path",
    ["open_rag.embedders.base", "open_rag.embedders.ollama", "open_rag.embedders.openai"],
)
def test_embedder_module_imports_in_skeleton_install(module_path: str) -> None:
    """Module import must not need an SDK connection (lazy imports) — offline install."""
    module = importlib.import_module(module_path)
    assert module is not None


def test_embedder_kind_in_plural_and_stages() -> None:
    from open_rag.registry.registry import _PLURAL, _STAGES

    assert _PLURAL["embedder"] == "embedders"
    assert any(kind == "embedder" for _, kind in _STAGES)
