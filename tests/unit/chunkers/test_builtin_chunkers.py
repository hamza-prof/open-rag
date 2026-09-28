"""Built-in chunker plugin wiring (M7) — mirrors the M6 registration tests.

Per implementation: ``@register`` wiring, ``__config_model__``, ``registry.build``
from raw dict config, skeleton-install module import (lazy tiktoken), and the
identity strings the id scheme depends on.
"""

from __future__ import annotations

import importlib

import pytest

from open_rag.chunkers.fixed import FixedChunker
from open_rag.chunkers.recursive import RecursiveChunker
from open_rag.chunkers.section import SectionChunker
from open_rag.config.models import (
    FixedChunkerConfig,
    RecursiveChunkerConfig,
    SectionChunkerConfig,
)
from open_rag.registry.registry import default_registry

BUILTINS = {
    "recursive": RecursiveChunkerConfig,
    "fixed": FixedChunkerConfig,
    "section": SectionChunkerConfig,
}


@pytest.mark.parametrize("name", list(BUILTINS))
def test_builtin_chunker_registered(name: str) -> None:
    assert name in default_registry.names("chunker")


@pytest.mark.parametrize("name", list(BUILTINS))
def test_builtin_chunker_exposes_config_model(name: str) -> None:
    cls = default_registry.get("chunker", name).cls
    assert cls.__config_model__ is BUILTINS[name]
    assert (
        cls
        is {
            "recursive": RecursiveChunker,
            "fixed": FixedChunker,
            "section": SectionChunker,
        }[name]
    )


def test_build_recursive_from_raw_config() -> None:
    plugin = default_registry.build(
        "chunker", "recursive", {"type": "recursive", "chunk_size": 1024, "overlap": 128}
    )
    assert plugin.strategy == "recursive"
    assert plugin.strategy_version == "recursive:0.1"


def test_build_fixed_and_section_from_raw_config() -> None:
    fixed = default_registry.build("chunker", "fixed", {"type": "fixed", "chunk_size": 16})
    section = default_registry.build("chunker", "section", {"type": "section"})
    assert fixed.strategy == "fixed" and fixed.strategy_version == "fixed:0.1"
    assert section.strategy == "section" and section.strategy_version == "section:0.1"


def test_build_rejects_invalid_chunker_config() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        default_registry.build("chunker", "recursive", {"type": "recursive", "chunk_size": 0})
    with pytest.raises(ValidationError):
        default_registry.build(
            "chunker", "fixed", {"type": "fixed", "chunk_size": 10, "overlap": 10}
        )


@pytest.mark.parametrize(
    "module_path",
    [
        "open_rag.chunkers.base",
        "open_rag.chunkers.recursive",
        "open_rag.chunkers.fixed",
        "open_rag.chunkers.section",
    ],
)
def test_chunker_module_imports_in_skeleton_install(module_path: str) -> None:
    """Module import must not need tiktoken (lazy) — the ``.[dev]``-only install."""
    module = importlib.import_module(module_path)
    assert module is not None


def test_chunker_kind_in_plural_and_stages() -> None:
    from open_rag.registry.registry import _PLURAL, _STAGES

    assert _PLURAL["chunker"] == "chunkers"
    assert any(kind == "chunker" for _, kind in _STAGES)
