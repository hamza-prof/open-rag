"""Tests that the built-in source plugins self-register on ``default_registry`` (M4).

The ``@register`` decorator on ``LocalFolderSource`` / ``UploadSource`` wires them onto
``default_registry`` at import time, and each class exposes ``__config_model__`` so entry-point
discovery could also find them. These tests verify that wiring end-to-end: the names are present,
``registry.build`` produces working instances from raw config dicts, and ``SourceError`` is
re-exported from the ``open_rag.sources`` package for the indexer/tests.
"""

from __future__ import annotations

import open_rag.sources  # noqa: F401  -- ensures re-exports are importable
import open_rag.sources.local  # noqa: F401  -- triggers @register on import
import open_rag.sources.upload  # noqa: F401
from open_rag.config.models import LocalSourceConfig, UploadSourceConfig
from open_rag.registry.registry import default_registry
from open_rag.sources import SourceError
from open_rag.sources.local import LocalFolderSource
from open_rag.sources.upload import UploadSource


def test_local_registered_on_default_registry() -> None:
    assert "local" in default_registry.names("source")


def test_upload_registered_on_default_registry() -> None:
    assert "upload" in default_registry.names("source")


def test_sources_expose_config_model() -> None:
    assert LocalFolderSource.__config_model__ is LocalSourceConfig
    assert UploadSource.__config_model__ is UploadSourceConfig


def test_build_local_source_from_raw_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    src = default_registry.build(
        "source", "local", {"type": "local", "path": str(tmp_path), "extensions": [".txt"]}
    )
    assert isinstance(src, LocalFolderSource)
    assert src.connector_type == "local"


def test_build_upload_source_from_raw_config(tmp_path) -> None:  # type: ignore[no-untyped-def]
    src = default_registry.build(
        "source", "upload", {"type": "upload", "upload_dir": str(tmp_path)}
    )
    assert isinstance(src, UploadSource)
    assert src.connector_type == "upload"


def test_source_error_reexported() -> None:
    # the indexer (M10/M11) and tests catch the typed surface via the package
    from open_rag.sources._errors import SourceError as _Direct

    assert SourceError is _Direct
