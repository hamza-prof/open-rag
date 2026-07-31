"""Smoke test: the package imports and exposes a version."""

import open_rag


def test_package_imports_with_version() -> None:
    assert isinstance(open_rag.__version__, str)
    assert open_rag.__version__  # non-empty
