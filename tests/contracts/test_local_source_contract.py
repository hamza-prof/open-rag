"""``LocalFolderSource`` contract suite (M4).

Subclasses ``SourceContract`` (the shared per-interface assertions built in M3) and overrides the
``source`` / ``empty_source`` / ``failing_source`` fixtures with a real on-disk tree. The
safety-invariant test (``test_enumeration_failure_propagates``) is inherited and driven by a
``_FailingLocalSource`` that raises ``SourceError`` from ``list_documents``.
"""

from __future__ import annotations

import pytest

from open_rag.config.models import LocalSourceConfig
from open_rag.sources._errors import SourceError
from open_rag.sources.local import LocalFolderSource
from tests.contracts.test_source_contract import SourceContract


class _FailingLocalSource(LocalFolderSource):
    """A ``LocalFolderSource`` whose enumeration always raises — proves failures propagate."""

    async def list_documents(self):  # noqa: ANN202
        raise SourceError("simulated enumeration failure")
        yield  # makes this an async generator function (unreachable)


@pytest.mark.contract
class TestLocalSourceContract(SourceContract):
    @pytest.fixture
    def source(self, tmp_path):  # noqa: ANN202
        (tmp_path / "a.txt").write_bytes(b"hello world")
        (tmp_path / "b.txt").write_bytes(b"second doc")
        return LocalFolderSource(LocalSourceConfig(path=str(tmp_path), extensions=[".txt"]))

    @pytest.fixture
    def empty_source(self, tmp_path):  # noqa: ANN202
        return LocalFolderSource(LocalSourceConfig(path=str(tmp_path), extensions=[".txt"]))

    @pytest.fixture
    def failing_source(self, tmp_path):  # noqa: ANN202
        (tmp_path / "a.txt").write_bytes(b"hello world")
        return _FailingLocalSource(LocalSourceConfig(path=str(tmp_path), extensions=[".txt"]))
