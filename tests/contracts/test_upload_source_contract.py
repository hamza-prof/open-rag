"""``UploadSource`` contract suite (M4).

Subclasses ``SourceContract`` and overrides the fixtures with a real on-disk upload directory.
``UploadSource`` enumerates files already streamed to ``upload_dir`` by the (future M12) API; it
walks recursively with no extension filter and no symlink following.
"""

from __future__ import annotations

import pytest

from open_rag.config.models import UploadSourceConfig
from open_rag.sources._errors import SourceError
from open_rag.sources.upload import UploadSource
from tests.contracts.test_source_contract import SourceContract


class _FailingUploadSource(UploadSource):
    """An ``UploadSource`` whose enumeration always raises — proves failures propagate."""

    async def list_documents(self):  # noqa: ANN202
        raise SourceError("simulated enumeration failure")
        yield  # makes this an async generator function (unreachable)


@pytest.mark.contract
class TestUploadSourceContract(SourceContract):
    @pytest.fixture
    def source(self, tmp_path):  # noqa: ANN202
        (tmp_path / "upload.pdf").write_bytes(b"%PDF-1.4 hello")
        (tmp_path / "upload.txt").write_bytes(b"a plain upload")
        return UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))

    @pytest.fixture
    def empty_source(self, tmp_path):  # noqa: ANN202
        return UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))

    @pytest.fixture
    def failing_source(self, tmp_path):  # noqa: ANN202
        (tmp_path / "upload.txt").write_bytes(b"a plain upload")
        return _FailingUploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))
