"""``UploadSource`` — a ``DocumentSource`` over an uploads directory (M4).

Enumerates files already streamed to ``upload_dir`` by the (future M12) ``POST /api/v1/upload``
endpoint. Walks the directory recursively with no extension filter (uploads are accepted in any
supported format) and no symlink following (an upload inbox should not chase links). Same
content-addressed ``DocumentRef`` + ``SourceError`` safety invariant as ``LocalFolderSource``;
shares the walker in ``open_rag.sources._fs`` so neither plugin imports the other.

Self-registers on the default registry as ``"upload"`` via ``@register``; the entry point
``openrag.sources.upload`` points at this class for external discovery.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel

from open_rag.config.models import UploadSourceConfig
from open_rag.core import DocumentRef
from open_rag.interfaces.source import DocumentSource
from open_rag.registry.registry import register
from open_rag.sources._fs import _iter_files, _make_ref, _read_bytes

__all__ = ["UploadSource"]


@register("source", "upload", config_model=UploadSourceConfig)
class UploadSource(DocumentSource):
    """Enumerate documents from an uploads directory (written by the M12 upload API)."""

    __config_model__: type[BaseModel] = UploadSourceConfig

    def __init__(self, cfg: UploadSourceConfig) -> None:
        self._cfg = cfg
        self._root = Path(cfg.upload_dir)

    @property
    def connector_type(self) -> str:
        return "upload"

    async def list_documents(self) -> AsyncIterator[DocumentRef]:
        for path, st in _iter_files(self._root, extensions=None, follow_symlinks=False):
            yield _make_ref(path, st)

    def read(self, ref: DocumentRef) -> bytes:
        return _read_bytes(ref)
