"""``LocalFolderSource`` — a ``DocumentSource`` over a local filesystem directory (M4).

Walks the configured directory recursively, filters by an extension allowlist, follows symlinks
only when configured (with cycle detection), and yields content-addressed ``DocumentRef`` objects
(``doc_id`` derived from the raw-bytes SHA-256 via ``ids.doc_id_from_content``; ``size``/``mtime``
/``ctime`` from ``stat``). ``read(ref)`` returns the raw bytes for the parser.

Enumeration errors (permission/IO) raise ``SourceError`` — the §9.1/§10.6 safety invariant: the
indexer must abort the whole pass and delete nothing; a permission error must never masquerade as
a deletion.

Self-registers on the default registry as ``"local"`` via ``@register``; the entry point
``openrag.sources.local`` points at this class for external discovery.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from pydantic import BaseModel

from open_rag.config.models import LocalSourceConfig
from open_rag.core import DocumentRef
from open_rag.interfaces.source import DocumentSource
from open_rag.registry.registry import register
from open_rag.sources._fs import _iter_files, _make_ref, _read_bytes

__all__ = ["LocalFolderSource"]


@register("source", "local", config_model=LocalSourceConfig)
class LocalFolderSource(DocumentSource):
    """Enumerate documents from a local directory tree."""

    __config_model__: type[BaseModel] = LocalSourceConfig

    def __init__(self, cfg: LocalSourceConfig) -> None:
        self._cfg = cfg
        self._root = Path(cfg.path)

    @property
    def connector_type(self) -> str:
        return "local"

    async def list_documents(self) -> AsyncIterator[DocumentRef]:
        exts = self._cfg.extensions or None
        for path, st in _iter_files(
            self._root, extensions=exts, follow_symlinks=self._cfg.follow_symlinks
        ):
            yield _make_ref(path, st)

    def read(self, ref: DocumentRef) -> bytes:
        return _read_bytes(ref)
