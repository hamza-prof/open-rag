"""DocumentSource interface — enumerate documents at a source and read raw bytes.

Phase 1: ``LocalFolderSource`` and ``UploadSource`` (M4). The interface is designed so cloud
connectors (S3/GDrive/Notion/Confluence/GitHub) drop in later with no orchestrator changes.

Safety invariant (impl-plan §9.1/§10.6): if ``list_documents`` raises
(auth/permission/503), the indexer must abort the whole pass and delete
**nothing** — a permission error must never masquerade as a deletion.
``list_documents`` therefore raises rather than silently truncating the set.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Protocol, runtime_checkable

from open_rag.core import DocumentRef
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["DocumentSource", "DocumentSourceProtocol"]


class DocumentSource(ABC):
    """Internal ABC for document sources. Built-in sources subclass this."""

    @property
    @abstractmethod
    def connector_type(self) -> str: ...

    @abstractmethod
    def list_documents(self) -> AsyncIterator[DocumentRef]: ...

    @abstractmethod
    def read(self, ref: DocumentRef) -> bytes: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, DocumentSource, ("connector_type", "list_documents", "read"))


@runtime_checkable
class DocumentSourceProtocol(Protocol):
    """Public structural protocol — third-party sources satisfy this without importing the ABC."""

    @property
    def connector_type(self) -> str: ...

    def list_documents(self) -> AsyncIterator[DocumentRef]: ...

    def read(self, ref: DocumentRef) -> bytes: ...
