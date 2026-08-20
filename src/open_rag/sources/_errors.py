"""Source-level errors for ``DocumentSource`` plugins (M4).

``SourceError`` is the typed surface the indexer (M10/M11) catches to decide "enumeration failed
→ abort the whole pass, delete nothing" (impl-plan §9.1/§10.6). Wrapping the underlying
``OSError``/``PermissionError`` in a single type means the indexer does not need to know each
provider's exception taxonomy — which matters once cloud connectors raise non-``OSError``
auth/503 errors (Phase 4).
"""

from __future__ import annotations

__all__ = ["SourceError"]


class SourceError(Exception):
    """Enumeration/read failure at a ``DocumentSource`` (auth/permission/IO).

    Raised (chained via ``raise ... from e``) by built-in sources when listing or reading
    documents fails. The indexer must treat this as "enumeration failed → abort the pass, delete
    nothing": a permission error must never masquerade as a deletion.
    """
