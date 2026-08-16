"""Deterministic id/hash helpers for the OpenRAG core.

These functions are the backbone of the reproducibility contract (impl-plan §12) and the
incremental-indexing identity scheme (impl-plan §10.1–10.2):

- ``normalize_text`` / ``content_hash`` hash **chunk text** after NFKC + whitespace collapse, so
  trivial whitespace edits don't trigger re-embeds. This is *distinct* from the raw-bytes document
  hash on ``DocumentRef``/``ParsedDocument`` (computed by the loader in M4) which is the input to
  ``doc_id_from_content``.
- ``doc_id_from_content`` is **content-addressed** and decoupled from path (§10.1). A moved file
  keeps its doc_id; the path→doc_id mapping lives in the StateStore (M10), not here.
- ``chunk_id`` is namespaced by ``doc_id`` (edge 4.12: no cross-doc collision) and bakes ``section``
  into the trailing hash (§10.2). ``chunk_index`` is **not** part of the id, so reordering chunks
  within a section is stable. ``strategy_version`` is a prefix → a version bump creates a new id
  namespace (no silent drift).
- ``pos_key`` is the positional key used by ``diff_chunk_sets`` (§10.2); a ``None`` section encodes
  as the empty string (never the literal ``"None"`` — collision footgun).
"""

from __future__ import annotations

import hashlib
import unicodedata
import uuid

__all__ = [
    "OPENRAG_NAMESPACE",
    "normalize_text",
    "content_hash",
    "chunk_id",
    "pos_key",
    "doc_id_from_content",
]

# A fixed, project-private UUIDv5 namespace. Hardcoded literal (not uuid.NAMESPACE_OID, which is
# the OID namespace and misleading). Generated once; never changes — changing it would re-key every
# doc_id in existence.
OPENRAG_NAMESPACE: uuid.UUID = uuid.UUID("c50a6693-cfc4-4521-8f92-88796bb1e615")


def normalize_text(text: str) -> str:
    """Normalize text for hashing: NFKC fold, then collapse all whitespace runs to single spaces.

    Order is load-bearing: NFKC runs *before* whitespace collapse because NFKC can introduce spaces
    (e.g. ligatures, superscripts). ``str.split()`` treats U+3000 (ideographic space) and other
    Unicode whitespace as separators — documented as accepted behavior for chunk-text hashing.
    """
    nfkc = unicodedata.normalize("NFKC", text)
    return " ".join(nfkc.split())


def content_hash(text: str) -> str:
    """SHA-256 hex of the normalized chunk text. Whitespace-insensitive and deterministic.

    This is the *chunk-text* hash. Do not confuse it with the raw-bytes document hash on
    ``DocumentRef``/``ParsedDocument`` (the loader computes that in M4; it feeds
    ``doc_id_from_content``).
    """
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def chunk_id(strategy_version: str, doc_id: str, section: str | None, content_hash: str) -> str:
    """Stable chunk id: ``{strategy_version}::{doc_id}::{short}``.

    ``short`` is the first 16 hex chars of ``sha256(f"{section or ''}|{content_hash}")`` — so the id
    is doc-namespaced (edge 4.12) and bakes in ``section`` (§10.2). ``chunk_index`` is intentionally
    excluded so reordering within a section keeps the same ids. ``strategy_version`` is a prefix,
    so bumping it creates a new id namespace (no silent drift, §12).
    """
    tail = hashlib.sha256(f"{section or ''}|{content_hash}".encode()).hexdigest()[:16]
    return f"{strategy_version}::{doc_id}::{tail}"


def pos_key(doc_id: str, section: str | None, chunk_index: int) -> str:
    """Positional key for ``diff_chunk_sets`` (§10.2): ``{doc_id}::{section}::{chunk_index}``.

    A ``None`` section encodes as the empty string — never the literal ``"None"``.
    """
    return f"{doc_id}::{section or ''}::{chunk_index}"


def doc_id_from_content(content_hash: str) -> str:
    """Content-addressed, path-decoupled ``doc_id`` (§10.1).

    Returns ``str(uuid5(OPENRAG_NAMESPACE, content_hash))``. Moving a file keeps its doc_id;
    the path→doc_id mapping is owned by the StateStore (M10).
    """
    return str(uuid.uuid5(OPENRAG_NAMESPACE, content_hash))
