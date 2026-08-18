"""Internal filesystem helpers shared by the built-in ``DocumentSource`` plugins (M4).

These are **not** a plugin — no ``@register``, no entry point — so that ``upload.py`` can reuse
the walker without importing ``local.py`` (architecture-diagram §6: "no plugin imports another
plugin"). Both ``LocalFolderSource`` and ``UploadSource`` are thin wrappers over these helpers.

- ``_iter_files`` — lazy recursive directory walk (``os.scandir`` based) with an extension
  allowlist, optional symlink following, and symlink-cycle detection. Any ``OSError`` during
  scanning/stat is wrapped in ``SourceError`` and raised — the §9.1/§10.6 safety invariant: an
  enumeration failure must *raise*, never silently truncate the document set.
- ``_sha256_file`` — streaming SHA-256 of raw file bytes in 1 MiB chunks (bounded memory even for
  huge files; a 0-byte file hashes to the SHA-256 of empty input). This is the raw-bytes document
  hash that feeds ``ids.doc_id_from_content`` (distinct from the chunk-text hash
  ``ids.content_hash``).
- ``_make_ref`` — build a content-addressed ``DocumentRef`` (doc_id + stat + mime) from a file.
- ``_read_bytes`` — ``read(ref)`` implementation, ``OSError`` wrapped in ``SourceError``.

Logging uses stdlib ``logging.getLogger("open_rag.sources")``; Logfire span/metric wrappers are
deferred to M11 (M3 decision log).
"""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
from collections.abc import Iterator
from pathlib import Path

from open_rag.core import DocumentRef, doc_id_from_content
from open_rag.sources._errors import SourceError

__all__ = ["_iter_files", "_make_ref", "_read_bytes", "_sha256_file"]

_log = logging.getLogger("open_rag.sources")

# Streaming chunk size for hashing. Bounds per-file memory regardless of file size (edge 1.6).
_CHUNK = 1024 * 1024  # 1 MiB


def _sha256_file(path: Path) -> str:
    """Streaming SHA-256 hex digest of ``path``'s raw bytes."""
    h = hashlib.sha256()
    try:
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(_CHUNK), b""):
                h.update(chunk)
    except OSError as exc:
        raise SourceError(f"cannot hash {path}: {exc}") from exc
    return h.hexdigest()


def _make_ref(path: Path, st: os.stat_result) -> DocumentRef:
    """Build a content-addressed ``DocumentRef`` from ``path`` and its ``stat`` result."""
    content_hash = _sha256_file(path)
    mime, _encoding = mimetypes.guess_type(str(path))
    return DocumentRef(
        doc_id=doc_id_from_content(content_hash),
        path=str(path),
        size=st.st_size,
        mtime=st.st_mtime,
        ctime=st.st_ctime,
        content_hash=content_hash,
        mime=mime,
    )


def _iter_files(
    root: Path,
    *,
    extensions: list[str] | None,
    follow_symlinks: bool,
) -> Iterator[tuple[Path, os.stat_result]]:
    """Lazily yield ``(path, stat)`` for every accepted file under ``root`` (recursive).

    - ``extensions``: ``None`` or empty → accept all; else a case-insensitive allowlist of
      suffixes (with or without a leading dot). Non-matching files are silently skipped (edge 1.3).
    - ``follow_symlinks``: when ``False``, symlinked dirs/files are skipped; when ``True``,
      symlinked dirs are followed but visited realpaths are tracked and a cycle is skipped +
      logged (edge 1.4).
    - Any ``OSError``/``PermissionError`` during scanning or stat → ``raise SourceError(...)`` (edge
      1.5; the §9.1/§10.6 safety invariant — raise, never truncate).
    """
    ext_set = {e.lower().lstrip(".") for e in extensions} if extensions else None
    seen_dirs: set[str] = {os.path.realpath(root)}
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            it = os.scandir(current)
        except OSError as exc:
            raise SourceError(f"cannot scan directory {current}: {exc}") from exc
        with it:
            try:
                entries = sorted(it, key=lambda e: e.name)  # deterministic order
            except OSError as exc:
                raise SourceError(f"cannot read directory {current}: {exc}") from exc
        for entry in entries:
            try:
                is_dir = entry.is_dir(follow_symlinks=follow_symlinks)
                is_file = entry.is_file(follow_symlinks=follow_symlinks)
            except OSError as exc:
                raise SourceError(f"cannot stat {entry.path}: {exc}") from exc
            if is_dir:
                real = os.path.realpath(entry.path)
                if real in seen_dirs:
                    _log.warning("symlink cycle detected at %s, skipping", entry.path)
                    continue
                seen_dirs.add(real)
                stack.append(Path(entry.path))
            elif is_file:
                if (
                    ext_set is not None
                    and Path(entry.name).suffix.lower().lstrip(".") not in ext_set
                ):
                    continue
                try:
                    st = entry.stat(follow_symlinks=follow_symlinks)
                except OSError as exc:
                    raise SourceError(f"cannot stat file {entry.path}: {exc}") from exc
                yield Path(entry.path), st


def _read_bytes(ref: DocumentRef) -> bytes:
    """Read a document's raw bytes by ``ref.path``; wrap ``OSError`` in ``SourceError``."""
    try:
        return Path(ref.path).read_bytes()
    except OSError as exc:
        raise SourceError(f"cannot read {ref.path}: {exc}") from exc
