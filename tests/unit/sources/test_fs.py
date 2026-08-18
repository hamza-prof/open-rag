"""Tests for the internal filesystem helpers in ``open_rag.sources._fs`` (M4).

These are the shared building blocks used by ``LocalFolderSource`` and ``UploadSource``:
``_sha256_file`` (streaming raw-bytes SHA-256), ``_make_ref`` (build a ``DocumentRef`` from a
file + stat), ``_iter_files`` (lazy recursive directory walk with extension filter, symlink-cycle
detection, and the safety invariant that errors *raise* rather than truncate), and ``_read_bytes``
(``read()`` with ``SourceError`` wrapping).
"""

from __future__ import annotations

import hashlib
import os
import stat
import sys

import pytest

from open_rag.core import DocumentRef, doc_id_from_content
from open_rag.sources._errors import SourceError
from open_rag.sources._fs import _iter_files, _make_ref, _read_bytes, _sha256_file

_HAS_EUID = hasattr(os, "geteuid")
_IS_ROOT = _HAS_EUID and os.geteuid() == 0  # noqa: S004 -- guarded use of geteuid
_POSIX = sys.platform != "win32"
skip_if_cannot_test_permissions = pytest.mark.skipif(
    not _POSIX or _IS_ROOT,
    reason="filesystem permission errors are not reliable on non-POSIX or when running as root",
)


# ---------------------------------------------------------------------------
# _sha256_file
# ---------------------------------------------------------------------------


def test_sha256_file_empty(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_bytes(b"")
    assert _sha256_file(f) == hashlib.sha256(b"").hexdigest()


def test_sha256_file_known_content(tmp_path):
    f = tmp_path / "a.txt"
    payload = b"hello world\n"
    f.write_bytes(payload)
    assert _sha256_file(f) == hashlib.sha256(payload).hexdigest()


def test_sha256_file_streaming_large_matches_full_hash(tmp_path):
    """A file larger than the chunk size must hash to the same digest as hashing all bytes at
    once — proves the streaming chunked read is correct (and memory-bounded per chunk)."""
    f = tmp_path / "big.bin"
    payload = os.urandom(3 * 1024 * 1024)  # 3 MiB > 1 MiB chunk size
    f.write_bytes(payload)
    assert _sha256_file(f) == hashlib.sha256(payload).hexdigest()


def test_sha256_file_on_non_regular_raises_source_error(tmp_path):
    """Hashing something that cannot be opened as a regular file (a directory) raises
    ``SourceError`` (``IsADirectoryError`` is an ``OSError`` subclass) — the safety invariant for
    the read/hash path."""
    d = tmp_path / "sub"
    d.mkdir()
    with pytest.raises(SourceError):
        _sha256_file(d)


# ---------------------------------------------------------------------------
# _make_ref
# ---------------------------------------------------------------------------


def test_make_ref_fields_and_stable_doc_id(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_bytes(b"some content")
    st = f.stat()
    ref = _make_ref(f, st)

    assert isinstance(ref, DocumentRef)
    assert ref.path == str(f)
    assert ref.size == st.st_size
    assert ref.mtime == pytest.approx(st.st_mtime)
    assert ref.ctime == pytest.approx(st.st_ctime)
    assert ref.content_hash == hashlib.sha256(b"some content").hexdigest()
    assert ref.doc_id == doc_id_from_content(ref.content_hash)
    assert ref.mime == "text/plain"


def test_make_ref_same_content_same_doc_id(tmp_path):
    """Content-addressed: two files with identical bytes get the same doc_id (edge 1.8)."""
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    payload = b"identical bytes"
    a.write_bytes(payload)
    b.write_bytes(payload)
    ref_a = _make_ref(a, a.stat())
    ref_b = _make_ref(b, b.stat())
    assert ref_a.doc_id == ref_b.doc_id
    assert ref_a.content_hash == ref_b.content_hash
    assert ref_a.path != ref_b.path


def test_make_ref_unknown_extension_mime_none(tmp_path):
    f = tmp_path / "weird.zzz"
    f.write_bytes(b"data")
    ref = _make_ref(f, f.stat())
    assert ref.mime is None


# ---------------------------------------------------------------------------
# _iter_files
# ---------------------------------------------------------------------------


def test_iter_files_empty_dir(tmp_path):
    assert list(_iter_files(tmp_path, extensions=None, follow_symlinks=False)) == []


def test_iter_files_nested(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep").mkdir()
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "sub" / "b.txt").write_bytes(b"b")
    (tmp_path / "sub" / "deep" / "c.txt").write_bytes(b"c")

    paths = sorted(
        p.name for p, _st in _iter_files(tmp_path, extensions=None, follow_symlinks=False)
    )
    assert paths == ["a.txt", "b.txt", "c.txt"]


def test_iter_files_extensions_filter(tmp_path):
    (tmp_path / "keep.txt").write_bytes(b"a")
    (tmp_path / "skip.log").write_bytes(b"b")
    (tmp_path / "keep.md").write_bytes(b"c")
    (tmp_path / "skip.bin").write_bytes(b"d")

    paths = sorted(
        p.name
        for p, _st in _iter_files(tmp_path, extensions=[".txt", ".md"], follow_symlinks=False)
    )
    assert paths == ["keep.md", "keep.txt"]


def test_iter_files_extensions_case_insensitive(tmp_path):
    (tmp_path / "UPPER.TXT").write_bytes(b"a")
    (tmp_path / "Mixed.Md").write_bytes(b"b")
    paths = sorted(
        p.name
        for p, _st in _iter_files(tmp_path, extensions=[".txt", ".md"], follow_symlinks=False)
    )
    assert paths == ["Mixed.Md", "UPPER.TXT"]


def test_iter_files_empty_extensions_means_all(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "b.xyz").write_bytes(b"b")
    paths = sorted(p.name for p, _st in _iter_files(tmp_path, extensions=[], follow_symlinks=False))
    assert paths == ["a.txt", "b.xyz"]


def test_iter_files_no_follow_skips_symlink_entry(tmp_path):
    """With follow_symlinks=False, a symlinked directory is not traversed through the symlink —
    the real directory is still walked once (no double-counting via the symlink)."""
    real = tmp_path / "real"
    real.mkdir()
    (real / "inside.txt").write_bytes(b"x")
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "link").symlink_to(real)  # symlinked dir

    paths = [str(p) for p, _st in _iter_files(tmp_path, extensions=None, follow_symlinks=False)]
    # the real dir is walked once; the symlink path is never yielded
    assert sorted(os.path.basename(p) for p in paths) == ["a.txt", "inside.txt"]
    assert not any(os.sep + "link" + os.sep in p or p.endswith(os.sep + "link") for p in paths)


def test_iter_files_follow_symlinks_traverses_symlinked_dir(tmp_path):
    """With follow_symlinks=True, a non-cyclic symlinked directory is followed (sanity check
    that the cycle guard does not over-eagerly skip legitimate links)."""
    real = tmp_path / "real"
    real.mkdir()
    (real / "inside.txt").write_bytes(b"x")
    (tmp_path / "link").symlink_to(real)

    paths = sorted(
        os.path.basename(p)
        for p, _st in _iter_files(tmp_path, extensions=None, follow_symlinks=True)
    )
    assert paths == ["inside.txt"]


def test_iter_files_symlink_cycle_does_not_infinite_loop(tmp_path):
    """With follow_symlinks=True, a cyclic symlink must be detected and skipped, not followed
    forever (edge 1.4). A real file is still yielded."""
    (tmp_path / "a.txt").write_bytes(b"a")
    cycle = tmp_path / "cycle"
    cycle.mkdir()
    (cycle / "loop").symlink_to(cycle)  # cycle: cycle/loop -> cycle

    paths = sorted(
        p.name for p, _st in _iter_files(tmp_path, extensions=None, follow_symlinks=True)
    )
    assert paths == ["a.txt"]  # no hang, no crash; cycle skipped


@skip_if_cannot_test_permissions
def test_iter_files_permission_error_raises_source_error(tmp_path):
    """Safety invariant (§9.1/§10.6): a permission error during enumeration must raise, not
    silently truncate the document set (edge 1.5)."""
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "secret.txt").write_bytes(b"x")
    (tmp_path / "a.txt").write_bytes(b"a")
    os.chmod(locked, 0o000)
    try:
        with pytest.raises(SourceError):
            list(_iter_files(tmp_path, extensions=None, follow_symlinks=False))
    finally:
        # restore so tmp_path cleanup can remove it
        os.chmod(locked, stat.S_IRWXU)


# ---------------------------------------------------------------------------
# _read_bytes
# ---------------------------------------------------------------------------


def test_read_bytes_returns_content(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"payload")
    ref = _make_ref(f, f.stat())
    assert _read_bytes(ref) == b"payload"


def test_read_bytes_missing_file_raises_source_error(tmp_path):
    ref = DocumentRef(
        doc_id="x",
        path=str(tmp_path / "nope.txt"),
        size=0,
        mtime=0.0,
        ctime=0.0,
        content_hash="h",
        mime=None,
    )
    with pytest.raises(SourceError):
        _read_bytes(ref)
