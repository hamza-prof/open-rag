"""Edge-case tests for ``LocalFolderSource`` (M4, edge-cases.md §1.1–1.8).

Each test drives the public ``DocumentSource`` API (``list_documents`` async generator +
``read``) as a black box against the eight registered edge cases. The safety invariant
(permission error → raise, never truncate) is edge 1.5; the contract suite covers the generic
propagation assertion, this file covers the real filesystem permission case.
"""

from __future__ import annotations

import hashlib
import os
import stat
import sys

import pytest

from open_rag.config.models import LocalSourceConfig
from open_rag.sources._errors import SourceError
from open_rag.sources.local import LocalFolderSource

_HAS_EUID = hasattr(os, "geteuid")
_IS_ROOT = _HAS_EUID and os.geteuid() == 0  # noqa: S004
_POSIX = sys.platform != "win32"
skip_if_cannot_test_permissions = pytest.mark.skipif(
    not _POSIX or _IS_ROOT,
    reason="filesystem permission errors are not reliable on non-POSIX or when running as root",
)


def _cfg(path, **kw) -> LocalSourceConfig:
    return LocalSourceConfig(path=str(path), **kw)


async def _refs(source):
    return [ref async for ref in source.list_documents()]


# 1.1 empty directory --------------------------------------------------------


async def test_local_source_empty_dir(tmp_path):
    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
    assert await _refs(source) == []


# 1.2 nested subdirectories --------------------------------------------------


async def test_local_source_nested(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep").mkdir()
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "sub" / "b.txt").write_bytes(b"b")
    (tmp_path / "sub" / "deep" / "c.txt").write_bytes(b"c")

    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
    names = sorted(r.path.split(os.sep)[-1] for r in await _refs(source))
    assert names == ["a.txt", "b.txt", "c.txt"]


# 1.3 unsupported file types are skipped -------------------------------------


async def test_local_source_unsupported_types_skipped(tmp_path):
    (tmp_path / "keep.txt").write_bytes(b"a")
    (tmp_path / "skip.log").write_bytes(b"b")
    (tmp_path / "skip.bin").write_bytes(b"c")

    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
    names = [r.path.split(os.sep)[-1] for r in await _refs(source)]
    assert names == ["keep.txt"]


async def test_local_source_no_extension_filter_yields_all(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"a")
    (tmp_path / "b.bin").write_bytes(b"b")
    source = LocalFolderSource(_cfg(tmp_path))  # extensions=[] -> all
    assert len(await _refs(source)) == 2


# 1.4 symlink cycle ----------------------------------------------------------


async def test_local_source_symlink_cycle_no_infinite_loop(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"a")
    cycle = tmp_path / "cycle"
    cycle.mkdir()
    (cycle / "loop").symlink_to(cycle)  # cycle: cycle/loop -> cycle

    source = LocalFolderSource(_cfg(tmp_path, follow_symlinks=True))
    refs = await _refs(source)
    assert [r.path.split(os.sep)[-1] for r in refs] == ["a.txt"]


# 1.5 permission error raises (safety invariant) -----------------------------


@skip_if_cannot_test_permissions
async def test_local_source_permission_error_raises(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "secret.txt").write_bytes(b"x")
    (tmp_path / "a.txt").write_bytes(b"a")
    os.chmod(locked, 0o000)
    try:
        source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
        with pytest.raises(SourceError):
            await _refs(source)
    finally:
        os.chmod(locked, stat.S_IRWXU)


# 1.6 huge directory streaming (lazy, bounded) -------------------------------


async def test_local_source_large_dir_streaming(tmp_path):
    """A large directory must enumerate without upfront materialization: we can stop early, and
    a full enumeration yields the correct count (bounded memory via the lazy generator)."""
    n = 500
    for i in range(n):
        (tmp_path / f"doc_{i:04d}.txt").write_bytes(f"content {i}".encode())

    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))

    # stopping early must work without consuming the rest
    count = 0
    async for _ref in source.list_documents():
        count += 1
        if count == 3:
            break
    assert count == 3

    # full enumeration yields everything exactly once
    refs = await _refs(source)
    assert len(refs) == n
    assert len({r.doc_id for r in refs}) == n  # all distinct


# 1.7 empty file (0 bytes) ---------------------------------------------------


async def test_local_source_empty_file_listed(tmp_path):
    f = tmp_path / "empty.txt"
    f.write_bytes(b"")
    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
    refs = await _refs(source)
    assert len(refs) == 1
    ref = refs[0]
    assert ref.size == 0
    assert ref.content_hash == hashlib.sha256(b"").hexdigest()


# 1.8 same content at two paths ----------------------------------------------


async def test_local_source_same_content_two_paths(tmp_path):
    payload = b"identical content"
    (tmp_path / "a.txt").write_bytes(payload)
    (tmp_path / "b.txt").write_bytes(payload)

    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
    refs = await _refs(source)
    assert len(refs) == 2  # both listed; de-dup is the indexer's job
    assert {r.path.split(os.sep)[-1] for r in refs} == {"a.txt", "b.txt"}
    assert refs[0].doc_id == refs[1].doc_id  # content-addressed


# extra: read() returns the file's raw bytes ---------------------------------


async def test_local_source_read_returns_raw_bytes(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"raw payload \x00\x01")
    source = LocalFolderSource(_cfg(tmp_path, extensions=[".txt"]))
    ref = (await _refs(source))[0]
    assert source.read(ref) == b"raw payload \x00\x01"


async def test_local_source_connector_type():
    source = LocalFolderSource(LocalSourceConfig(path=".", extensions=[]))
    assert source.connector_type == "local"
