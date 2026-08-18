"""Integration tests for ``UploadSource`` (M4).

These exercise the real ``UploadSource`` against a live filesystem upload directory — the same
shape the M12 ``POST /api/v1/upload`` endpoint will write to via atomic temp-file + rename. No
external service is required (``UploadSource`` is filesystem-only), but these live under
``tests/integration`` per the milestone plan because they exercise the source as an assembled
component over a realistic on-disk layout (nested subdirs, mixed extensions, live appends).
"""

from __future__ import annotations

import os

import pytest

from open_rag.config.models import UploadSourceConfig
from open_rag.sources.upload import UploadSource

pytestmark = pytest.mark.integration


async def _refs(source):
    return [ref async for ref in source.list_documents()]


async def test_upload_source_enumerates_recursive_mixed_extensions(tmp_path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 ...")
    (tmp_path / "inbox").mkdir()
    (tmp_path / "inbox" / "b.md").write_bytes(b"# title")
    (tmp_path / "inbox" / "deep").mkdir()
    (tmp_path / "inbox" / "deep" / "c.txt").write_bytes(b"plain")

    source = UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))
    refs = await _refs(source)
    names = sorted(r.path.split(os.sep)[-1] for r in refs)
    assert names == ["a.pdf", "b.md", "c.txt"]


async def test_upload_source_read_returns_bytes(tmp_path):
    payload = b"upload payload \x00\x02"
    (tmp_path / "doc.txt").write_bytes(payload)
    source = UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))
    ref = (await _refs(source))[0]
    assert source.read(ref) == payload


async def test_upload_source_sees_atomically_renamed_file(tmp_path):
    """Simulates the M12 endpoint's atomic write: write to a temp name, then rename. The
    finalized file (not the temp) must be enumerated."""
    temp = tmp_path / "doc.txt.part"
    temp.write_bytes(b"staging")
    final = tmp_path / "doc.txt"
    os.replace(temp, final)  # atomic rename

    source = UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))
    refs = await _refs(source)
    assert [r.path.split(os.sep)[-1] for r in refs] == ["doc.txt"]


async def test_upload_source_empty_dir(tmp_path):
    source = UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))
    assert await _refs(source) == []


async def test_upload_source_connector_type(tmp_path):
    source = UploadSource(UploadSourceConfig(upload_dir=str(tmp_path)))
    assert source.connector_type == "upload"
