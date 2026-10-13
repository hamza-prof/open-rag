"""SQLite-specific ``SQLiteStateStore`` behavior beyond the contract (M10 Task 2)."""

from __future__ import annotations

from pathlib import Path

from open_rag.core import DocumentRecord
from open_rag.indexing.diff import ChunkRef
from open_rag.indexing.state import SQLiteStateStore


def make_store(path: Path) -> SQLiteStateStore:
    return SQLiteStateStore(path)


def make_record(
    doc_id: str = "d-1",
    path: str = "/tmp/doc.md",
    status: str = "committed",
    chunk_ids: list[str] | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        path=path,
        content_hash=f"hash-{doc_id}",
        metadata_hash=f"mhash-{doc_id}",
        status=status,  # type: ignore[arg-type]
        updated_at="2026-10-14T00:00:00",
        chunk_ids=chunk_ids or [],
    )


def test_pragmas_wal_synchronous_foreign_keys(tmp_path) -> None:
    store = make_store(tmp_path / "state.db")
    try:
        assert store._conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert store._conn.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
        assert store._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    finally:
        store.close()


def test_chunks_fk_cascades_on_doc_delete(tmp_path) -> None:
    # The schema's ON DELETE CASCADE guarantees no chunk row can outlive its document row.
    store = make_store(tmp_path / "state.db")
    try:
        store.upsert_doc(make_record())
        store.replace_chunks("d-1", [ChunkRef("d-1::s::0", "sv::d-1::x", "h1")])
        store.delete_doc("d-1")
        n = store._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        n_paths = store._conn.execute("SELECT COUNT(*) FROM doc_paths").fetchone()[0]
        assert n == 0 and n_paths == 0
    finally:
        store.close()


def test_manifest_survives_reopen(tmp_path) -> None:
    # Crash/restart durability: reopen the same file — rows are still there (WAL replay).
    path = tmp_path / "state.db"
    store = make_store(path)
    try:
        store.upsert_doc(make_record())
        store.replace_chunks("d-1", [ChunkRef("d-1::s::0", "sv::d-1::x", "h1")])
    finally:
        store.close()
    store2 = make_store(path)
    try:
        # chunk_ids reflect the committed chunk rows (replace_chunks wrote them)
        assert store2.get("d-1") == make_record(chunk_ids=["sv::d-1::x"])
        assert store2.chunk_index("d-1")["d-1::s::0"].chunk_id == "sv::d-1::x"
    finally:
        store2.close()


def test_wal_sidecar_files_live_next_to_db(tmp_path) -> None:
    # WAL mode creates -wal/-shm sidecars while the connection is open; a caller copying
    # only the .db under load would be wrong. SQLite removes them at clean close (checkpoint).
    store = make_store(tmp_path / "state.db")
    try:
        store.upsert_doc(make_record())
        assert (tmp_path / "state.db-wal").exists()
    finally:
        store.close()
