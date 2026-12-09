"""SQLite-specific ``SQLiteStateStore`` behavior beyond the contract (M10 Task 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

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
    updated_at: str = "2026-10-14T00:00:00",
) -> DocumentRecord:
    return DocumentRecord(
        doc_id=doc_id,
        path=path,
        content_hash=f"hash-{doc_id}",
        metadata_hash=f"mhash-{doc_id}",
        status=status,  # type: ignore[arg-type]
        updated_at=updated_at,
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


# -- Task 4: saga (7.12) + per-doc lock (7.8) ---------------------------------------------


def test_saga_in_progress_to_committed(tmp_path) -> None:
    # The saga is manifest status transitions: mark in_progress BEFORE touching vectors,
    # commit (with the new chunk ids) only after the store writes succeeded.
    from datetime import UTC, datetime

    store = make_store(tmp_path / "state.db")
    try:
        started = make_record(status="in_progress", updated_at=datetime.now(UTC).isoformat())
        store.upsert_doc(started)
        assert store.get("d-1").status == "in_progress"

        done = make_record(status="committed", chunk_ids=["sv::d-1::x"])
        store.upsert_doc(done)
        assert store.get("d-1").status == "committed"
        assert store.get("d-1").chunk_ids == ["sv::d-1::x"]
    finally:
        store.close()


def test_saga_rollback_reverts_status(tmp_path) -> None:
    # A re-ingest of a committed doc bumps it to in_progress, then the run fails -> rollback
    # must revert the whole row: still the previous committed record with its old chunk ids.
    store = make_store(tmp_path / "state.db")
    try:
        store.upsert_doc(make_record(chunk_ids=["sv::d-1::old"]))
        bumped = make_record(status="in_progress", chunk_ids=[], updated_at="2026-10-13T00:00:00")
        with pytest.raises(RuntimeError), store.transaction():  # store write fails inside txn
            store.upsert_doc(bumped)
            raise RuntimeError("vector upsert exploded")
        assert store.get("d-1") == make_record(chunk_ids=["sv::d-1::old"])
    finally:
        store.close()


def test_stale_in_progress_found_by_timeout(tmp_path) -> None:
    # Crash recovery: an in_progress row older than the timeout is dead-run evidence; a fresh
    # one and a committed one are not.
    from datetime import UTC, datetime

    store = make_store(tmp_path / "state.db")
    try:
        store.upsert_doc(
            make_record("d-old", status="in_progress", updated_at="2020-01-01T00:00:00")
        )
        store.upsert_doc(
            make_record(
                "d-fresh",
                status="in_progress",
                updated_at=datetime.now(UTC).isoformat(),
            )
        )
        store.upsert_doc(make_record("d-done", status="committed"))
        found = [r.doc_id for r in store.find_stale_in_progress(timeout=3600.0)]
        assert found == ["d-old"]
    finally:
        store.close()


def test_acquire_doc_lock_serializes(tmp_path) -> None:
    from open_rag.indexing._errors import StateLockHeldError

    store = make_store(tmp_path / "state.db")
    try:
        lock = store.acquire_doc_lock("d-1", "runner-a", ttl=60.0)
        assert lock.doc_id == "d-1" and lock.owner == "runner-a"
        with pytest.raises(StateLockHeldError, match="d-1"):
            store.acquire_doc_lock("d-1", "runner-b", ttl=60.0)
    finally:
        store.close()


def test_doc_lock_ttl_steal(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    from open_rag.indexing._errors import StateLockHeldError

    store = make_store(tmp_path / "state.db")
    try:
        # First acquisition is live -> refusal...
        store.acquire_doc_lock("d-1", "runner-a", ttl=60.0)
        with pytest.raises(StateLockHeldError):
            store.acquire_doc_lock("d-1", "runner-b", ttl=60.0)
        # ...simulate the holder's death by backdating the lease -> the steal succeeds.
        expired = datetime.now(UTC) - timedelta(seconds=1)
        store._conn.execute(
            "UPDATE doc_locks SET expires_at=? WHERE doc_id=?", (expired.timestamp(), "d-1")
        )
        lock = store.acquire_doc_lock("d-1", "runner-b", ttl=60.0)
        assert lock.owner == "runner-b"
    finally:
        store.close()


def test_release_doc_lock_allows_reacquire(tmp_path) -> None:

    store = make_store(tmp_path / "state.db")
    try:
        lock = store.acquire_doc_lock("d-1", "runner-a", ttl=60.0)
        store.release_doc_lock(lock)
        # A different owner takes it immediately...
        store.acquire_doc_lock("d-1", "runner-b", ttl=60.0)
        # ...and a stale holder cannot resurrect ownership by releasing again.
        store.release_doc_lock(lock)
        assert store._conn.execute("SELECT COUNT(*) FROM doc_locks").fetchone()[0] == 1
    finally:
        store.close()


# -- Task 5: per-collection single-writer lock (edge 7.14) ---------------------------------


def test_second_runner_refused_with_typed_error(tmp_path) -> None:

    from open_rag.indexing._errors import CollectionLockedError

    store = make_store(tmp_path / "state.db")
    try:
        store.acquire_collection_lock("proj", "runner-a", ttl=60.0)
        with pytest.raises(CollectionLockedError, match="proj"):
            store.acquire_collection_lock("proj", "runner-b", ttl=60.0)
        # A different collection is unaffected (the lock is per-collection, not global).
        store.acquire_collection_lock("other", "runner-b", ttl=60.0)
    finally:
        store.close()


def test_lock_expired_after_ttl_steals(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    from open_rag.indexing._errors import CollectionLockedError

    store = make_store(tmp_path / "state.db")
    try:
        store.acquire_collection_lock("proj", "runner-a", ttl=60.0)
        with pytest.raises(CollectionLockedError):
            store.acquire_collection_lock("proj", "runner-b", ttl=60.0)
        expired = datetime.now(UTC) - timedelta(seconds=1)
        store._conn.execute(
            "UPDATE collection_locks SET expires_at=? WHERE collection=?",
            (expired.timestamp(), "proj"),
        )
        lock = store.acquire_collection_lock("proj", "runner-b", ttl=60.0)
        assert lock.owner == "runner-b"
        # The old holder is displaced — it cannot extend a lock it no longer owns.
        stale = make_collection_lock("proj", "runner-a", 0.0)
        with pytest.raises(CollectionLockedError):
            store.extend_collection_lock(stale, ttl=60.0)
    finally:
        store.close()


def test_lock_released_allows_reacquire(tmp_path) -> None:

    store = make_store(tmp_path / "state.db")
    try:
        lock = store.acquire_collection_lock("proj", "runner-a", ttl=60.0)
        store.release_collection_lock(lock)
        store.acquire_collection_lock("proj", "runner-b", ttl=60.0)
        # Released owner cannot release (or resurrect) the new holder's lease.
        store.release_collection_lock(lock)
        still = store._conn.execute(
            "SELECT owner FROM collection_locks WHERE collection='proj'"
        ).fetchone()
        assert still[0] == "runner-b"
    finally:
        store.close()


def test_lease_extension_bumps_expiry(tmp_path) -> None:
    # A long-running sync heartbeats: extend_collection_lock pushes expires_at forward.

    store = make_store(tmp_path / "state.db")
    try:
        before = store.acquire_collection_lock("proj", "runner-a", ttl=1.0)
        after = store.extend_collection_lock(before, ttl=60.0)
        assert after.expires_at > before.expires_at
        row = store._conn.execute(
            "SELECT expires_at, owner FROM collection_locks WHERE collection='proj'"
        ).fetchone()
        assert row == (after.expires_at, "runner-a")
    finally:
        store.close()


def make_collection_lock(collection: str, owner: str, expires_at: float):
    from open_rag.interfaces.state import CollectionLock

    return CollectionLock(collection=collection, owner=owner, expires_at=expires_at)


def test_chunk_index_persists_text_and_section(tmp_path) -> None:
    store = make_store(tmp_path / "state.db")
    try:
        store.upsert_doc(make_record("d1", "/a.md"))
        ref = ChunkRef(
            pos_key="d1::Intro::0",
            chunk_id="c1",
            content_hash="ch1",
            text="Hello world chunk",
            section="Intro",
        )
        store.replace_chunks("d1", [ref])
        loaded = store.chunk_index("d1")
        assert loaded["d1::Intro::0"].chunk_id == "c1"
        assert loaded["d1::Intro::0"].content_hash == "ch1"
        assert loaded["d1::Intro::0"].text == "Hello world chunk"
        assert loaded["d1::Intro::0"].section == "Intro"
    finally:
        store.close()


def test_legacy_chunks_table_auto_migrates_text_and_section(tmp_path) -> None:
    import sqlite3

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            metadata_hash TEXT NOT NULL,
            mtime REAL NOT NULL DEFAULT 0,
            size INTEGER NOT NULL DEFAULT 0,
            parser_version TEXT NOT NULL DEFAULT '',
            chunker_version TEXT NOT NULL DEFAULT '',
            embed_model TEXT NOT NULL DEFAULT '',
            embed_dims INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            ingest_generation INTEGER NOT NULL DEFAULT 0,
            chunk_ids_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE chunks (
            pos_key TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            chunk_id TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT ''
        );
        INSERT INTO documents (doc_id, path, content_hash, metadata_hash, status, updated_at)
        VALUES ('d1', '/a.md', 'h1', 'm1', 'committed', '2026-01-01T00:00:00Z');
        INSERT INTO chunks (pos_key, doc_id, chunk_id, content_hash)
        VALUES ('d1::::0', 'd1', 'c0', 'ch0');
        """
    )
    conn.close()

    store = make_store(db_path)
    try:
        legacy = store.chunk_index("d1")
        assert legacy["d1::::0"].chunk_id == "c0"
        assert legacy["d1::::0"].text == ""
        assert legacy["d1::::0"].section == ""
        # Writing new chunks with text/section now works on the migrated DB.
        store.replace_chunks(
            "d1",
            [ChunkRef("d1::S1::0", "c1", "ch1", text="migrated body", section="S1")],
        )
        updated = store.chunk_index("d1")
        assert updated["d1::S1::0"].text == "migrated body"
        assert updated["d1::S1::0"].section == "S1"
    finally:
        store.close()
