"""``SQLiteStateStore`` — the Phase 1 ``StateStore`` backend (M10, impl-plan §10.3).

SQLite in WAL mode with ``synchronous=NORMAL``: microsecond-scale local writes, crash-safe WAL
replay, concurrent readers + one writer, single-file portability. The manifest is the source of
truth (saga statuses); vectors are derived. All multi-row writes run inside :meth:`transaction`
(a re-entrant guard so nested calls join the outer transaction — sqlite has no nested ``BEGIN``).

``PRAGMA foreign_keys=ON`` + a ``chunks``→``documents`` FK makes a crashed commit leave a
consistent child-less state (doc rows and their chunk rows move together).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from open_rag.core import DocumentRecord
from open_rag.indexing.diff import ChunkRef
from open_rag.interfaces.state import StateStore

__all__ = ["SQLiteStateStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id            TEXT PRIMARY KEY,
    path              TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    metadata_hash     TEXT NOT NULL,
    mtime             REAL NOT NULL DEFAULT 0,
    size              INTEGER NOT NULL DEFAULT 0,
    parser_version    TEXT NOT NULL DEFAULT '',
    chunker_version   TEXT NOT NULL DEFAULT '',
    embed_model       TEXT NOT NULL DEFAULT '',
    embed_dims        INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    ingest_generation INTEGER NOT NULL DEFAULT 0,
    chunk_ids_json    TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS doc_paths (
    path       TEXT PRIMARY KEY,
    doc_id     TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS doc_paths_doc ON doc_paths(doc_id);
CREATE TABLE IF NOT EXISTS chunks (
    pos_key      TEXT PRIMARY KEY,
    doc_id       TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_id     TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    updated_at   TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
"""


class SQLiteStateStore(StateStore):
    """Manifest + chunk index + path mapping on a WAL-mode SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(path, isolation_level=None)  # autocommit; manual BEGIN
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._depth = 0  # >0 while a transaction() block is open (re-entrancy guard)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteStateStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- transactions ---------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self._depth += 1
        outer = self._depth == 1
        if outer:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            if outer:
                self._conn.execute("ROLLBACK")
            raise
        else:
            if outer:
                self._conn.execute("COMMIT")
        finally:
            self._depth -= 1

    # -- documents ------------------------------------------------------------

    def get(self, doc_id: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT doc_id, path, content_hash, metadata_hash, mtime, size, parser_version,"
            " chunker_version, embed_model, embed_dims, status, updated_at, ingest_generation,"
            " chunk_ids_json FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        return self._to_record(row) if row else None

    def get_by_path(self, path: str) -> DocumentRecord | None:
        row = self._conn.execute("SELECT doc_id FROM doc_paths WHERE path = ?", (path,)).fetchone()
        if row is None:
            return None
        return self.get(row[0])

    def all_doc_ids(self) -> list[str]:
        return [
            row[0] for row in self._conn.execute("SELECT doc_id FROM documents ORDER BY doc_id")
        ]

    def all_doc_ids_not_in(self, keep: list[str]) -> list[str]:
        keep_set = set(keep)
        return [d for d in self.all_doc_ids() if d not in keep_set]

    def upsert_doc(self, record: DocumentRecord) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO documents (doc_id, path, content_hash, metadata_hash, mtime, size,"
                " parser_version, chunker_version, embed_model, embed_dims, status, updated_at,"
                " ingest_generation, chunk_ids_json)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(doc_id) DO UPDATE SET"
                " path=excluded.path, content_hash=excluded.content_hash,"
                " metadata_hash=excluded.metadata_hash, mtime=excluded.mtime, size=excluded.size,"
                " parser_version=excluded.parser_version, chunker_version=excluded.chunker_version,"
                " embed_model=excluded.embed_model, embed_dims=excluded.embed_dims,"
                " status=excluded.status, updated_at=excluded.updated_at,"
                " ingest_generation=excluded.ingest_generation,"
                " chunk_ids_json=excluded.chunk_ids_json",
                (
                    record.doc_id,
                    record.path,
                    record.content_hash,
                    record.metadata_hash,
                    record.mtime,
                    record.size,
                    record.parser_version,
                    record.chunker_version,
                    record.embed_model,
                    record.embed_dims,
                    record.status,
                    record.updated_at,
                    record.ingest_generation,
                    json.dumps(record.chunk_ids),
                ),
            )
            self._conn.execute(
                "INSERT INTO doc_paths (path, doc_id, updated_at) VALUES (?,?,?)"
                " ON CONFLICT(path) DO UPDATE SET doc_id=excluded.doc_id",
                (record.path, record.doc_id, record.updated_at),
            )

    def delete_doc(self, doc_id: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.execute("DELETE FROM doc_paths WHERE doc_id=?", (doc_id,))
            self._conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    # -- chunk index ----------------------------------------------------------

    def replace_chunks(self, doc_id: str, chunks: list[ChunkRef]) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            self._conn.executemany(
                "INSERT INTO chunks (pos_key, doc_id, chunk_id, content_hash) VALUES (?,?,?,?)",
                [(r.pos_key, doc_id, r.chunk_id, r.content_hash) for r in chunks],
            )
            self._conn.execute(
                "UPDATE documents SET chunk_ids_json=? WHERE doc_id=?",
                (json.dumps([r.chunk_id for r in chunks]), doc_id),
            )

    def chunk_index(self, doc_id: str) -> dict[str, ChunkRef]:
        rows = self._conn.execute(
            "SELECT pos_key, chunk_id, content_hash FROM chunks WHERE doc_id=?", (doc_id,)
        )
        return {
            row[0]: ChunkRef(pos_key=row[0], chunk_id=row[1], content_hash=row[2]) for row in rows
        }

    # -- path mapping ---------------------------------------------------------

    def add_path(self, doc_id: str, path: str) -> None:
        with self.transaction():
            self._conn.execute(
                "INSERT INTO doc_paths (path, doc_id, updated_at) VALUES (?,?, '')"
                " ON CONFLICT(path) DO UPDATE SET doc_id=excluded.doc_id",
                (path, doc_id),
            )

    def remove_path(self, doc_id: str, path: str) -> None:
        with self.transaction():
            self._conn.execute("DELETE FROM doc_paths WHERE path=? AND doc_id=?", (path, doc_id))

    # -- row codec ------------------------------------------------------------

    @staticmethod
    def _to_record(row: tuple[Any, ...]) -> DocumentRecord:
        (
            doc_id,
            path,
            content_hash,
            metadata_hash,
            mtime,
            size,
            parser_version,
            chunker_version,
            embed_model,
            embed_dims,
            status,
            updated_at,
            ingest_generation,
            chunk_ids_json,
        ) = row
        return DocumentRecord(
            doc_id=doc_id,
            path=path,
            content_hash=content_hash,
            metadata_hash=metadata_hash,
            mtime=mtime,
            size=size,
            parser_version=parser_version,
            chunker_version=chunker_version,
            embed_model=embed_model,
            embed_dims=embed_dims,
            status=status,
            updated_at=updated_at,
            ingest_generation=ingest_generation,
            chunk_ids=json.loads(chunk_ids_json),
        )
