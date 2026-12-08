"""Dedicated SQLite evaluation embedding cache (never touches ``state.db``)."""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path

from open_rag.core import Vector, ids
from open_rag.embedders._errors import EmbeddingDimensionError
from open_rag.interfaces.embedder import EmbedderProtocol

__all__ = ["CachedEmbedder", "SQLiteEvalCache"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_embeddings (
    model_version TEXT    NOT NULL,
    dim           INTEGER NOT NULL,
    content_hash  TEXT    NOT NULL,
    vector        BLOB    NOT NULL,
    PRIMARY KEY (model_version, dim, content_hash)
);
"""


def _pack(values: list[float]) -> bytes:
    return struct.pack(f"{len(values)}d", *values)


def _unpack(blob: bytes) -> list[float]:
    n = len(blob) // 8
    return list(struct.unpack(f"{n}d", blob))


class SQLiteEvalCache:
    """WAL-mode SQLite cache keyed on ``(model_version, dim, content_hash)``."""

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(p, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteEvalCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get(self, model_version: str, dim: int, content_hash: str) -> list[float] | None:
        row = self._conn.execute(
            "SELECT vector FROM eval_embeddings WHERE model_version=? AND dim=? AND content_hash=?",
            (model_version, dim, content_hash),
        ).fetchone()
        return _unpack(row[0]) if row else None

    def put(self, model_version: str, dim: int, content_hash: str, values: list[float]) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO eval_embeddings (model_version, dim, content_hash, vector) "
                "VALUES (?,?,?,?) "
                "ON CONFLICT(model_version, dim, content_hash) "
                "DO UPDATE SET vector=excluded.vector",
                (model_version, dim, content_hash, _pack(values)),
            )

    def put_many(self, rows: list[tuple[str, int, str, list[float]]]) -> None:
        if not rows:
            return
        with self._conn:
            self._conn.executemany(
                "INSERT INTO eval_embeddings (model_version, dim, content_hash, vector) "
                "VALUES (?,?,?,?) "
                "ON CONFLICT(model_version, dim, content_hash) "
                "DO UPDATE SET vector=excluded.vector",
                [(mv, d, h, _pack(v)) for mv, d, h, v in rows],
            )


class CachedEmbedder:
    """``EmbedderProtocol`` wrapper that caches vectors in ``SQLiteEvalCache`` and tracks stats."""

    def __init__(self, embedder: EmbedderProtocol, *, cache: SQLiteEvalCache | None = None) -> None:
        self._embedder = embedder
        self._cache = cache
        self.hits = 0
        self.misses = 0

    @property
    def model_version(self) -> str:
        return self._embedder.model_version

    @property
    def dim(self) -> int:
        return self._embedder.dim

    def reset_counts(self) -> None:
        self.hits = 0
        self.misses = 0

    async def embed(self, texts: list[str]) -> list[Vector]:
        if not texts:
            return []
        mv = self.model_version
        dim = self.dim
        keys = [ids.content_hash(t) for t in texts]

        key_to_text: dict[str, str] = {}
        key_positions: dict[str, list[int]] = {}
        for pos, (txt, key) in enumerate(zip(texts, keys, strict=True)):
            key_to_text.setdefault(key, txt)
            key_positions.setdefault(key, []).append(pos)

        out: list[Vector | None] = [None] * len(texts)
        missing_keys: list[str] = []

        for key in dict.fromkeys(keys):
            cached = self._cache.get(mv, dim, key) if self._cache is not None else None
            if cached is not None and len(cached) == dim:
                self.hits += 1
                vec = Vector(chunk_id="", values=cached, embed_dims=dim, embed_model=mv)
                for pos in key_positions[key]:
                    out[pos] = vec
            else:
                self.misses += 1
                missing_keys.append(key)

        if missing_keys:
            missing_texts = [key_to_text[k] for k in missing_keys]
            fresh_vecs = await self._embedder.embed(missing_texts)
            if len(fresh_vecs) != len(missing_keys):
                raise RuntimeError(
                    f"{mv}: embedder returned {len(fresh_vecs)} vectors "
                    f"for {len(missing_keys)} texts"
                )
            to_store: list[tuple[str, int, str, list[float]]] = []
            for key, vec in zip(missing_keys, fresh_vecs, strict=True):
                if len(vec.values) != dim or vec.embed_dims != dim:
                    raise EmbeddingDimensionError(
                        f"{mv}: expected dim {dim}, got {len(vec.values)}"
                    )
                stamped = Vector(chunk_id="", values=vec.values, embed_dims=dim, embed_model=mv)
                to_store.append((mv, dim, key, stamped.values))
                for pos in key_positions[key]:
                    out[pos] = stamped
            if self._cache is not None:
                self._cache.put_many(to_store)

        return [v for v in out if v is not None]
