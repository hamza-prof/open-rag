"""In-memory and live-VectorStore retriever adapters for Phase 2A evaluation."""

from __future__ import annotations

import math
from collections.abc import Sequence

from open_rag.chunkers.base import _count_tokens
from open_rag.core import Chunk, Vector
from open_rag.eval.types import RetrievedChunk
from open_rag.interfaces.embedder import EmbedderProtocol
from open_rag.interfaces.store import VectorStoreProtocol

__all__ = ["InMemoryRetriever", "LiveStoreRetriever"]


def _cosine_normalized(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.5
    raw = sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb)
    return (raw + 1.0) / 2.0


class InMemoryRetriever:
    """Rank pre-embedded chunks in memory by normalized cosine similarity."""

    def __init__(
        self,
        *,
        chunks: list[Chunk],
        chunk_vectors: list[Vector],
        embedder: EmbedderProtocol,
    ) -> None:
        if len(chunks) != len(chunk_vectors):
            raise ValueError("chunks and chunk_vectors must have equal length")
        self._chunks = chunks
        self._vectors = chunk_vectors
        self._embedder = embedder
        self._tokens = [
            c.token_count if c.token_count is not None else _count_tokens(c.text) for c in chunks
        ]

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self._chunks or top_k <= 0:
            return []
        (q_vec,) = await self._embedder.embed([query])
        scored: list[tuple[float, str, int]] = []
        for idx, (chunk, vec) in enumerate(zip(self._chunks, self._vectors, strict=True)):
            score = _cosine_normalized(q_vec.values, vec.values)
            scored.append((score, chunk.chunk_id, idx))
        scored.sort(key=lambda item: (-item[0], item[1]))
        out: list[RetrievedChunk] = []
        for score, _, idx in scored[:top_k]:
            ch = self._chunks[idx]
            out.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    source=ch.source or "",
                    text=ch.text,
                    score=score,
                    token_count=self._tokens[idx],
                    section=ch.section,
                )
            )
        return out


class LiveStoreRetriever:
    """Query an already-ingested ``VectorStore`` via ``VectorStore.query``."""

    def __init__(
        self,
        *,
        store: VectorStoreProtocol,
        embedder: EmbedderProtocol,
    ) -> None:
        self._store = store
        self._embedder = embedder

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if top_k <= 0:
            return []
        (q_vec,) = await self._embedder.embed([query])
        hits = await self._store.query(q_vec.values, top_k)
        out: list[RetrievedChunk] = []
        for hit in hits:
            payload = hit.payload or {}
            text = str(payload.get("text") or "")
            source = str(payload.get("path") or payload.get("source") or "")
            doc_id = str(payload.get("doc_id") or "")
            raw_section = payload.get("section")
            section = str(raw_section) if raw_section else None
            out.append(
                RetrievedChunk(
                    chunk_id=hit.chunk_id,
                    doc_id=doc_id,
                    source=source,
                    text=text,
                    score=hit.score,
                    token_count=_count_tokens(text) if text else 0,
                    section=section,
                )
            )
        return out
