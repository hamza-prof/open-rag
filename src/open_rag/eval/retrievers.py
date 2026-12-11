"""In-memory and live-VectorStore retriever adapters for Phase 2A evaluation."""

from __future__ import annotations

import importlib
import math
import operator
from collections.abc import Sequence
from typing import Any

from open_rag.chunkers.base import _count_tokens
from open_rag.core import Chunk, Vector
from open_rag.eval.types import RetrievedChunk
from open_rag.interfaces.embedder import EmbedderProtocol
from open_rag.interfaces.store import VectorStoreProtocol

__all__ = ["InMemoryRetriever", "LiveStoreRetriever"]


def _cosine_normalized(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(map(operator.mul, a, a)))
    nb = math.sqrt(sum(map(operator.mul, b, b)))
    if not na or not nb:
        return 0.5
    raw = float(sum(map(operator.mul, a, b))) / (na * nb)
    return max(0.0, min(1.0, (raw + 1.0) / 2.0))


def _normalize_vec(v: Sequence[float]) -> tuple[float, ...] | None:
    norm = math.sqrt(sum(map(operator.mul, v, v)))
    if not norm:
        return None
    inv = 1.0 / norm
    return tuple(x * inv for x in v)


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
        self._np: Any = None
        self._np_matrix: Any = None
        self._np_zero_mask: Any = None
        self._unit_vecs: list[tuple[float, ...] | None] = []

        if chunk_vectors:
            try:
                np: Any = importlib.import_module("numpy")

                mat = np.asarray([v.values for v in chunk_vectors], dtype=np.float64)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                zero_mask = norms[:, 0] == 0.0
                safe_norms = np.where(norms == 0.0, 1.0, norms)
                self._np = np
                self._np_matrix = mat / safe_norms
                self._np_zero_mask = zero_mask
            except Exception:
                self._unit_vecs = [_normalize_vec(v.values) for v in chunk_vectors]

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if not self._chunks or top_k <= 0:
            return []
        (q_vec,) = await self._embedder.embed([query])

        if self._np is not None and self._np_matrix is not None:
            np = self._np
            qv = np.asarray(q_vec.values, dtype=np.float64)
            q_norm = float(np.linalg.norm(qv))
            if q_norm == 0.0:
                scores_list = [0.5] * len(self._chunks)
            else:
                dots = self._np_matrix @ (qv / q_norm)
                norm_scores = np.clip((dots + 1.0) * 0.5, 0.0, 1.0)
                if self._np_zero_mask is not None:
                    norm_scores = np.where(self._np_zero_mask, 0.5, norm_scores)
                scores_list = norm_scores.tolist()
            scored = [
                (float(score), self._chunks[idx].chunk_id, idx)
                for idx, score in enumerate(scores_list)
            ]
        else:
            q_unit = _normalize_vec(q_vec.values)
            scored = []
            for idx, (chunk, c_unit) in enumerate(zip(self._chunks, self._unit_vecs, strict=True)):
                if q_unit is None or c_unit is None:
                    score = 0.5
                else:
                    raw = sum(map(operator.mul, q_unit, c_unit))
                    score = max(0.0, min(1.0, (raw + 1.0) / 2.0))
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
