"""Minimal pipeline-assembly helper (M3 exit-gate 1A only).

``assemble_pipeline(settings, registry)`` builds the six stages from config + registry.
``run_assembled(stages)`` runs a fake-only end-to-end pass (list → parse → metadata → chunk →
embed → upsert) and returns the number of chunks upserted.

This is a **throwaway proof-of-wiring**, NOT the M11 orchestrator: no ``RunReport``, no per-stage
Logfire spans, no ``JobRunner``, no error policy, no backpressure. M11 supersedes this file with
the real ``Pipeline``.

Note on the frozen ``Vector``: embedders emit vectors with ``chunk_id=""`` (the embedder doesn't
know the chunk); the runner backfills ``chunk_id`` by *reconstructing* the frozen dataclass, never
by mutating (``Vector`` is frozen).
"""

from __future__ import annotations

from typing import Any

from open_rag.config.settings import Settings
from open_rag.core import Vector
from open_rag.registry.registry import PluginRegistry

__all__ = ["assemble_pipeline", "run_assembled"]

# (registry kind, settings.pipeline attr) for every stage — identical for all six.
_STAGES: tuple[tuple[str, str], ...] = (
    ("source", "source"),
    ("parser", "parser"),
    ("metadata", "metadata"),
    ("chunker", "chunker"),
    ("embedder", "embedder"),
    ("store", "store"),
)


def assemble_pipeline(settings: Settings, registry: PluginRegistry) -> dict[str, Any]:
    """Build all six pipeline stages from ``settings`` via ``registry``."""
    pipeline = settings.pipeline
    return {
        attr: registry.build(
            kind,
            getattr(pipeline, attr).type,
            getattr(pipeline, attr).model_dump(),
        )
        for kind, attr in _STAGES
    }


async def run_assembled(stages: dict[str, Any]) -> int:
    """Run a fake-only end-to-end pass. Returns the number of chunks upserted."""
    src = stages["source"]
    parser = stages["parser"]
    meta = stages["metadata"]
    chunker = stages["chunker"]
    embedder = stages["embedder"]
    store = stages["store"]

    await store.ensure_collection(embedder.dim, embedder.model_version)
    n = 0
    async for ref in src.list_documents():
        raw = src.read(ref)
        parsed = parser.parse(ref, raw)
        _ = meta.extract(parsed)  # computed; persistence is an M11 concern
        chunks = chunker.chunk(parsed)
        texts = [c.text for c in chunks]
        raw_vecs = await embedder.embed(texts) if texts else []
        # backfill chunk_id on the frozen Vector by reconstruction
        vectors = [
            Vector(
                chunk_id=c.chunk_id,
                values=v.values,
                embed_dims=v.embed_dims,
                embed_model=v.embed_model,
            )
            for v, c in zip(raw_vecs, chunks, strict=False)
        ]
        payloads = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text} for c in chunks]
        if vectors:
            await store.upsert(vectors, payloads)
        n += len(chunks)
    return n
