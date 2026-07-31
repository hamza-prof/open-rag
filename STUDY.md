# STUDY.md

A running log of new tools, concepts, and techniques encountered while building OpenRAG — so the
human developer learns alongside the build. Add an entry whenever you touch something new.

## How to use this file

When implementation introduces a topic the developer may not know deeply, add a short entry:
- What it is (one paragraph).
- Why we're using it here.
- A reference link (docs/article) to learn more.
- Any gotchas learned in practice.

## Entries

> Newest on top.

(none yet)

## Suggested learning tracks (to fill as work progresses)

- **RAG ingestion fundamentals**: chunking strategies (fixed/recursive/semantic/section), trade-offs,
  overlap, why chunking quality dominates retrieval quality.
- **Incremental indexing**: content-addressed identity, chunk stability, idempotent upsert/delete.
- **Embeddings**: embedding models, dimensions, normalization, batching, cost vs. latency.
- **Vector databases**: HNSW/IVF/indexing, distance metrics (cosine/dot), collection management.
- **Plugin architecture**: ABCs, registry patterns, Python entry points.
- **Observability**: structured logging, metrics, tracing for pipelines.
- **Docker Compose**: multi-service orchestration for local-first install.

## Reference: project skills & philosophy

- Superpowers skills (see CLAUDE.md table) — the working methodology.
- Andrej Karpathy skill — first-principles, "build it to truly understand it", verify-by-running-it.