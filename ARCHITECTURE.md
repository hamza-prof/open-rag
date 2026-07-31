# ARCHITECTURE.md

Complete architecture of the OpenRAG Ingestion Platform. This is the design contract —
implementations must conform to what's described here. Update as the design evolves.

## Design principles

- Interfaces over implementations. Every stage is a pluggable interface with a registry.
- Configuration-driven assembly: the pipeline is built from config, not from hardcoded imports.
- Deterministic and reproducible in Phase 1 (no AI decision-making).
- Modular: each module is independently replaceable (e.g. swap the embedder via config only).
- Observable: structured logs + metrics at every stage.
- Extensible: new providers/cloud connectors are addable without modifying existing code.

## Pipeline overview

Raw documents flow through a fixed, ordered pipeline:

```
DocumentSource → Parser → MetadataExtractor → Chunker → Embedder → VectorStore
                                        ↑
                          IncrementalIndexer (diffs against current index)
```

Stages:

1. **DocumentSource** — enumerates documents to ingest (local folder, upload API; cloud connectors later).
2. **Parser** — converts each document into a normalized internal representation (text + structure).
3. **MetadataExtractor** — extracts metadata (filename, doc_id, page, section, headings, timestamps,
   source, tags).
4. **Chunker** — splits parsed content into chunks via a strategy (fixed/recursive/semantic/section).
5. **Embedder** — produces vectors for chunks.
6. **VectorStore** — persists vectors + metadata.
7. **IncrementalIndexer** — computes add/modify/delete diffs vs the current index so only affected
   chunks change; unchanged docs are a no-op. Removes obsolete vectors.

## Core interfaces

Each interface is an abstract base class (ABC) + a registry. Plugins register and are resolved by
config key. Every plugin must pass the shared contract test for its interface.

- `Parser` — `parse(document) -> ParsedDocument`
- `MetadataExtractor` — `extract(parsed_document) -> Metadata`
- `Chunker` — `chunk(parsed_document) -> list[Chunk]`
- `Embedder` — `embed(chunks) -> list[Vector]`
- `VectorStore` — `upsert(vectors, metadata)`, `search(query, k)`, `delete(ids)`, `list()`
- `DocumentSource` — `list_documents() -> Iterable[DocumentRef]`, `read(ref) -> Document`

## Plugin registry

A central registry maps config keys to implementations, discovered via entry points (or explicit
registration). The pipeline orchestrator reads config, resolves each stage from the registry, and
runs. Adding a provider = new package/module that registers itself; no edits to orchestrator.

## Incremental indexing

Content-addressed document identity (hash of content + source path) drives the diff:

- **New** document → parse → chunk → embed → upsert all chunks.
- **Modified** document → re-chunk → upsert affected chunks → delete chunks no longer present.
- **Deleted** document → delete all its vectors.
- **Unchanged** document → no-op (must be verified by an explicit test).

Webhook-triggered and background-worker updates are Phase 1 stretch / Phase 1+ targets.

## Configuration

Pydantic settings. Stages and their providers chosen from config, e.g.:

```yaml
source: { type: local, path: ./data }
parser: { type: pdf }
chunker: { type: recursive, chunk_size: 1024, overlap: 128 }
embedder: { type: ollama, model: nomic-embed-text, base_url: http://localhost:11434 }
vector_store: { type: qdrant, url: http://localhost:6333, collection: openrag }
```

## API & Dashboard

FastAPI service exposing: upload, ingestion job submission/status, pipeline config, chunk/metadata
inspection, logs. Dashboard is a thin web UI over the same API. Job processing may be sync (Phase 1)
then move to a queue/worker (later).

## Logging & monitoring

Every stage emits **structured logs + traces + metrics via Pydantic Logfire** (chosen for native
Pydantic-model integration and good visualization; OpenTelemetry export available if needed). Each log
entry/span carries: run_id, stage, doc_id, source, duration, counts, status, error.
Metrics: ingestion time, throughput, token usage, embedding latency, queue status, failures, retries.

## Deployment

Docker Compose runs the app + Qdrant (+ any backing services). Single `docker compose up` install.

## Open design questions

(to be resolved in planning; update here once decided)

- Job execution model: synchronous vs. queue/worker from the start?
- Chunk identity scheme for stable incremental updates across re-chunks?
- Default embedder provider to implement first?
- Default parser to implement first?