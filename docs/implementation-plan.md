# OpenRAG — Detailed Implementation Plan (Phase 1)

> Research-backed, implementation-oriented plan for Phase 1 (Production Ingestion Platform).
> Synthesized from 7 parallel research streams (OSS frameworks survey, parsing, chunking,
> embedding, vector stores, incremental indexing, plugin/orchestration/observability/Docker).
> **Status: DRAFT for user review.** Open decisions are flagged inline with `⚠️ DECISION`.
> See `ARCHITECTURE.md` for the design and `docs/phase-wise-implementation-plans.md` for the roadmap.

---

## 0. How to read this plan

This document is the engineering contract for Phase 1. It defines: the tech stack, the domain
model, every plugin interface + its contract test, the registry/config mechanism, the pipeline
orchestrator, each stage's specification, the incremental-indexing subsystem (the hardest part),
the API, dashboard, observability, testing, deployment, and a milestone breakdown with edge cases
and per-milestone verification criteria.

**Working methodology (from `CLAUDE.md`):** for each milestone — research → enumerate edge cases →
plan → approval → implement via TDD → verify before done. Do not declare a milestone done until its
tests + edge-case tests pass, lint/type-check is clean, contract tests pass, and `PROGRESS.md` is
updated. Apply the `andrej-karpathy` skill (simplicity, surgical changes, verifiable success criteria).

---

## 1. Confirmed decisions (locked)

| Area | Decision | Source |
|---|---|---|
| Language/runtime | Python 3.11+ | sensible default for RAG ingestion |
| API framework | FastAPI (async) | ecosystem, Pydantic-native |
| Config | Pydantic v2 + pydantic-settings, discriminated unions | per-provider schema switching |
| Vector DB (Phase 1) | Qdrant, gRPC, Cosine, scalar int8 quantization | research |
| Embedder (primary) | **Ollama API** (user has Pro plan) — first implementation | user decision |
| Embedder (2nd, to prove interface) | OpenAI text-embedding-3-small (hosted) | research |
| Observability/logging | **Pydantic Logfire** (logs + traces + metrics); local console exporter for tests/CI | user decision |
| State store (manifest) | SQLite in WAL mode behind a `StateStore` ABC | research |
| Plugin discovery | `importlib.metadata` entry points + decorator hybrid registry | research |
| Interfaces | ABC internally (shared utils + runtime enforcement) + Protocol publicly (zero coupling for 3rd parties) | research |
| Dashboard | Jinja2 + HTMX (+ Alpine.js for toggles) | research, no build step |
| Testing | pytest + pytest-asyncio + testcontainers; per-interface contract suites | research |
| Deployment | docker compose (app + qdrant + sqlite volume), multi-stage slim Dockerfile | research |
| Chunker (default) | Recursive, token-aware via pinned tokenizer, `chunk_size=1024 overlap=128` | research |
| Chunk IDs | `{strategy_version}::{doc_id}::{content_hash[:12]}` | research |
| Doc identity | Composite: stable `doc_id` + path mapping + content hash | research |
| Job execution (Phase 1) | FastAPI `BackgroundTasks` behind a `JobRunner` interface (swap to Huey/RQ/Celery later) | research |
| License target | MIT or Apache-2.0 (avoid Dify-style restrictions) | research |

## 2. Open decisions (all resolved 2026-07-31)

> **✅ DECISION A — PDF parser licensing → A1: Docling-first (MIT).** Approved 2026-07-31.
> PyMuPDF/PyMuPDF4LLM is **AGPL-3.0** (fastest clean-PDF path, <1ms/page, free embedded-TOC
> headings) but its network clause affects an OpenRAG SaaS. Docling is **MIT** (best open-source
> tables TEDS 0.887, reading order 0.900, CPU-runnable) but slower on clean digital PDFs. **Chosen:
> A1** — Docling-first, MIT only. Rationale: zero AGPL exposure, one dependency, simplest licensing
> story for an OSS project. A PyMuPDF tier (option A3) can be added later behind an explicit
> opt-in/AGPL flag if clean-PDF throughput becomes a blocker; not in scope for Phase 1. See M5b.

> **✅ DECISION B — First parser → Markdown first, then PDF.** Approved 2026-07-31. Research
> recommended PDF first (hardest format, hardens the `ParsedDocument` schema); the chosen path is
> the alternative: **Markdown first for the end-to-end skeleton (M5a) then PDF (M5b)** so a working
> pipeline exists early while PDF is still solved in the same phase. The shared `Parser` contract
> suite means the schema is hardened across all formats regardless of build order.

> **✅ DECISION C — Embedding determinism contract → accepted.** Approved 2026-07-31. Hosted APIs
> (OpenAI/Cohere/Voyage) are **not byte-deterministic** (~1 in 10 calls differ at ~5e-5); Ollama
> local is deterministic given fixed weights/device. Contract: cache embeddings by
> `model_version + content_hash`, compare vectors via cosine-with-tolerance, refuse to serve an
> index whose recorded `embed_model` ≠ runtime model. "Reproducible index" = same chunk IDs +
> same vectors-up-to-cosine-tolerance, **not** byte-identical. This is the contract Phase 1C tests
> against.

---

## 3. Tech stack & dependencies

**Core:** `fastapi`, `uvicorn[standard]`, `pydantic>=2`, `pydantic-settings`, `pyyaml` (config file),
`structlog` is NOT used — **`logfire`** is the observability layer. `httpx` (async HTTP for Ollama/
OpenAI). `tenacity` (retry/backoff). `anyio`/`asyncio`.

**Parsing:** `docling` (PDF fallback default), `markdown-it-py` + `mdit-py-plugins` (Markdown),
`trafilatura` + `beautifulsoup4` + `lxml` (HTML), `python-docx` (DOCX), `chardet` (TXT encoding).
PyMuPDF only if Decision A = A2/A3.

**Embedding:** `ollama` (or raw httpx to the Ollama API), `openai` (2nd provider), `tiktoken`
(token counting for OpenAI-aligned chunking).

**Vector store:** `qdrant-client` (async, gRPC).

**State:** `sqlite3` (stdlib) via `aiosqlite` for async access, or sync access in a threadpool.

**Testing:** `pytest`, `pytest-asyncio`, `pytest-cov`, `testcontainers[qdrant]`, `ruff`, `mypy`.

**Dashboard:** `jinja2`, `htmx` (vendor static), `pico.css` (optional classless styling).

**Deployment:** Docker multi-stage (`python:3.12-slim`), `docker compose`.

> Note on Logfire: it normally ships telemetry to Logfire cloud. For **tests and CI** configure a
> local **console exporter** so no network sink is required and runs stay offline/deterministic.
> For local dev, Logfire dev mode writes to console + (optionally) the Logfire dashboard.

---

## 4. Core domain models

A single `core` module owns the canonical types shared across stages. Frozen dataclasses, fully
type-hinted, JSON-serializable (datetimes via `.isoformat()`).

```python
# openrag/core/types.py  (sketch — finalize in Milestone 2)
DocumentRef       # source path/uri, mtime, size, mime
ParsedDocument    # source: Provenance, elements: list[Element], pages, toc, parser_version, is_complete
Element           # type: ElementType, text, element_id, metadata: ElementMetadata, table?: TableData
ElementMetadata   # page_number, coordinates, parent_id, heading_level, reading_order_index,
                  #   content_layer, languages, base_dir, ocr_confidence, provenance, extra
Chunk             # chunk_id, doc_id, text, content_hash, chunk_index, start_char/end_char,
                  #   token_count, strategy, strategy_version, heading_path, section_anchor,
                  #   content_type, page, source, metadata
Vector            # list[float]  (len == embedder dimension)
Record            # id, vector, metadata  (vector-store canonical)
ScoredDoc         # id, score (0..1 normalized), metadata, distance?
```

**Design rule:** the chunker's `Chunk.content_hash` is computed over **normalized** text (NFKC +
whitespace collapse) so trivial whitespace edits don't trigger re-embeds; `Chunk.chunk_id` is
derived from `(strategy_version, doc_id, section_anchor, content_hash)` (see §10).

**Edge cases baked into the model:** empty `ParsedDocument` (zero elements) is a valid state
represented explicitly, never a silent `[]` (emit `is_complete=False` + warnings); tables carry
`html` + grid cells; RTL pages carry `base_dir`; images carry refs not bytes.

---

## 5. Plugin interfaces & contract tests

Every stage is an ABC (internal, shared utils + `@abstractmethod` enforcement) and a Protocol
(public, structural, zero coupling for third-party plugins). Each interface ships a **contract
test suite** in `tests/contracts/` that **every implementation must pass** — this is what proves
"add a provider via config only" doesn't silently break.

| Interface | Signature (abbreviated) | Contract suite asserts |
|---|---|---|
| `DocumentSource` | `list_documents() -> Iterable[DocumentRef]`, `read(ref) -> bytes` | empty source → `[]`; partial/failed enumeration raises (no silent truncation); `read` returns bytes |
| `Parser` | `parse(source, *, password=None, ocr_enabled=True, page_numbers=None) -> ParsedDocument` | empty doc → `EmptyDocumentError`; password-protected → `PasswordProtectedError`; deterministic (same input+version → same elements); preserves page numbers + heading hierarchy |
| `MetadataExtractor` | `extract(parsed) -> dict` | missing fields → defaults/None, never raises on well-formed `ParsedDocument`; idempotent |
| `Chunker` | `chunk(parsed) -> list[Chunk]` | deterministic; empty doc → `[]`; `chunk_size<=0` / `overlap>=chunk_size` → `ValueError`; stable chunk IDs across re-runs; never emits empty-string chunks |
| `Embedder` | `async embed(texts: list[str]) -> list[Vector]` | `[]` → `[]` (no API call); `len(result)==len(texts)`; dim == config.dimension; oversize → policy; empty string → reject/skip per policy; dimension mismatch raises |
| `VectorStore` | `create_collection/upsert/search/delete/list/count/close` | idempotent upsert by id; delete-missing is no-op; dim mismatch raises; search returns k with normalized scores; collection auto-create |
| `StateStore` | `get/get_by_path/all_doc_ids/all_doc_ids_not_in/begin(txn)/acquire_doc_lock/find_stale_in_progress` | atomic txn (commit/rollback); lock acquire/release; no partial state after rollback |

**Contract test mechanics:** pytest base classes (`StoreContract`, `ChunkerContract`, …) with
overridable fixtures; concrete plugins subclass + inject config + cleanup. Run via
`pytest -m contract`. Integration contract tests (Qdrant) use a **session-scoped testcontainers**
Qdrant container; unit contract tests use `Fake*` in-memory implementations.

---

## 6. Plugin registry

Hybrid: a `PluginRegistry` maps `(kind, name)` → `PluginSpec(cls, config_model)`. Populated from:
(1) built-in `@register("store","qdrant")` decorators, and (2) `importlib.metadata` entry points
(`openrag.parsers`, `openrag.chunkers`, `openrag.embedders`, `openrag.stores`, `openrag.sources`,
`openrag.metadata`).

```python
def build(kind, name, raw_cfg, registry) -> Plugin:
    spec = registry.get(kind, name)           # raises KeyError w/ available names if missing
    cfg  = spec.config_model.model_validate(raw_cfg)  # per-provider Pydantic validation
    return spec.cls(cfg)
```

Rules: one bad plugin's `ImportError` on `.load()` must not kill discovery (wrap + log); duplicate
`(kind,name)` logs a warning (last wins); validate config against the registry **at startup**, not
first request.

Naming convention for third-party packages: `openrag-<provider>` (mirrors `<tech>-haystack`).
Ship test-mixin contracts so third-party providers prove conformance.

---

## 7. Config system

Pydantic v2 discriminated unions switch schema by a `type` literal per stage. `pydantic-settings`
merges: CLI/init > env (`OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama`) > dotenv > YAML file > defaults.

```yaml
source:   { type: local, path: ./data }
parser:   { type: docling, ocr_enabled: true }      # or { type: pymupdf } if Decision A2
metadata: { type: default }
chunker:  { type: recursive, chunk_size: 1024, overlap: 128, tokenizer: cl100k_base }
embedder: { type: ollama, model: nomic-embed-text, base_url: http://localhost:11434, dim: 768 }
store:    { type: qdrant, url: http://qdrant:6333, grpc_port: 6334, prefer_grpc: true,
            collection: openrag, distance: cosine, hnsw_m: 16, hnsw_ef_construct: 200,
            hnsw_ef_search: 128, quantization: scalar }
indexing: { cleanup: scoped_full, janitor_interval: 3600 }
jobs:     { runner: background }                    # background | huey (later)
```

Pitfalls to honor: nested models must be `BaseModel` not `BaseSettings`; discriminated unions need
≥2 members (keep a `noop`/`memory` variant for single-impl interfaces early on); discriminator key
must be present in raw config or Pydantic errors are confusing; secrets via a redacted `SecretStr`
type so serialized config never leaks keys.

---

## 8. Pipeline orchestrator

A `Pipeline` assembles stages from validated config, runs end-to-end async, emits per-stage
structured **Logfire** spans/logs/metrics, handles per-doc failures (`continue` default, `abort`
configurable), and returns a `RunReport`.

- `run_id` (correlation id) bound into Logfire context at job start; re-bind `doc_id` per-doc.
- Each stage wrapped: record duration, ok/err counters (Logfire metrics), emit `stage.start`/
  `stage.end`/`stage.error` spans with `{run_id, doc_id, stage, provider, config_hash, counts}`.
- CPU-bound parsing runs in a threadpool (`asyncio.to_thread`); I/O stages are `async`.
- Backpressure: bounded `asyncio.Semaphore`/queue between fast embedder and slow store.
- Idempotency: deterministic chunk IDs → vector upserts overwrite, never duplicate.
- `RunReport`: `{run_id, started, finished, n_docs_total/ok/failed, failed_doc_ids, per-stage results}`.
- Don't swallow `CancelledError`/`KeyboardInterrupt` — re-raise so Ctrl-C works.

---

## 9. Stage specifications

### 9.1 DocumentSource
- Phase 1: `LocalFolderSource` (walk dir, filter by extension/mime allowlist, yield `DocumentRef`
  with mtime+size) and `UploadSource` (files already streamed to the uploads volume by the API).
- Design the interface so cloud connectors (S3/GDrive/Notion/Confluence/GitHub) drop in later with
  no orchestrator changes — `list_documents`/`read` + a `connector_type` for pagination/auth.
- **Critical safety:** if `list_documents` raises (auth failure, 503), the indexer **aborts the whole
  pass and deletes nothing** — a permission error must never masquerade as a deletion (§10.6).

### 9.2 Parser
- PDF (Decision A): Docling-first; OCR via RapidOCR/Tesseract (CPU) for scanned pages; detect
  scanned pages via empty/garbled text layer. Preserve embedded TOC headings + page numbers +
  tables (grid + html). Handle: password-protected (`PasswordProtectedError`), empty
  (`EmptyDocumentError`), huge files (page-by-page iteration, free pages after processing, NDJSON
  streaming, subprocess timeout for untrusted uploads), corrupt files (Docling → pikepdf repair →
  retry), RTL (python-bidi + arabic-reshaper post-processing, carry `base_dir`).
- Markdown: `markdown-it-py` + frontmatter plugin; heading levels from `heading_open` token tag,
  source line numbers from `token.map`.
- HTML: `trafilatura` for main-content + boilerplate removal + metadata, markdown output.
- DOCX: `python-docx` (or unstructured) — headings via `paragraph.style.name`, tables via
  `document.tables`, page breaks via `RenderedPageBreak`/`WD_BREAK.PAGE`.
- TXT: `chardet` encoding detection, line-ending normalization, BOM stripping, soft heading
  heuristics only.
- All parsers stamp `parser_version` into `ParsedDocument` (part of the determinism contract).

### 9.3 MetadataExtractor
- Extract: filename, doc_id (content-addressed), page, section, headings, timestamps, source, tags.
- A `default` extractor derives standard fields from `ParsedDocument` + provenance; pluggable for
  connector-specific enrichers later. Never raises on well-formed input; missing → defaults/None.

### 9.4 Chunker
- Default `RecursiveChunker` (token-aware via pinned tokenizer matching the embedder, separator
  hierarchy `["\n\n","\n"," ",""]` + `"\n#{1,6} "` for Markdown/structured sources, `keep_separator`,
  `""` fallback guarantees termination). Reimplemented in-repo (not vendored LangChain) to control
  determinism and keep the dependency boundary explicit.
- `SectionChunker` (second; uses `ParsedDocument` heading tree; deterministic; highest quality for
  structured docs; degrades to recursive for oversized sections; tables split at row boundaries
  with header re-prepend; code blocks atomic).
- `FixedChunker` (char/token) for parity/benchmarks.
- `SemanticChunker` deferred (non-deterministic — uses embeddings; Phase 1+/3), gated behind a
  `strategy_version` namespace + pinned embedding model.
- Every chunker exposes `strategy` + `strategy_version` (fingerprint of all boundary-affecting
  params: type + chunk_size + overlap + tokenizer + separators). `BaseChunker` provides shared
  normalize/`content_hash`/`chunk_id`/token-count utilities.

### 9.5 Embedder (Ollama primary)
- `Embedder` Protocol + `EmbedderConfig` (provider, model, dimension, normalized, context_tokens,
  max_inputs_per_request, max_tokens_per_request, oversize policy, base_url, api_key_env).
- `OllamaEmbedder` (primary): call Ollama API (`/api/embed`), loop/parallelize (Ollama has no native
  batch), validate `len(vec)==dimension`, expose `normalized` + `estimate_tokens`. Pin model id
  into `strategy_version`. Deterministic given fixed weights/device.
- `OpenAIEmbedder` (2nd; proves the interface is provider-agnostic): async, batch ≤512 inputs ≤250K
  tokens, `tenacity` retry on 429/5xx honoring `Retry-After` + `x-ratelimit-*` headers, dimension
  validation per vector, cost+latency Logfire spans.
- Shared `batched_embed` helper (token-bounded batching, `assert len(out)==len(chunks)`).
- Edge cases: `[]`→`[]` (no call); empty string → reject/skip per policy; oversize →
  `error`/`truncate`/`split` (default `error`, chunker should prevent); mid-batch failure → discard
  partial, raise, orchestrator retries the batch; dim mismatch → `EmbeddingDimensionError`.
- Cache embeddings by `model_version + content_hash` (essential — hosted APIs aren't
  byte-deterministic; §12). The cache is a SQLite table in the `StateStore` (`embeddings(model_version,
  content_hash, vector BLOB, PRIMARY KEY(model_version, content_hash))`) so it is durable, shared
  across runs, and avoids re-embedding identical content after a crash/restart.

### 9.6 VectorStore (Qdrant)
- `QdrantVectorStore` via `AsyncQdrantClient` over gRPC; `create_collection` (auto if missing) with
  `VectorParams(size, Cosine)`, `HnswConfigDiff(m=16, ef_construct=200)`, scalar int8 quantization,
  `on_disk_payload=True`; create payload indexes **before** ingestion on `doc_id`, `source`,
  `content_hash`, `chunk_id` (uuid), `created_at` (datetime), `page` (integer), `status`.
- Canonical `Record`/`ScoredDoc`/`Filter` (MongoDB-style DSL: `$and/$or/$eq/$ne/$gte/$in/…`)
  transpiled to Qdrant `Filter`/`FieldCondition` per backend. Score normalized to 0..1.
- IDs: **UUIDv5** of `{doc_id}#{section}:{chunk_index}` → deterministic → idempotent upsert.
- Upsert in batches of 256 (or `upload_points`/`upload_collection` >100k), `wait=True` to surface
  dim-mismatch errors immediately, `tenacity` retry on `RemoteProtocolError` (safe — idempotent).
- Delete by ids or by filter (delete-missing is a no-op). Delete obsolete chunk IDs **last**.
- Collection-level metadata records `embedding_model` + `embedding_dimensions` + `pipeline_version`
  (Qdrant v1.16+); gate every run — if recorded dim ≠ runtime model dim, force a fresh collection
  (prevents silent dimension-mismatch corruption).

---

## 10. Incremental indexing (first-class subsystem)

This is the hardest, least-standardized part. Design summary (full detail in research):

### 10.1 Identity & change detection
- Composite identity: stable `doc_id` (decoupled from path) + `path→doc_id` mapping + content hash.
- Content hash = SHA-256 of **normalized** content; separate `metadata_hash` for cheap meta-only
  patches. mtime+size+ctime is a **fast-path skip hint only** — never the authority (mtime is
  forgeable via `touch -r`; ctime catches that).
- Classifications per doc: `UNCHANGED` (no-op), `ADDED`, `MODIFIED` (chunk diff), `MOVED`
  (rename, update path mapping + vector metadata, **zero embedding**), `DELETED`.

### 10.2 Chunk IDs & diffing
- `chunk_id = sha256(strategy_version, doc_id, section_anchor, content_hash)[:16]`; store
  `chunk_index`/`section_path`/`version` as **metadata, not in the ID** (so reordering doesn't
  change the ID). Namespace with `doc_id` to avoid cross-doc identical-text collisions (the Dify
  #35707 bug).
- Two-level hash gate: document hash (skip parse/chunk/embed if unchanged) → chunk hash (re-embed
  only changed chunks).
- `diff_chunk_sets(old, new)` keys on `pos_key` (`{doc_id}::{section}::{chunk_index}`) and compares
  `content_hash`: `added`/`removed`/`changed`/`unchanged`/`reordered`. Re-embed only
  `added`+`changed`; delete `removed`+`changed`-old vectors last; `reordered` → metadata-only update.

### 10.3 State store (SQLite/WAL)
- `documents(doc_id PK, source_path, content_hash, metadata_hash, mtime, size, chunker_version,
  embed_model, embed_dims, parser_version, chunk_ids JSON, status, ingest_generation, …)`.
- `StateStore` ABC with `get/get_by_path/all_doc_ids/all_doc_ids_not_in/begin(txn)/acquire_doc_lock/
  find_stale_in_progress`. Phase 1 = SQLite (WAL, `synchronous=NORMAL`); Postgres later is a
  connection-string change behind the ABC. SQLite chosen for: embedded/zero-config, true ACID,
  crash-safe WAL replay, concurrent readers + one writer, single-file portability, atomic manifest
  updates. **Not** in-vector-store-payload (can't represent docs-not-yet-indexed; slow scans; RAM
  tax) and **not** Redis (no rollback, weak durability).

### 10.4 Crash recovery (saga)
- Manifest-first saga: set `status=in_progress` (SQLite txn) → upsert vectors → `status=committed`.
- Compensations: if upsert fails, row stays `in_progress` → on restart retry (idempotent) or mark
  `failed`; a janitor reconciles `in_progress` rows older than a timeout (re-upsert or delete
  orphans). **Manifest is source of truth; vectors are derived.**
- Deletion runs **last** (Qdrant guidance) so mid-run searches see old+new, not a gap.

### 10.5 Reconciliation / cleanup
- Default `cleanup = scoped_full` (dodges the LangChain #22135 batch-size footgun). Built-in
  janitor pass at run end: `vectorstore.list()` IDs vs manifest chunk_ids → delete orphans,
  backfill missing, flag stale `in_progress`. Refuse to sync an **empty** incoming list (would
  wipe the collection); guard large deletion counts.

### 10.6 Edge cases (must have explicit tests)
- Same content at two paths → refcounting (path-level identity, embedding-level dedup; delete
  embedding only when last path reference goes).
- File modified but content identical (mtime changed, hash unchanged) → **no-op**.
- `chunk_id` collision across docs → namespaced by `doc_id` + collision-detection layer.
- Concurrent ingestion of same doc → per-doc lock (`acquire_doc_lock`) + DB unique constraint
  safety net + re-check state after lock; deterministic IDs make a double-run a no-op.
- Deleted source vs permission error → if `list_documents` raises, **abort, delete nothing**;
  partial enumeration never computes deletes; optional grace window of repeated misses before
  prune.
- Manifest corruption → SQLite online backup API for copies; `PRAGMA quick_check` +
  `cksumvfs` checksums; `.recover` for salvage; keep backups.
- Vector-store data loss, manifest intact → backfill by re-parsing/chunking/embedding from the
  manifest's record (possible only if `parser_version`/`chunker_version` still reproducible).

### 10.7 Reproducibility contract (§12 details)
Pin dated model snapshots + full config (`config_sha` in manifest); cache embeddings by
`model_version + content_hash`; treat vector equality as cosine-with-tolerance; refuse to serve an
index whose recorded `embed_model` ≠ runtime model.

---

## 11. API (FastAPI)

```
POST /api/v1/docs/upload         # stream multipart to disk (1MiB chunks), return doc_id (content hash)
POST /api/v1/jobs                # submit ingestion job (doc_ids or source spec) → 202 + job_id
GET  /api/v1/jobs/{job_id}       # status + RunReport
GET  /api/v1/docs/{doc_id}/chunks
GET  /api/v1/config / PUT /api/v1/config   # get/hot-reload (validate against registry)
GET  /api/v1/plugins             # list registered plugins by kind
GET  /api/v1/logs?run_id=...     # tail logs (SSE)
GET  /health                      # unauthenticated liveness (Docker healthcheck)
```

- Jobs run via `JobRunner` (interface); Phase 1 = `BackgroundJobRunner` (in-process). Swap to
  Huey/RQ/Celery later without touching endpoints. Job status state machine:
  `queued → running → completed | failed`.
- Large uploads: stream to disk with `shutil.copyfileobj(..., length=1<<20)` — never `await
  file.read()` into RAM. MIME/extension allowlist before writing. Content-hash `doc_id` →
  duplicate uploads idempotent.
- Async I/O stages; CPU-bound parsing in `asyncio.to_thread`.

---

## 12. Determinism & reproducibility contract

- Chunking is fully deterministic (same input + same `strategy_version` → same chunks/IDs/order).
- Embedding is **not** byte-deterministic for hosted APIs (Ollama local is deterministic given
  fixed weights). Therefore: (a) cache embeddings by `model_version + content_hash` so identical
  text never round-trips twice; (b) compare vectors via cosine with a tolerance, never byte-equality;
  (c) pin dated model snapshots + full pipeline config (`config_sha` stored in manifest); (d) the
  loader refuses to start if runtime `embed_model` ≠ manifest's recorded model; (e) a model/dim/
  chunker-version/parser-version change bumps `strategy_version` → new ID namespace → never silent
  drift. "Reproducible index" = same chunk IDs + same vectors-up-to-cosine-tolerance.
- Every chunk/vector carries `parser_version`, `chunker_version`, `embed_model`, `embed_dims`.

---

## 13. Observability (Logfire)

- **Pydantic Logfire** as the single observability layer: structured logs + spans + metrics with
  native Pydantic-model instrumentation and good visualization.
- Per-stage spans: `stage.start{run_id, doc_id, stage, provider, config_hash, input_count}` /
  `stage.end{output_count, latency_ms, status}` / `stage.error{...}`. `run_id` correlation across a
  pipeline run; `doc_id` re-bound per doc (Logfire context, async-safe per-task).
- Metrics: `openrag_stage_duration_seconds` (histogram, label `stage`), `openrag_stage_ok_total`/
  `openrag_stage_err_total` (counters), `openrag_docs_processed_total` (label `status`),
  `openrag_chunks_embedded_total`, `openrag_tokens_used_total`, `openrag_indexing_ops_total`
  (label `op`). **Low-cardinality labels only** — `doc_id`/`run_id` are log fields, not labels.
- **Tests/CI:** Logfire local console exporter (no network sink, offline/deterministic).
- **Optional:** expose `/metrics` via `prometheus-client` for Prometheus scrape if a Prometheus
  stack is desired (Logfire can also export OTLP). Keep default dependency-light.

---

## 14. Dashboard (Jinja2 + HTMX)

- Pages: jobs list/detail (+ live status via SSE/HTMX polling), upload, config view/edit, plugin
  list, chunk inspector (per doc_id), logs tail. One route returns full page or just the fragment
  based on `HX-Request` header. `hx-boost` for SPA-like nav. Pico.css optional.
- No build step, one language, trivial for OSS contributors to extend.

---

## 15. Testing strategy

- **Contract suites** per interface (`tests/contracts/`): every plugin must pass its interface's
  suite (idempotency, determinism, edge cases, dim validation). Run `pytest -m contract`.
- **Unit tests** (`tests/unit/`): pure logic (diff, hash, normalize, chunking math, filter
  translation) — fast, no external services. `Fake*` in-memory implementations for pipeline tests
  (no network/API keys).
- **Integration tests** (`tests/integration/`): real Qdrant via **session-scoped testcontainers**;
  real Ollama via a running local Ollama (or skip with `@pytest.mark.ollama`); full pipeline
  end-to-end incl. the **re-ingest unchanged doc = no-op** assertion and the **modified doc** chunk
  diff.
- **Edge-case tests:** every edge case in §10.6 + each stage's contract edge cases.
- pytest config: `asyncio_mode=auto`, `--strict-markers`, `--cov=openrag`, `--timeout=300`,
  markers `unit/integration/contract/slow/ollama`.
- TDD per `CLAUDE.md`: write failing test → make pass → refactor.

---

## 16. Deployment (Docker)

- Multi-stage `python:3.12-slim` Dockerfile: builder (venv + deps) → runtime (non-root user,
  `PYTHONUNBUFFERED=1`, `HEALTHCHECK` via `/health`).
- `docker compose`: `app` (build, port 8000, env overrides `OPENRAG_PIPELINE__*`, mounts `./data`
  and `config.yaml:ro`, `depends_on qdrant condition: service_healthy`) + `qdrant` (v1.16.x, ports
  6333/6334, volume `qdrant_data`, healthcheck via `/dev/tcp`). Optional Phase 2 `worker`/`prometheus`.
- One-command `docker compose up`. SQLite state lives on the `./data` volume (single file + WAL).

---

## 17. Phased delivery

Phase 1 is delivered in **five sequential phases** (1A–1E). Each phase is a group of milestones
with a single goal and an **exit gate** — a phase is not declared done until its exit-gate criteria
are met. Within a phase, milestones are small, independently verifiable, TDD.

**Per-milestone definition of done:** tests + edge-case tests pass, `ruff check`/
`ruff format --check`/`mypy` clean, contract tests pass (where applicable), `PROGRESS.md` +
`STUDY.md` updated.

> Phases 1A–1E together = the Phase 1 deliverable from `docs/phase-wise-implementation-plans.md`
> (the 5-phase roadmap). Phases 2–5 of the roadmap are out of scope here.

### Phase 1A — Foundation & skeleton
**Goal:** a buildable, lint/type-clean, testable repo with the core types and the plugin/config
mechanism in place (but no real providers yet). Everything later depends on this.

- **M1 — Project skeleton.** `pyproject.toml` (deps + ruff/mypy/pytest config + entry points),
  package layout, Dockerfile, `docker-compose.yml` (Qdrant), `.env.example`, CI lint/type/test
  workflow. **Verify:** `pytest` runs (empty green), `ruff`/`mypy` clean, `docker compose up`
  starts Qdrant healthy.
- **M2 — Core domain models.** `openrag/core/types.py` (DocumentRef, ParsedDocument, Element,
  ElementMetadata, TableData, Chunk, Vector, Record, ScoredDoc) + JSON (de)serialization + unit
  tests incl. edge cases (empty, single, unicode, datetime serialization, table spans). **Verify:**
  unit tests pass; `mypy` clean.
- **M3 — Interfaces, registry, config, contract suites.** ABCs + Protocols for all stages;
  `PluginRegistry` (decorator + entry-point discovery); Pydantic discriminated-union config +
  `pydantic-settings` loading + registry validation at startup; empty contract test base classes.
  **Verify:** a `Fake*` impl per interface passes its contract suite; config validation rejects an
  unknown `type` with a helpful error; env override works.

**Exit gate 1A:** `Fake*` implementations pass every interface contract suite; config loads +
validates against the registry; the empty pipeline can be assembled from config and run with no
real providers. No parsing/chunking/embedding code exists yet.

### Phase 1B — Sources & parsing
**Goal:** documents can be read from disk/uploads and parsed into `ParsedDocument` for Markdown,
PDF, HTML, DOCX, TXT, with structure (headings/pages/tables) preserved.

- **M4 — DocumentSource: local folder + upload.** `LocalFolderSource`, `UploadSource`; contract
  suite; edge cases (empty dir, nested, unsupported types, symlinks, permission errors → raises not
  truncates, huge dir streaming). **Verify:** contract + edge-case tests pass.
- **M5a — Parser: Markdown (end-to-end skeleton enabler).** `MarkdownParser` (markdown-it-py +
  frontmatter) → `ParsedDocument` with heading hierarchy + line numbers; contract suite; edge
  cases (empty, no headings, frontmatter only, code/tables, unicode). **Verify:** contract +
  edge-case tests; deterministic (same input+version → identical elements).
- **M5b — Parser: PDF (Decision A = A1, Docling-first).** `PDFParser` via Docling, scanned-page
  OCR, embedded TOC + tables + page numbers; edge cases (password-protected,
  empty, huge, corrupt, RTL, multi-column). **Verify:** contract + edge-case tests; deterministic;
  `<150MB` peak on a large test PDF.
- **M5c — Parsers: HTML, DOCX, TXT.** `trafilatura` (HTML), `python-docx` (DOCX), `chardet` (TXT
  encoding). **Verify:** each passes the `Parser` contract suite + format-specific edge cases.
- **M6 — MetadataExtractor.** `DefaultMetadataExtractor`; contract suite; edge cases (missing
  fields, duplicate ids, None). **Verify:** contract + edge-case tests; idempotent.

**Exit gate 1B:** a document from `LocalFolderSource` parses through any format parser to a
populated `ParsedDocument` with structure + metadata; all parsers pass the shared `Parser`
contract suite; permission errors raise rather than truncate.

### Phase 1C — Chunking & embedding (provider-agnostic plumbing)
**Goal:** `ParsedDocument` → chunks → vectors, with the **embedder interface proven
provider-agnostic** (Ollama primary for testing + a second provider passing the same contract).
This is the phase that validates your "plugin style → works for any embedder" expectation.

- **M7 — Chunkers.** `RecursiveChunker` (token-aware, pinned tokenizer), `FixedChunker`,
  `SectionChunker`; `BaseChunker` (normalize/content_hash/chunk_id/strategy_version); contract
  suite; edge cases (doc < chunk_size, chunk_size=0, overlap>=chunk_size, empty → [], huge
  paragraph, unicode/emoji boundaries, tables, code blocks, heading crossing). Defer
  `SemanticChunker`. **Verify:** contract + edge-case tests; **stable chunk IDs across re-runs**;
  deterministic.
- **M8 — Embedder: Ollama (primary) + OpenAI (interface proof).** `Embedder` Protocol +
  `EmbedderConfig` + `batched_embed` + `tenacity` retry; `OllamaEmbedder` (primary), `OpenAIEmbedder`
  (2nd); embedding cache (SQLite, keyed by `model_version+content_hash`); contract suite; edge
  cases (`[]`→`[]`, empty string, oversize policies, mid-batch failure, dim mismatch, 429).
  **Verify:** contract + edge-case tests; **both providers pass the same contract suite** (proves
  the interface is provider-agnostic — see the note in §2 / the user's question); `OllamaEmbedder`
  deterministic across runs.

**Exit gate 1C:** any chunker produces stable-ID chunks; `OllamaEmbedder` and `OpenAIEmbedder`
both pass the identical `Embedder` contract suite; switching `embedder.type` in config swaps the
provider with **zero pipeline code changes** (the plugin promise, demonstrated by test).

### Phase 1D — Vector store & incremental indexing (the core feature)
**Goal:** vectors persist in Qdrant, and re-ingestion is incremental — unchanged docs are a no-op,
modified docs update only affected chunks, deleted docs are purged, with crash-safe state.

- **M9 — VectorStore: Qdrant.** `QdrantVectorStore` (async gRPC, auto-create collection, payload
  indexes, int8 quant, UUIDv5 IDs, canonical Filter DSL → Qdrant, 0..1 score normalization); contract
  suite via testcontainers; edge cases (missing collection auto-create, dim mismatch, empty batch
  no-op, delete-missing no-op, concurrent upsert same id, huge batch chunking, connection-drop
  retry). **Verify:** contract + edge-case tests (testcontainers); idempotent upsert; collection
  metadata gates model/dim.
- **M10 — Incremental indexing.** `StateStore` (SQLite/WAL + ABC + txn/lock/janitor),
  `diff_chunk_sets`, `IncrementalIndexer.sync()`, saga crash recovery, `scoped_full` reconciliation
  janitor; integration tests; **edge cases §10.6 each with an explicit test**. **Verify:**
  **re-ingest unchanged corpus → `num_unchanged==N`, zero embed calls, zero vector writes** (the
  defining test); modified doc → only changed chunks re-embedded, orphans deleted; deleted doc →
  vectors + manifest row gone; moved doc → no embedding; permission-error source → abort, nothing
  deleted.

**Exit gate 1D:** an end-to-end run ingests a corpus into Qdrant via the indexer; a second run on
an unchanged corpus is a proven no-op (zero embed calls, zero vector writes); a modified/deleted/
moved doc produces exactly the expected diff; a crash mid-run leaves a reconcilable `in_progress`
state, not corruption.

### Phase 1E — Orchestration, delivery & operability
**Goal:** the pipeline runs as a job behind a FastAPI API with a dashboard, full observability, and
one-command Docker deployment.

- **M11 — Pipeline orchestrator + JobRunner.** `Pipeline` (async, per-stage Logfire spans/metrics,
  per-doc continue/abort, `RunReport`), `BackgroundJobRunner`; integration test: local folder →
  Qdrant end-to-end, then re-run = no-op. **Verify:** end-to-end integration test passes (ingest →
  then `vector_store.search` returns the ingested doc in top-k, proving the index is queryable —
  no LLM, just the existing `VectorStore.search` contract method); `RunReport` correct; Logfire
  spans present.
- **M12 — API (FastAPI).** All endpoints §11; per-endpoint tests incl. error cases; large-upload
  streaming test. **Verify:** endpoint tests pass; upload idempotent; job status correct.
- **M13 — Dashboard (Jinja2 + HTMX).** Jobs/upload/config/plugins/chunks/logs pages; HTMX
  fragment pattern. **Verify:** pages render; live job status updates; manual smoke test.
- **M14 — Observability hardening.** Logfire spans/metrics wired at every stage; local console
  exporter for tests; optional `/metrics`. **Verify:** spans/metrics present in a run; tests run
  offline (no network sink).
- **M15 — Docker deployment hardening.** Multi-stage slim Dockerfile, compose healthchecks,
  one-command install, container smoke test. **Verify:** `docker compose up` → healthy app +
  Qdrant; ingest via API succeeds; dashboard works.

**Exit gate 1E ( = Phase 1 done):** `docker compose up` brings up a healthy app + Qdrant; a user
can upload a folder via the dashboard, trigger ingestion, watch job status, inspect chunks, and
re-trigger to observe a no-op — all observable in Logfire, all covered by tests.

### Phase sequencing rules
- Phases are **strictly sequential**: 1B needs 1A's interfaces; 1C needs 1B's `ParsedDocument`;
  1D needs 1C's chunks/embeddings; 1E needs 1D's indexer. Do not start a phase before its
  predecessor's exit gate passes.
- Within a phase, milestones may be parallelized where independent (e.g. M5c parsers can be built
  in parallel), but the phase exit gate is a barrier — the next phase does not start until it's met.
- Exit-gate failures are bugs: fix and re-verify before advancing. Record fixes in `PROGRESS.md`.

---

## 18. Consolidated edge-case catalog (test each)

Empty docs/files • malformed/corrupt input • huge files (streaming + memory) • binary blobs
mislabeled as text • non-UTF-8 / BOM / CJK / RTL • password-protected PDFs • scanned PDFs •
multi-column layouts • tables (incl. as images, multi-page, merged cells) • footnotes • form fields
• `chunk_size<=0` / `overlap>=chunk_size` / `overlap<0` • doc smaller than chunk_size • single huge
paragraph • unicode/emoji token boundaries • chunk crossing a heading • code blocks • re-ingest
unchanged = no-op • modified doc fewer chunks (orphan removal) • deleted doc • same content two
paths (refcounting) • mtime changed but content identical • chunk_id collision across docs •
concurrent ingestion same doc • permission error masquerading as deletion • manifest corruption •
vector-store data loss (backfill) • embedder empty list / empty string / oversize / mid-batch
failure / 429 / dim mismatch / dim drift • vector-store missing collection / dim mismatch / empty
batch / delete-missing / concurrent upsert / connection drop • config unknown `type` / missing
discriminator / secret leakage in serialized config.

---

## 19. Out of scope for Phase 1 (explicitly deferred)

AI agents (Phase 3) • semantic chunking (non-deterministic; Phase 1+/3) • evaluation framework
(Phase 2) • enterprise auth/RBAC/multi-tenant (Phase 4) • cloud connectors beyond local/upload
(interface ready, impl later) • PPTX/Excel/images/emails parsers • Graph RAG / hybrid search /
re-ranking / HyDE (Phase 5) • durable distributed queue (Phase 2+; `JobRunner` interface ready now).

---

## 20. Verification of this plan against SE rules (self-check)

| SE rule (from CLAUDE.md) | How this plan satisfies it |
|---|---|
| Interfaces over implementations | Every stage is an ABC/Protocol behind a registry; providers added by config only |
| SOLID where practical | Each interface one responsibility; depend on abstractions; registry = OCP |
| Plugin-based / config-driven | Entry points + decorator registry + discriminated-union config; new provider = new package, no edits to existing code |
| Deterministic & reproducible (Phase 1) | Deterministic chunker + pinned tokenizer + `strategy_version` + config_sha + embedding cache; no AI decisions |
| Incremental indexing first-class | Dedicated subsystem (§10) with two-level hash gate, chunk diff, saga recovery, janitor, scoped_full |
| Cloud connectors addable later without refactoring | `DocumentSource` interface designed for it now |
| Structured logs + metrics every stage | Logfire spans/metrics per stage (§13) |
| Config-driven provider choice | YAML + env + discriminated unions; validated against registry at startup |
| Strong testing + edge cases | Contract suites per interface + edge-case catalog (§18) + TDD |
| Full type hints / clean architecture | Frozen dataclasses, `mypy` clean, `core`/`interfaces`/`pipeline`/plugin packages separated |
| Karpathy: simplicity / surgical / verifiable | One provider per stage first (prove the interface), minimum code, per-milestone verifiable success criteria |
| Don't rush: research → edge cases → plan → approval → implement | This plan IS the research+edge-cases+plan output; approval gates implementation |

---

## 21. Next step

Await your review. On approval (and after resolving Decision A/B/C), proceed milestone-by-milestone
under TDD, updating `PROGRESS.md` per milestone. No implementation starts until this plan is
approved.