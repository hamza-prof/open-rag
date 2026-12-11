<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/openrag-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/openrag-logo-light.svg" />
    <img src="assets/openrag-logo-light.svg" alt="OpenRAG" width="360" />
  </picture>
</p>

<p align="center">
  <strong>A deterministic, plugin-based, open-source RAG ingestion &amp; retrieval-evaluation platform.</strong><br/>
  Turn raw documents into clean, incrementally synced, measurably accurate vector indexes.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB.svg" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/version-0.1.0-2563EB.svg" alt="Version 0.1.0" />
  <img src="https://img.shields.io/badge/vector%20dbs-7%20supported-0F172A.svg" alt="7 Vector Databases" />
  <img src="https://img.shields.io/badge/chunkers-4%20strategies-0F172A.svg" alt="4 Chunking Strategies" />
</p>

---

## Table of Contents

- [Live Demos](#live-demos)
- [Why OpenRAG?](#why-openrag)
- [Quickstart (OpenAI + Qdrant)](#quickstart-openai--qdrant)
- [How to Update Configuration](#how-to-update-configuration)
- [Supported Vector Databases (7)](#supported-vector-databases-7)
- [Supported Chunking Strategies (4)](#supported-chunking-strategies-4)
- [Supported Embedding & LLM Providers (3)](#supported-embedding--llm-providers-3)
- [Supported Document Sources & Parsers](#supported-document-sources--parsers)
- [CLI Reference](#cli-reference)
- [FastAPI & SSE API Reference](#fastapi--sse-api-reference)
- [Retrieval Evaluation Benchmark](#retrieval-evaluation-benchmark)
- [Observability & Security](#observability--security)
- [Roadmap & Contributing](#roadmap--contributing)

---

## Live Demos

### Terminal CLI (`openrag ingest`, 0-embed re-run, `clean`, `dry-run --query`, `eval run`)

<p align="center">
  <img src="assets/demo-cli.gif" alt="OpenRAG Live CLI Demo" width="840" />
</p>

> Full HD recording: [assets/demo-cli.mp4](assets/demo-cli.mp4)

### Web Dashboard (`openrag serve` — Upload, Jobs, Clean, Playground, Evaluation Studio, Settings)

<p align="center">
  <img src="assets/demo-ui.gif" alt="OpenRAG Web Dashboard Live Demo" width="840" />
</p>

> Full HD recording: [assets/demo-ui.mp4](assets/demo-ui.mp4)

---

## Why OpenRAG?

Most RAG stacks glue ad-hoc loaders onto a vector DB and silently re-embed entire folders on every run. OpenRAG focuses on production ingestion engineering first:

- **Zero-waste incremental indexing:** Two-level hashing (document SHA-256 + chunk content hash) backed by a SQLite WAL manifest and embedding cache. Re-running `openrag ingest` on unchanged files performs **0 embeds and 0 vector writes**; file renames patch vector payload paths with **0 embeds**; crashes recover cleanly via a self-healing janitor (`openrag clean`).
- **Swap any component by configuration:** Every stage (`DocumentSource`, `Parser`, `MetadataExtractor`, `Chunker`, `Embedder`, `VectorStore`, `Generator`, `Evaluator`) is a plugin behind an ABC + Protocol interface and shared contract test suite — switch from OpenAI to OpenRouter/Ollama, or from Qdrant to Chroma/pgvector/LanceDB/Milvus/Weaviate/Pinecone, with **zero code changes**.
- **Built-in retrieval evaluation (`openrag eval`):** Objectively compare chunking strategies and embedding models at equal token budgets (`Hit@B`, `Recall`, `MRR`, `nDCG`, `evidence_split_rate`) with 95% bootstrap confidence intervals, paired A/B comparisons, and CI regression gates.
- **CLI + FastAPI + Offline Web Dashboard:** Run from the terminal, automate via REST/SSE endpoints, or manage uploads, jobs, janitor cleans, documents, chunk inspection, interactive **Chunk & Retrieval Playground** (`/playground`), **Evaluation Studio** (`/eval`), live configuration, and logs in a zero-CDN Jinja2 + HTMX UI.

```
DocumentSource → Parser → MetadataExtractor → Chunker → Embedder → VectorStore
                                      ↑
                IncrementalIndexer + SQLite WAL State & Embedding Cache
                                      ↑
            CLI (`openrag`) · FastAPI (`/api/v1/*`) · HTMX Web Dashboard (`/`)
```

---

## Quickstart (OpenAI + Qdrant)

### Option 1 — Local CLI & Web Dashboard

```bash
git clone https://github.com/hamza-prof/open-rag.git
cd open-rag
python -m venv .venv && source .venv/bin/activate

# Install core package (+ [parsers] for PDF/DOCX/HTML/TXT)
pip install -e ".[parsers]"

# Set your OpenAI API key (or copy .env.example -> .env)
export OPENAI_API_KEY="sk-..."

# Start Qdrant vector database (or use zero-Docker Chroma / LanceDB / Milvus Lite below)
docker compose up -d qdrant

# Add documents to ./data and ingest incrementally
mkdir -p data && echo "# Hello OpenRAG" > data/hello.md
openrag ingest             # live per-file progress
openrag ingest             # re-run: 0 embeds, 0 writes ("up to date")
openrag status             # inspect indexed documents & chunks
openrag clean              # janitor: remove orphans, backfill missing vectors

# Start FastAPI + Web Dashboard on http://127.0.0.1:8000
openrag serve
```

### Option 2 — Docker Compose (App + Qdrant)

```bash
cp .env.example .env       # add your OPENAI_API_KEY inside .env
docker compose up --build -d

# Web Dashboard: http://127.0.0.1:8000/
# OpenAPI Docs:  http://127.0.0.1:8000/docs
# Health Check:  http://127.0.0.1:8000/health
# Prometheus:    http://127.0.0.1:8000/metrics
```

> Need PDF/DOCX/HTML/TXT parsers inside the container? Build with:
> `OPENRAG_DOCKER_EXTRAS="[parsers]" docker compose up --build -d`
>
> Port `8000` already in use? Override with `OPENRAG_PORT=8080 docker compose up -d`.

---

## How to Update Configuration

OpenRAG validates all configuration via Pydantic v2 discriminated unions (`Settings`) with strict precedence (highest wins):

```
Explicit init kwargs  >  Shell environment variables  >  .env file  >  config.yaml  >  Plugin defaults
```

There are **4 ways** to configure or update OpenRAG:

### 1. Edit `config.yaml` (Persistent Project Config)

The default [config.yaml](config.yaml) defines every pipeline stage, state database path, and API limit:

```yaml
pipeline:
  source:
    type: local                  # local | upload
    path: ./data
  parser:
    type: auto                   # auto | markdown | pdf | html | docx | txt
  metadata:
    type: default
    tags: []                     # optional static tags added to every document
  chunker:
    type: recursive              # recursive | fixed | section | semantic
    chunk_size: 1024
    overlap: 128
  embedder:
    type: openai                 # openai | openrouter | ollama
    model: text-embedding-3-small
    dim: 1536
  store:
    type: qdrant                 # qdrant | chroma | lancedb | milvus | pgvector | weaviate | pinecone
    host: localhost
    grpc_port: 6334
    collection: openrag

state:
  path: .openrag/state.db        # SQLite WAL manifest, chunk index, locks, embedding cache

api:
  max_upload_bytes: 104857600    # 100 MiB streaming upload cap
```

Use a custom config file anytime with `--config` (CLI) or `OPENRAG_CONFIG_PATH` (server):

```bash
openrag --config prod.yaml ingest
OPENRAG_CONFIG_PATH=prod.yaml openrag serve
```

### 2. Override via Environment Variables or `.env` (Per-Environment & Secrets)

Prefix any setting with `OPENRAG_` and separate nested keys with double underscores (`__`). API keys (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`) are read automatically from your environment or local `.env` file:

```bash
# Switch embedding model to text-embedding-3-large without editing config.yaml
export OPENAI_API_KEY="sk-..."
export OPENRAG_PIPELINE__EMBEDDER__TYPE=openai
export OPENRAG_PIPELINE__EMBEDDER__MODEL=text-embedding-3-large
export OPENRAG_PIPELINE__EMBEDDER__DIM=3072

# Switch chunking strategy to section-aware (512 max tokens)
export OPENRAG_PIPELINE__CHUNKER__TYPE=section
export OPENRAG_PIPELINE__CHUNKER__MAX_CHUNK_SIZE=512

# Switch vector store to local embedded Chroma (zero Docker required!)
export OPENRAG_PIPELINE__STORE__TYPE=chroma
export OPENRAG_PIPELINE__STORE__PATH=.openrag/chroma
export OPENRAG_PIPELINE__STORE__COLLECTION=openrag

# Increase max HTTP upload size to 250 MiB & move state DB
export OPENRAG_API__MAX_UPLOAD_BYTES=262144000
export OPENRAG_STATE__PATH=/var/lib/openrag/state.db
```

### 3. Update Live in the Web Dashboard (`/settings` or `/config`)

When running `openrag serve`, open `http://127.0.0.1:8000`:
- **`/settings` (Visual Settings Editor):** Pick any Source, Parser, Metadata, Chunker, Embedder, or Vector Store from dropdowns — fields dynamically adapt per provider (e.g., selecting Pinecone swaps local host fields for index/namespace/cloud/region).
- **`/config` (Raw YAML Editor):** Edit the full YAML directly with instant schema & plugin validation.
- **Safety rules:** Secret fields (`api_key`, `dsn`, `token`) are always masked as `**********` and preserved when unchanged; updates are blocked with `409 Conflict` while an ingestion job is actively running; changes hot-reload in memory without overwriting `config.yaml` on disk.

### 4. Hot-Reload via REST API (`GET / PUT /api/v1/config`)

```bash
# Inspect active config (secrets automatically redacted as "**********")
curl -s http://127.0.0.1:8000/api/v1/config | jq

# Hot-reload chunker & embedder config in memory (returns 422 on bad schema, 409 if job running)
curl -X PUT http://127.0.0.1:8000/api/v1/config \
  -H "Content-Type: application/json" \
  -d '{
    "pipeline": {
      "source": {"type": "local", "path": "./data"},
      "parser": {"type": "auto"},
      "chunker": {"type": "section", "max_chunk_size": 512},
      "embedder": {"type": "openai", "model": "text-embedding-3-small", "dim": 1536},
      "store": {"type": "qdrant", "host": "localhost", "grpc_port": 6334, "collection": "openrag"}
    }
  }'
```

---

## Supported Vector Databases (7)

Every vector store implements the same `VectorStore` interface (`ensure_collection`, `upsert`, `delete`, `delete_by_filter`, `set_payload`, `list_ids`, `query`), enforces **pre-write dimension & model gates** (`StoreDimensionError` / `StoreMetadataError`), normalizes cosine scores into **`[0, 1]`**, and supports OpenRAG's canonical metadata filter DSL.

| Vector Database | `type` | Install Extra | Deployment Modes | Live Status |
|---|---|---|---|---|
| **Qdrant** *(default)* | `qdrant` | core (included) | Local Docker, Qdrant Cloud (gRPC + INT8 scalar quantization) | **Live-verified** (30/30) |
| **Chroma** | `chroma` | `pip install -e ".[chroma]"` | Local persistent dir (no Docker), ephemeral, HTTP server | **Live-verified** (13/13) |
| **LanceDB** | `lancedb` | `pip install -e ".[lancedb]"` | Embedded local dir (no Docker), LanceDB Cloud | **Live-verified** (13/13) |
| **Milvus / Milvus Lite** | `milvus` | `pip install -e ".[milvus]"` | Local `.db` file via Milvus Lite (no Docker), remote Milvus / Zilliz | **Live-verified** (13/13) |
| **PostgreSQL + pgvector** | `pgvector` | `pip install -e ".[pgvector]"` | Self-hosted Postgres, Supabase, Neon, RDS (async `psycopg` + HNSW) | **Live-verified** (13/13) |
| **Weaviate** | `weaviate` | `pip install -e ".[weaviate]"` | Local Docker (v1.32+), Weaviate Cloud (`weaviate-client` v4 async) | **Live-verified** (13/13) |
| **Pinecone** | `pinecone` | `pip install -e ".[pinecone]"` | Pinecone Serverless (namespaced index) | Contract-tested (stubbed) |

Install all optional vector store SDKs at once with `pip install -e ".[stores]"`.

<details>
<summary><strong>Copy-paste YAML configs for all 7 Vector Databases</strong></summary>

```yaml
# 1. Qdrant (default — gRPC + INT8 scalar quantization)
store:
  type: qdrant
  host: localhost          # or https://your-cluster.qdrant.io
  grpc_port: 6334
  prefer_grpc: true
  collection: openrag
  quantization: scalar     # scalar | none

# 2. Chroma (zero-Docker persistent local folder, or host/port for server)
store:
  type: chroma
  path: .openrag/chroma
  collection: openrag

# 3. LanceDB (zero-Docker embedded columnar store, or LanceDB Cloud URI)
store:
  type: lancedb
  uri: .openrag/lancedb
  collection: openrag

# 4. Milvus / Milvus Lite (zero-Docker local .db file, or remote http://host:19530)
store:
  type: milvus
  uri: .openrag/milvus.db
  collection: openrag
  consistency_level: Strong

# 5. PostgreSQL + pgvector (DSN is a SecretStr — prefer OPENRAG_PIPELINE__STORE__DSN)
store:
  type: pgvector
  dsn: postgresql://user:pass@localhost:5432/openrag
  collection: openrag
  schema_name: public

# 6. Weaviate (v4 async client, Weaviate server >= 1.32)
store:
  type: weaviate
  url: http://localhost:8080
  grpc_port: 50051
  collection: Openrag

# 7. Pinecone Serverless (prefer env var for api_key)
store:
  type: pinecone
  api_key: pcsk_...
  index_name: openrag
  namespace: default
  cloud: aws
  region: us-east-1
```

</details>

---

## Supported Chunking Strategies (4)

All 4 chunkers are **element-aware** (tables and code blocks remain atomic units rather than being shredded mid-row, headings act as section metadata context, and every chunk receives a deterministic ID `{strategy_version}::{doc_id}::{content_hash[:16]}`).

| Strategy | `type` | How It Splits | Key Parameters | Best For |
|---|---|---|---|---|
| **Recursive** *(default)* | `recursive` | Hierarchical separators (paragraphs → lines → sentences → tokens) with token overlap | `chunk_size` (1024), `overlap` (128), `tokenizer` (`cl100k_base`) | General-purpose mixed docs |
| **Section** | `section` | Hard splits at Markdown / PDF headings (`H1`–`H6`); sub-splits long sections cleanly | `max_chunk_size` (1024), `tokenizer` (`cl100k_base`) | Structured docs, technical manuals, specs *(highest nDCG in our benchmark)* |
| **Semantic** | `semantic` | Embeds adjacent sentences and splits whenever cosine similarity drops below threshold | `provider` (`openai`\|`openrouter`\|`ollama`), `embed_model`, `max_chunk_size` (1024), `similarity_threshold` (0.5) | Long narrative prose, transcripts, multi-topic docs without headings |
| **Fixed** | `fixed` | Strict fixed-size token windows with configurable overlap | `chunk_size` (required), `overlap` (0), `tokenizer` (`cl100k_base`) | Baselines, uniform-length indexing |

<details>
<summary><strong>Copy-paste YAML configs for all 4 Chunking Strategies</strong></summary>

```yaml
# 1. Recursive (default)
chunker:
  type: recursive
  chunk_size: 1024
  overlap: 128
  tokenizer: cl100k_base

# 2. Section-aware
chunker:
  type: section
  max_chunk_size: 512
  tokenizer: cl100k_base

# 3. Semantic (embedding similarity boundary detection)
chunker:
  type: semantic
  provider: openai                      # openai | openrouter | ollama
  embed_model: text-embedding-3-small
  max_chunk_size: 512
  similarity_threshold: 0.5             # [0.0, 1.0] — higher = more splits

# 4. Fixed token window
chunker:
  type: fixed
  chunk_size: 512
  overlap: 64
```

</details>

---

## Supported Embedding & LLM Providers (3)

All embedders share batch deduplication, local SQLite embedding caching (`(model_version, content_hash)`), dimension validation, per-item fallback on failed batches, and `tenacity` retries honoring `Retry-After` headers.

| Provider | `type` | Default Embedding Model | Default LLM Generator (`eval draft`) | Notes |
|---|---|---|---|---|
| **OpenAI** *(default)* | `openai` | `text-embedding-3-small` (`dim: 1536`) · also supports `text-embedding-3-large` (`dim: 3072`) | `gpt-4o-mini` | Automatic client-side `tiktoken` truncation at 8,191 tokens; reads `OPENAI_API_KEY` |
| **OpenRouter** | `openrouter` | `nvidia/nemotron-3.5-embed-1b:free` (`dim: 2048`) | `openrouter/free` | Access free & paid embedding/chat models via `OPENROUTER_API_KEY` |
| **Ollama** | `ollama` | `nomic-embed-text` (`dim: 768`) · also tested with `bge-m3-cpu` (`dim: 1024`) | `llama3.2` | 100% local/offline; zero API cost |

```yaml
# OpenAI (default)
embedder:
  type: openai
  model: text-embedding-3-small
  dim: 1536

# OpenRouter (free or paid)
embedder:
  type: openrouter
  model: nvidia/nemotron-3.5-embed-1b:free
  dim: 2048

# Local Ollama (offline)
embedder:
  type: ollama
  host: http://localhost:11434
  model: nomic-embed-text
  dim: 768
```

---

## Supported Document Sources & Parsers

| Stage | Plugin `type` | Formats / Behavior | Extra Required |
|---|---|---|---|
| **Source** | `local` | Walks a local folder recursively with SHA-256 content hashing and extension filtering | core |
| **Source** | `upload` | Reads files written by `POST /api/v1/docs/upload` (deduplicated by content hash) | core |
| **Parser** | `auto` *(default)* | Routes each file by extension (`.md`, `.pdf`, `.html`, `.docx`, `.txt`); lazily instantiates heavy parsers only when matching files exist | core |
| **Parser** | `markdown` | `markdown-it-py` with heading hierarchy, YAML frontmatter, line numbers, atomic code & tables | core |
| **Parser** | `pdf` | Docling layout-aware PDF parser with tables, page numbers, and OCR support for scanned PDFs | `[parsers]` |
| **Parser** | `html` | Hybrid Trafilatura main-content extraction + BeautifulSoup structure/table fallback | `[parsers]` |
| **Parser** | `docx` | `python-docx` headings, paragraphs, tables, and synthetic page tracking | `[parsers]` |
| **Parser** | `txt` | `charset-normalizer` automatic encoding detection (UTF-8, Latin-1, UTF-16, etc.) | `[parsers]` |
| **Metadata** | `default` | Extracts file/parser timestamps, source paths, and configured `tags` | core |

---

## CLI Reference

```bash
# Core ingestion & index maintenance
openrag ingest [--quiet] [--force]         # incremental sync (--force allows deleting most/all of index)
openrag status                             # manifest summary (read-only; never creates DB)
openrag clean                              # janitor: remove orphan vectors, backfill missing, repair stale runs
openrag serve [--host 127.0.0.1] [--port 8000] [--reload]

# Dry-run chunkers & embedding models in memory (writes nothing to state DB or vector store)
openrag dry-run --chunker recursive,section,semantic --chunk-size 256,512,1024
openrag dry-run --chunk-size 256,512 --query "how does incremental indexing work?" \
                --model text-embedding-3-small,text-embedding-3-large@3072

# Phase 2A retrieval & chunking evaluation
openrag eval draft --out eval/golden.jsonl --provider openai --model gpt-4o-mini --num-questions 3
openrag eval validate --dataset eval/golden.jsonl
openrag eval run --dataset eval/golden.jsonl \
                 --chunker recursive,fixed,section,semantic \
                 --chunk-size 256,512,1024 \
                 --model openai::text-embedding-3-small,openai::text-embedding-3-large@3072 \
                 --out eval/report.json --markdown eval/report.md
openrag eval run --live --dataset eval/golden.jsonl
openrag eval compare eval/baseline.json eval/candidate.json
```

---

## FastAPI & SSE API Reference

Start the server with `openrag serve` (default `http://127.0.0.1:8000`). Interactive Swagger docs are served at `/docs`.

| Method & Endpoint | Description |
|---|---|
| `GET /health` | Liveness check (`{"status": "ok", "version": "0.1.0"}`) |
| `GET /metrics` | Prometheus-format low-cardinality counters (`openrag_runs_total`, `openrag_docs_total`, `openrag_stage_duration_seconds`) |
| `POST /api/v1/docs/upload` | Streaming multipart upload (1 MiB chunks, SHA-256 idempotency, path-traversal safe; pass `?ingest=true` to auto-trigger sync) |
| `POST /api/v1/jobs` | Trigger an async ingestion job (`202 Accepted`; body `{"allow_wipe": false}`) |
| `GET /api/v1/jobs` · `GET /api/v1/jobs/{id}` | List jobs (newest-first) or inspect job state, counts, and errors |
| `DELETE /api/v1/jobs/{id}` | Cancel an active job cleanly and release locks (`409` if already finished) |
| `POST /api/v1/clean` | Run the self-healing index janitor on demand (`orphans_deleted`, `backfilled_docs`, `stale_repaired`) |
| `GET /api/v1/docs` · `GET /api/v1/docs/{id}/chunks` | List indexed documents or inspect stored chunk text, section, and `pos_key` |
| `POST /api/v1/playground/query` | Live retrieval tester against the configured VectorStore (`top_k`, `token_budget`, canonical metadata filters) |
| `POST /api/v1/playground/chunk` · `chunk-upload` | In-memory chunking sandbox & `dry-run` passage ranking (paste text, upload file, or scan corpus; zero writes) |
| `GET/POST /api/v1/eval/datasets` · `validate` · `draft` | Upload, validate, review/approve, or LLM-draft golden JSONL evaluation datasets |
| `POST/GET /api/v1/eval/runs` · `reports` · `compare` | Run async retrieval sweeps or `--live` evals, export JSON/Markdown reports, and run paired bootstrap A/B tests |
| `GET /api/v1/config` · `PUT /api/v1/config` | Read active config (secrets masked as `**********`) or hot-reload validated config in memory |
| `GET /api/v1/plugins` | List all registered plugins across all 8 stages |
| `GET /api/v1/logs?run_id=...` | Server-Sent Events (SSE) replay + live stream of ingestion progress events |

### Web Dashboard Pages (`openrag serve`)

- **`/` (Overview)** — corpus counts, collection & state path status, recent jobs, **Run Ingest**, and **Run Clean** janitor trigger.
- **`/playground` (Chunk & Retrieval Playground)** — **Live Retrieval** tab (query indexed chunks with score bars, token budget, and metadata filters) + **Chunk Sandbox (Dry-Run)** tab (visually inspect chunk boundaries, token stats, table/code preservation, and side-by-side query rankings with zero writes).
- **`/eval` (Evaluation Studio)** — full UI parity for `openrag eval`: upload or LLM-draft golden datasets, validate verbatim quotes, approve `draft` → `reviewed` rows, launch async sweeps or `--live` evals, inspect leaderboards/per-class breakdowns/misses, export JSON/Markdown, and run paired A/B comparisons.
- **`/jobs`, `/upload`, `/documents`, `/settings`, `/config`, `/plugins`, `/logs`** — end-to-end ingestion operations, chunk inspection, visual + YAML config editors, and live SSE progress logs.

---

## Retrieval Evaluation Benchmark

All benchmarks below are **100% reproducible** from public datasets using [benchmarks/prepare_datasets.py](benchmarks/prepare_datasets.py) and `openrag eval run` (see [benchmarks/README.md](benchmarks/README.md)).

### 1. Standard IR Retrieval — BEIR SciFact (1,000 docs · 300 human queries)

Equal **1,024-token budget**, **1,000 bootstrap resamples** (`seed=42`, dataset hash `f5c889130902`):

| Chunker | Embedding Model | Chunks | Avg Tok | Hit@1 | Hit@1024 (95% CI) | MRR@1024 (95% CI) | nDCG@1024 (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| `recursive@512/64` | `openai:text-embedding-3-large` | 1,195 | 282 | **0.823** | 0.903 [0.87, 0.94] | **0.861** [0.83, 0.90] | **0.864** [0.83, 0.90] |
| `section@512` | `openai:text-embedding-3-large` | 1,087 | 283 | 0.787 | **0.913** [0.88, 0.94] | 0.845 [0.81, 0.88] | 0.856 [0.82, 0.89] |
| `recursive@512/64` | `openai:text-embedding-3-small` | 1,195 | 282 | 0.753 | 0.873 [0.84, 0.91] | 0.808 [0.77, 0.85] | 0.818 [0.78, 0.86] |
| `section@512` | `openai:text-embedding-3-small` | 1,087 | 283 | 0.747 | 0.880 [0.85, 0.92] | 0.804 [0.77, 0.84] | 0.817 [0.78, 0.85] |

> **Paired A/B significance (`openrag eval compare`):** Upgrading `text-embedding-3-small` → `text-embedding-3-large` on `recursive@512/64` improves **MRR by `+0.053` (`p = 0.0010`)**, **nDCG by `+0.046` (`p = 0.0010`)**, and **Hit@1024 by `+0.030` (`p = 0.0290`)** — all statistically significant.

### 2. Long-Document Chunking Stress Test — AllenAI QASPER v0.3 (60 full papers · 177 verbatim queries)

Global cross-paper retrieval over **60 full multi-section NLP papers** (`CC-BY-4.0`, dataset hash `6fd73d4f25e7`, equal **1,024-token budget** = `<0.5%` of corpus per query, **1,000 bootstrap resamples**):

| Chunker | Embedding Model | Chunks | Avg Tok | Split Rate | Hit@1 | Hit@1024 (95% CI) | MRR@1024 (95% CI) | nDCG@1024 (95% CI) | Tok IoU |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `recursive@512/64` | `openai:text-embedding-3-large` | 1,121 | 262 | **0.0%** | **0.158** | 0.345 [0.27, 0.41] | **0.224** [0.17, 0.27] | **0.225** [0.17, 0.28] | **0.066** |
| `fixed@256/32` | `openai:text-embedding-3-large` | 1,831 | 162 | 5.7% | 0.124 | **0.401** [0.33, 0.47] | 0.219 [0.17, 0.27] | 0.224 [0.18, 0.27] | 0.064 |
| `recursive@256/32` | `openai:text-embedding-3-large` | 1,808 | 165 | 5.7% | 0.124 | 0.390 [0.32, 0.46] | 0.216 [0.17, 0.26] | 0.219 [0.17, 0.27] | 0.061 |
| `section@256` | `openai:text-embedding-3-large` | 1,692 | 171 | 6.8% | 0.147 | 0.345 [0.28, 0.42] | 0.216 [0.17, 0.27] | 0.218 [0.17, 0.27] | 0.056 |
| `section@512` | `openai:text-embedding-3-large` | 1,059 | 273 | 1.1% | 0.147 | 0.311 [0.25, 0.38] | 0.213 [0.16, 0.27] | 0.214 [0.17, 0.27] | 0.056 |
| `recursive@512/64` | `openai:text-embedding-3-small` | 1,121 | 262 | **0.0%** | 0.164 | 0.249 [0.19, 0.31] | 0.200 [0.15, 0.26] | 0.191 [0.14, 0.24] | 0.045 |
| `recursive@256/32` | `openai:text-embedding-3-small` | 1,808 | 165 | 5.7% | 0.113 | 0.299 [0.24, 0.36] | 0.176 [0.13, 0.22] | 0.182 [0.14, 0.23] | 0.047 |

> **Key takeaways:** Smaller `256`-token chunks pack more distinct passages into a 1,024-token budget (lifting `Hit@1024` from `0.345` → `0.401`), while `512`-token chunks eliminate verbatim evidence splitting (`0.0%` vs `5.7–6.8%`) and lead on `Hit@1` and `nDCG@1024`. Paired bootstrap confirms `text-embedding-3-large` beats `text-embedding-3-small` on `Hit@1024` by **`+0.096` (`p = 0.0030`)** and `Recall@1024` by **`+0.089` (`p = 0.0010`)**.

### 3. Incremental Indexing & Cost-Savings Benchmark (1,000 BEIR SciFact Docs)

Measured via `python benchmarks/run_incremental_bench.py` (`SQLiteStateStore` + `MarkdownParser` + `RecursiveChunker` + `IncrementalIndexer`, full JSON in [benchmarks/results/incremental_report.json](benchmarks/results/incremental_report.json)):

| Workload (1,000 Docs / 1,195 Chunks) | Wall Time | Chunks Embedded | Vector Writes | Savings vs. Naive Re-Index |
|---|---:|---:|---:|---|
| **Cold Ingest** (1,000 new docs) | `3.27s` (`306 docs/s`) | 1,195 | 1,195 upserts | Baseline |
| **No-Op Re-Run** (0 changes) | **`0.143s`** | **0** | **0** | **22.9× faster · 100% embeds saved** |
| **Incremental Update** (10 edited · 50 moved · 10 deleted) | **`0.184s`** | **10** | 62 move patches | **99.16% embeds saved · 0 re-embeds for moves** |
| **Janitor Repair (`openrag clean`)** (25 injected orphans) | **`0.028s`** | 0 | 25 orphan deletes | 25/25 orphans cleaned · 0 errors |

Use `assert_eval_passes()` in your pytest suite to fail CI automatically if chunking or embedding changes degrade retrieval quality.

---

## Observability & Security

- **Observability:** Emits Pydantic Logfire spans (`pipeline.run`), structured stage logs, and low-cardinality metrics (`openrag.stage.duration`, `openrag.docs`) with strict label gating (high-cardinality IDs like `doc_id` or `run_id` are rejected as metric labels). Prometheus exposition metrics are served at `GET /metrics`. Telemetry stays offline by default (`LOGFIRE_SEND_TO_LOGFIRE=false`).
- **Security:** `openrag serve` binds to `127.0.0.1` by default (`docker-compose.yml` also binds `127.0.0.1:8000:8000`) and has **no built-in authentication** in `v0.1.0`. Do not expose port `8000` directly to the public internet — place it behind an authenticated reverse proxy. See [SECURITY.md](SECURITY.md).

---

## Roadmap & Contributing

1. **Phase 1 — Production Ingestion Platform:** Complete (`v0.1.0`)
2. **Phase 2 — Evaluation Framework:** Phase 2A (Retrieval & Chunking Eval) complete; Phase 2B (Generation Eval + Retrieval Playground) next
3. **Phase 3 — Agentic Ingestion:** Adaptive corpus routing and automated pipeline optimization
4. **Phase 4 — Enterprise Features:** Auth/RBAC, multi-tenancy, distributed job workers
5. **Phase 5 — Complete Agentic RAG Platform**

Contributions and new plugin PRs are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) for dev setup, quality gates, and plugin contract tests. Released under the [MIT License](LICENSE).
