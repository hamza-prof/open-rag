# OpenRAG — Architecture Diagrams (Phase 1)

> Detailed visual architecture for the OpenRAG ingestion platform. Renders as Mermaid in
> GitHub/IDE markdown viewers; an ASCII fallback is included for terminals.
> Companion to `ARCHITECTURE.md` (design narrative) and `docs/implementation-plan.md` (build plan).
> Phase 1 = deterministic, plugin-based, config-driven ingestion. No AI agents (Phase 3).

---

## 1. High-level system topology

What runs, where it runs, and how the pieces connect.

```mermaid
flowchart LR
    subgraph Client["Clients"]
        UI[Browser Dashboard<br/>Jinja2 + HTMX]
        CLI[CLI / curl]
    end

    subgraph App["OpenRAG App (FastAPI, async)"]
        API[API Layer<br/>/api/v1/* + /health]
        DASH[Dashboard routes]
        PIPE[Pipeline Orchestrator<br/>async, per-stage spans]
        IDX[IncrementalIndexer<br/>diff + saga + janitor]
        REG[PluginRegistry<br/>entry points + decorators]
        CFG[Config<br/>Pydantic discriminated unions<br/>+ pydantic-settings]
        JR[JobRunner interface<br/>BackgroundJobRunner]
    end

    subgraph Plugins["Plugin layers (behind interfaces)"]
        SRC[DocumentSource<br/>local / upload]
        P[Parser<br/>docling / md / html / docx / txt]
        MD[MetadataExtractor]
        C[Chunker<br/>recursive / fixed / section]
        E[Embedder<br/>ollama / openai]
        VS[VectorStore<br/>qdrant]
    end

    subgraph State["State (source of truth)"]
        SS[StateStore ABC<br/>SQLite WAL]
        MAN[manifest: documents<br/>+ embeddings cache]
    end

    subgraph Backends["Backing services"]
        Q[(Qdrant<br/>gRPC 6334 / REST 6333)]
        OLL[Ollama API<br/>embeddings]
    end

    subgraph Obs["Observability"]
        LF[Pydantic Logfire<br/>logs+spans+metrics]
    end

    UI --> API
    CLI --> API
    UI --> DASH
    API --> JR --> PIPE
    PIPE --> REG
    CFG --> REG
    REG --> SRC & P & MD & C & E & VS
    PIPE --> IDX
    IDX <--> SS
    SS --- MAN
    E --> OLL
    VS <--> Q
    PIPE -.spans/metrics.-> LF
    IDX -.spans/metrics.-> LF
    API -.spans.-> LF
```

---

## 2. Ingestion pipeline (stage flow + interfaces)

The deterministic pipeline. Each stage is a plugin behind an interface, resolved by config.

```mermaid
flowchart LR
    DS[DocumentSource<br/>list_documents / read] -->|DocumentRef + bytes| DP
    DP[Parser<br/>parse -> ParsedDocument] --> DM
    DM[MetadataExtractor<br/>extract -> dict] --> DC
    DC[Chunker<br/>chunk -> list[Chunk]] --> DE
    DE[Embedder<br/>embed -> list[Vector]<br/>cache by model+hash] --> DV
    DV[VectorStore<br/>upsert / delete / search] --> Q[(Qdrant)]

    IDX[IncrementalIndexer] -.diffs old vs new.-> DC
    IDX -.compares hashes.-> DS
    IDX -.reads/writes manifest.-> SS[(StateStore<br/>SQLite WAL)]
    IDX -.delete orphans / reconcile.-> DV

    classDef plugin fill:#eef,stroke:#36c,stroke-width:2px;
    class DS,DP,DM,DC,DE,DV plugin;
```

Stages (each = one ABC + Protocol + contract test suite):

| Stage | Interface | Phase 1 impl(s) |
|---|---|---|
| DocumentSource | `list_documents()/read()` | LocalFolderSource, UploadSource |
| Parser | `parse()->ParsedDocument` | Markdown, PDF (Docling-first) |
| MetadataExtractor | `extract()->dict` | DefaultMetadataExtractor |
| Chunker | `chunk()->list[Chunk]` | Recursive (default), Fixed, Section |
| Embedder | `embed()->list[Vector]` | Ollama (primary), OpenAI (interface proof) |
| VectorStore | `upsert/search/delete/list` | Qdrant |

---

## 3. Plugin registry & config resolution

How a config `type` string becomes a concrete, validated plugin instance.

```mermaid
flowchart TD
    YML[config.yaml / env / CLI] --> PS[pydantic-settings<br/>merge + validate]
    PS --> DU[Discriminated union<br/>per-stage config by `type`]
    DU --> RV[Validate against registry<br/>at startup, fail fast]
    EP[importlib.metadata entry points<br/>openrag.* groups] --> REG[PluginRegistry]
    DEC[ built-in @register decorators] --> REG
    RV --> REG
    REG -->|build kind,name,cfg| INST[Plugin instance<br/>cls(config_model)]
    INST --> PIPE[Pipeline]

    classDef ext fill:#fef,stroke:#963;
    class EP ext;
```

- `(kind, name) -> PluginSpec(cls, config_model)`. One bad plugin's `ImportError` can't kill discovery.
- Adding a provider = new `openrag-<provider>` package that registers via entry point + passes its
  interface's contract suite. **Zero edits to existing code.**

---

## 4. Incremental indexing — classification & data flow

The hardest subsystem. Manifest (StateStore) is the source of truth; vectors are derived.

```mermaid
flowchart TD
    START([sync run]) --> ENUM[Source.list_documents]
    ENUM -->|raises| ABORT[ABORT — delete nothing<br/>permission error ≠ deletion]
    ENUM -->|ok| LOOP{for each doc}
    LOOP --> STAT[stat mtime+size+ctime<br/>fast-path hint]
    STAT --> HASH[compute content_hash<br/>+ metadata_hash]
    HASH --> EXIST{in manifest?}
    EXIST -->|no| ADDED[ADDED<br/>parse→chunk→embed→upsert→committed]
    EXIST -->|yes| SAME{content_hash<br/>matches?}
    SAME -->|no| MOD[MODIFIED<br/>re-chunk → diff_chunk_sets]
    SAME -->|yes, same path| NOOP[UNCHANGED — NO-OP<br/>zero embed calls]
    SAME -->|yes, diff path| MOVED[MOVED<br/>update path mapping<br/>zero embedding]
    MOD --> CDIFF[added/changed → embed+upsert<br/>removed/changed-old → delete LAST<br/>unchanged → skip]
    LOOP -->|all done| DEL[DELETED: in manifest<br/>not in source set]
    DEL --> DV[delete vectors + manifest row]
    CDIFF --> COMMIT[manifest commit<br/>saga: in_progress→upsert→committed]
    ADDED --> COMMIT
    MOVED --> COMMIT
    NOOP --> JAN
    COMMIT --> JAN
    DV --> JAN
    JAN[Janitor: reconcile<br/>delete orphans, backfill missing,<br/>flag stale in_progress<br/>cleanup=scoped_full]
    JAN --> END([RunReport])

    classDef terminal fill:#dfd,stroke:#393;
    classDef danger fill:#fdd,stroke:#933;
    class ABORT,NOOP terminal;
    class MOD,CDIFF,DEL danger;
```

Chunk ID & diff contract:
```
chunk_id   = sha256(strategy_version, doc_id, section_anchor, content_hash)[:16]   # stable, namespaced by doc_id
pos_key    = {doc_id}::{section}::{chunk_index}                                     # stable positional key
content_hash = sha256(normalized chunk text)                                        # change detection
diff(old, new) keyed on pos_key, compares content_hash:
   same key + same hash   → unchanged (skip embed)
   same key + diff hash   → changed   (re-embed + upsert; delete old vector last)
   key in new only        → added     (embed + upsert)
   key in old only        → removed   (delete vector)
```

---

## 5. Crash recovery (saga)

Manifest-first; deterministic IDs make every op idempotent-by-overwrite.

```mermaid
sequenceDiagram
    participant I as IncrementalIndexer
    participant S as StateStore (SQLite)
    participant V as VectorStore (Qdrant)
    I->>S: BEGIN; status=in_progress (record intended vector_ids)
    S-->>I: committed
    I->>V: upsert vectors (idempotent, wait=true)
    alt upsert ok
        I->>S: BEGIN; status=committed
        S-->>I: committed
    else upsert fails / crash
        Note over S: row stays in_progress
        I->>S: (on restart) find_stale_in_progress
        alt retryable
            I->>V: re-upsert (idempotent — same IDs overwrite)
        else unrecoverable
            I->>V: delete intended orphan vector_ids
            I->>S: status=failed
        end
    end
```

Reconciliation (janitor, end of every run): manifest chunk_ids vs vector_store IDs → delete
orphans, backfill missing, flag stale `in_progress`. Refuse to sync an empty incoming list.

---

## 6. Layering / package structure

```mermaid
flowchart TD
    subgraph L4["L4 — delivery"]
        API[api/ FastAPI]
        DASH[dashboard/ Jinja2+HTMX]
    end
    subgraph L3["L3 — orchestration"]
        PIPE[pipeline/]
        IDX[indexing/ IncrementalIndexer + StateStore]
        JOBS[jobs/ JobRunner]
    end
    subgraph L2["L2 — plugins (behind interfaces)"]
        SRC[sources/]
        P[parsers/]
        MD[metadata/]
        C[chunkers/]
        E[embedders/]
        VS[stores/]
    end
    subgraph L1["L1 — core (no deps)"]
        CORE[core/ types: ParsedDocument, Chunk, Record...]
        IF[interfaces/ ABCs + Protocols]
        REG[registry/ PluginRegistry]
        CFG[config/ Pydantic models]
        OBS[observability/ Logfire]
    end
    L4 --> L3 --> L2 --> L1
    L3 --> L1

    classDef core fill:#eef,stroke:#36c;
    class CORE,IF,REG,CFG,OBS core;
```

Dependency rule: outer layers depend on inner. `core`/`interfaces` depend on nothing. Plugins
depend on `interfaces` + `core` only. `pipeline`/`indexing` depend on interfaces. Delivery depends
on orchestration. No plugin imports another plugin.

---

## 7. Request flow — submit ingestion job

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant J as JobRunner
    participant P as Pipeline
    participant L as Logfire
    participant S as StateStore
    participant V as VectorStore
    U->>A: POST /api/v1/jobs {doc_ids}
    A->>J: submit(pipeline_run)
    J-->>A: 202 {job_id}
    A-->>U: 202
    J->>P: run(run_id)  %% async, off request path
    P->>L: bind run_id; span pipeline_start
    loop per doc
        P->>L: span stage.start (parser/chunker/embedder/store)
        P->>S: check manifest (hash gate)
        alt unchanged
            P->>L: log unchanged (no-op)
        else changed/new
            P->>V: upsert / delete
            P->>S: manifest commit (saga)
        end
        P->>L: span stage.end (counts, latency)
    end
    P->>S: janitor reconcile
    P->>L: span pipeline_done; emit RunReport
    U->>A: GET /api/v1/jobs/{job_id}
    A-->>U: status + RunReport
```

---

## 8. ASCII fallback (terminal view)

```
                        +-----------------------------+
   Browser/CLI ------>  |        FastAPI App           |
                        |  API  |  Dashboard  | JobRunner|
                        +--+----------------+-----+----+
                           |                |     |
                  config   |    runs async  |     | spans/metrics
                  v        v                v     v
            +----------+ +----------------+   +-----------+
            | Config    | | Pipeline       |   | Logfire   |
            | Pydantic  | | Orchestrator   |   | (logs+    |
            | unions    | +-------+--------+   |  spans+   |
            +----+-----+         |            |  metrics) |
                 | validates      |            +-----------+
                 v               | diff/reconcile
            +----------+        v
            | Plugin   |  +---------------+        +------------------+
            | Registry |  | Incremental   |<------>| StateStore ABC  |
            +----+-----+  | Indexer       |        | (SQLite WAL)    |
                 |        +-------+-------+        | manifest+cache   |
    resolves     |                |               +------------------+
    type->class  |                | upsert/delete/search
                 v                v
      +------------------- plugins (behind interfaces) ------------------+
      | Source  Parser  Metadata  Chunker  Embedder  VectorStore          |
      | local   docling  default   recursive ollama   qdrant (gRPC)      |
      | upload  md/html/            fixed    openai                     |
      |         docx/txt            section                              |
      +-------------------------------------------------------------------+
                                  |                       |
                          Ollama API <----embed---- Embedder        Qdrant (6334 gRPC)
```

---

## 9. Cross-cutting contracts (enforced by tests)

- **Determinism:** same input + same `strategy_version` + same pinned tokenizer → same chunk IDs
  and order. Vectors compared by cosine-with-tolerance (hosted APIs aren't byte-deterministic).
- **Idempotency:** deterministic UUIDv5 vector IDs → upserts overwrite; re-ingest unchanged = no-op.
- **Config-driven:** provider swap = config `type` change only; validated against registry at startup.
- **Crash safety:** manifest-first saga; manifest is source of truth; vectors derived + reconciled.
- **Observability:** every stage emits Logfire spans + metrics; `run_id` correlation across a run.
- **Extensibility:** new provider = new `openrag-<provider>` package + pass its contract suite; no
  edits to existing modules (OCP).

---

## 10. Open architectural decisions — resolved 2026-07-31 (see plan §2)

- **Decision A — PDF parser licensing → A1: Docling-first (MIT).** Zero AGPL exposure; simplest OSS/SaaS
  story. PyMuPDF tier (A3) available later behind an explicit opt-in/AGPL flag if needed.
- **Decision B — first parser → Markdown first (M5a), then PDF (M5b).** Fast end-to-end skeleton first;
  shared `Parser` contract suite hardens the schema across all formats regardless of order.
- **Decision C — embedding determinism contract → accepted.** "Reproducible index" = same chunk IDs +
  same vectors-up-to-cosine-tolerance, not byte-identical. Cache by `model_version + content_hash`;
  refuse to serve an index whose recorded `embed_model` ≠ runtime model.
- **Post-Phase-1 scope:** retrieval playground + evaluation pipeline placed in **Phase 2** (Phase 1 stays
  ingestion-only; playground needs a new `Generator`/LLM interface). See
  `docs/phase-wise-implementation-plans.md` for the expanded Phase 2–5 roadmap.