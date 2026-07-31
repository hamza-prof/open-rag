# PROGRESS.md

Tracks what has been implemented, bugs found and their fixes, and notable decisions.
Update this file in the same change as the implementation it describes.

## Status by Phase

- Phase 1 — Production Ingestion Platform: **In progress** (M1 done — skeleton green)
- Phase 2 — Evaluation Framework: Not started
- Phase 3 — Agentic Ingestion: Not started
- Phase 4 — Enterprise Features: Not started
- Phase 5 — Complete Agentic RAG Platform: Not started

## Implementation Log

> Add entries as work lands. Newest on top. Format:
> `### YYYY-MM-DD — <component>`
> - What was implemented
> - Tests added (names / count)
> - Verification result (pytest / lint / mypy status)

### 2026-07-31 — M1: Project skeleton
- **What:** importable `open_rag` package (15 subpackages) + `__version__`; `pyproject.toml` with split
  deps (`dependencies`, `[parsers]` extra, `[dev]` extra) + entry-point groups + ruff/mypy/pytest config;
  `tests/unit/test_smoke.py`; `docker-compose.yml` (Qdrant v1.16.2 + `app` profile) + `Dockerfile`;
  `.env.example`, `config.yaml`, `.github/workflows/ci.yml`; `.gitignore` fixed to track docs + ignore
  `.logfire/`.
- **Tests added:** `tests/unit/test_smoke.py::test_package_imports_with_version` (1 test).
- **Verification:** `pytest` 1 passed · `ruff check .` clean · `ruff format --check .` clean (25 files) ·
  `mypy src/open_rag` clean (16 files) · `docker compose up -d qdrant` → container `healthy`, HTTP 6333 +
  gRPC 6334 responding, Qdrant v1.16.2. All M1 exit-gate items met.

## Bugs & Fixes

> Format: Bug → Root cause → Fix → Test that prevents regression

(none yet)

## Decision Log

> Record non-obvious choices (library picks, interface shapes, config format, defaults).

- 2026-07-30 — Default tech stack: Python 3.11+ / FastAPI / pytest / Docker Compose / Pydantic. Default vector DB: Qdrant. (See CLAUDE.md.)
- 2026-07-30 — **Embedding (testing/local): Ollama API** is the primary provider for testing and local
  development. User has an Ollama Pro plan, so use the Ollama API (not just local CPU inference). Default
  dev/test embedder = `OllamaEmbedder`. OpenAI remains an optional production provider, but Ollama is
  the first-class, default path. Pin the Ollama model id (e.g. `nomic-embed-text` / `mxbai-embed-large`)
  in config and in `strategy_version`.
- 2026-07-30 — **Observability/logging: Pydantic Logfire** for structured logs + traces + metrics with
  good visualization. Evaluate vs OpenTelemetry/structlog at synthesis; default choice = Logfire unless a
  concrete need forces an alternative. Logfire integrates natively with Pydantic models (the config layer).
- 2026-07-31 — **Decision A (PDF parser licensing) → A1: Docling-first (MIT).** Zero AGPL exposure;
  simplest OSS/SaaS licensing story. PyMuPDF tier (A3) remains a possible future opt-in behind an
  explicit AGPL flag if clean-PDF throughput becomes a blocker. See `docs/implementation-plan.md` §2, M5b.
- 2026-07-31 — **Decision B (first parser) → Markdown first, then PDF.** Markdown first (M5a) for a fast
  end-to-end skeleton, then PDF via Docling (M5b). The shared `Parser` contract suite hardens the
  `ParsedDocument` schema across all formats regardless of build order.
- 2026-07-31 — **Decision C (embedding determinism) → accepted.** "Reproducible index" = same chunk IDs +
  same vectors-up-to-cosine-tolerance, NOT byte-identical (hosted APIs are non-deterministic; Ollama local
  is deterministic). Cache by `model_version + content_hash`; refuse to serve an index whose recorded
  `embed_model` ≠ runtime model. Tested in Phase 1C.
- 2026-07-31 — **Retrieval playground + evaluation pipeline placed in Phase 2** (not Phase 1). Phase 1
  stays ingestion-only per CLAUDE.md; the playground needs a new `Generator` (LLM) interface, which does
  not exist in Phase 1. Phase 1E only adds a `VectorStore.search` smoke-test (proves the index is
  queryable, no LLM). Phase 2 introduces `Generator` (Ollama first, others configurable) + `Evaluator`,
  the eval pipeline (RAGAS dev + DeepEval CI gate, layered), and the interactive playground. Phase 2-5
  detail expanded in `docs/phase-wise-implementation-plans.md`.
- 2026-07-31 — **Phase 1 plan saved to `docs/phase-1/plan.md`** (execution-ready, M1 as bite-sized TDD
  steps + M2–M15 as detailed specs). Research-grounded API corrections baked into the plan and recorded
  here so they're not re-discovered at implementation time:
  - **Qdrant:** `search`/`search_batch` are removed on current `qdrant-client` — use
    `query_points`/`query_batch_points` (`query=`, `using=`). **COSINE scores are returned raw in
    [-1, 1]**, not [0,1] — OpenRAG normalizes via `(score + 1) / 2`. Quantization is
    `ScalarQuantization(scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99,
    always_ram=True))` (not `ScalarQuantizerConfig`/`always`). Upsert uses `PointStruct`.
    `set_payload` selector param is `points=` (not `points_selector=`); `create_payload_index` uses
    `field_schema=`. Pin Qdrant image `qdrant/qdrant:v1.16.2` (compose + testcontainers).
  - **Ollama:** use `ollama.AsyncClient(host=...).embed(model=, input=list[str], truncate=True,
    options={"seed":42,"num_ctx":2048})` → `resp.embeddings` (the `embeddings` fn/endpoint is
    deprecated). Dims: nomic-embed-text=768, mxbai-embed-large/bge-m3=1024.
  - **Parsers:** Docling MIT (`DocumentConverter` + `PdfPipelineOptions`); markdown-it-py + mdit-py-plugins
    front_matter; trafilatura ≥2.0 (Apache-2.0; pre-1.8 was GPLv3 — use 2.x); python-docx
    `iter_inner_content` for order + `rendered_page_breaks` for pages; **charset-normalizer over chardet**
    (clean MIT, `requests` default).
  - **Config/obs:** pydantic-settings `YamlConfigSettingsSource` must be added via
    `settings_customise_sources` (env overrides YAML, `env_nested_delimiter="__"`, prefix `OPENRAG_`);
    Logfire offline = `logfire.configure(send_to_logfire=False, console=False)`; pytest-asyncio
    `asyncio_mode="auto"`.
- 2026-07-31 — **Parser deps split into `[parsers]` extra** (docling pulls torch, ~GBs). M1 installs
  `.[dev]` only (lightweight); `.[parsers]` is added at M5 when the first real parser lands. Core
  `dependencies` stay lean (fastapi, pydantic, pydantic-settings, pyyaml, logfire, httpx, tenacity,
  anyio, ollama, openai, tiktoken, qdrant-client).
- 2026-07-31 — **Docs now tracked in git** (repo is private). Removed the 6 lines ignoring `/docs`,
  `CLAUDE.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `PROJECT-STRUCTURE.md`, `STUDY.md` from `.gitignore`;
  added `.logfire/` ignore. User will re-remove doc tracking when open-sourcing.
- 2026-07-31 — **ruff `extend-exclude = ["docs"]`** so the formatter doesn't rewrite the hand-maintained
  Python code-fence sketches inside plan/markdown docs. `ruff check`/`format` apply to `src/` + `tests/`
  only; CI runs `ruff format --check .` clean.