# PROGRESS.md

Tracks what has been implemented, bugs found and their fixes, and notable decisions.
Update this file in the same change as the implementation it describes.

## Status by Phase

- Phase 1 — Production Ingestion Platform: **In progress** (M1–M5c done — 1A foundation complete; 1B underway: sources + all five parsers done, M6 metadata remaining)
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

### 2026-09-02 — M5c: Parsers — HTML, DOCX, TXT
- **What:** The three remaining built-in parsers, M5b-pattern (lazy imports, skeleton-safe
  registration). Shared `parsers/_encoding.py` `decode_bytes` (charset-normalizer; NUL sniff →
  `CorruptDocumentError` with UTF-16/32-BOM exemption since those codecs contain NULs; BOM strip;
  no confident match → corrupt, never mojibake). `TxtParser` — blank-line paragraph elements with
  1-indexed line ranges. `HTMLParser` — **user-approved hybrid**: trafilatura
  `bare_extraction(with_metadata=True)` metadata + bs4/lxml structural walk (heading stack,
  boilerplate pruning + `main`/`article` root, tables → `TableData`). `DocxParser` — python-docx
  `iter_inner_content()` order, `Heading N` styles → heading stack, tables → `TableData`,
  synthetic `page_number` at explicit page breaks; corrupt/empty binary asymmetry per design.
- **Tests added:** 102 — test_encoding.py (9), test_txt.py (10), test_html.py (14), test_docx.py
  (12), contract suites ×3 (9), builtin registration +12.
- **Verification:** full `pytest` green (incl. 51 contract); ruff/format/mypy clean; dev-only
  `.[dev]` venv: parser tests skip, registration tests pass, mypy clean. 1B gate: M6 remains.
  Findings logged: charset-normalizer `str(match)` API, UTF-16-BOM/NUL conflict, short-phrase
  coherence threshold, trafilatura `None`-metadata + `Document | dict` typing.

### 2026-09-01 — M5b: Parser — PDF (Docling, Decision A1)
- **What:** `parsers/pdf.py` `PDFParser` (docling-first, MIT-only per Decision A1) — `@register("parser","pdf")`
  with lazy docling imports (module registers docling-free; `ImportError` with install hint on build),
  `parser_version = docling:{ver}:O={ocr}:T={mode|off}`. `parse()` classifies docling failures into new
  typed errors `parsers/errors.py` (`ParseError` → `CorruptDocumentError`/`PasswordProtectedError`/
  `EmptyDocumentError`); `iterate_items()` → Elements with page_number/coordinates/reading_order_index/
  content_layer; TableFormer tables → `TableData` (grid + merged-cell spans); scanned pages → RapidOCR.
  `PdfParserConfig` extended (`table_structure`, `table_mode`). **Two docling-2.123 findings:** default
  threaded backend intermittently loses pages + segfaults → parser pins `DoclingParseDocumentBackend`
  (regression test added); 2.3 memory budget recalibrated 150→600MB marginal (evidence in phase docs).
- **Tests added:** 34 — errors (4), fixtures sanity (5), PDF unit incl. edges 2.2/2.6/2.7/2.9/2.10/2.15
  + 2.3 memory (slow) (16), contract subclass (3 via `sample_bytes` hook), builtin registration (4),
  config (2). Checked-in fixtures + byte-stable generator `tests/fixtures/pdf/make_fixtures.py`.
- **Verification:** `pytest -m "not slow"` 212 passed + 1 xfailed (2.8, documented) · `pytest -m contract`
  42 passed · slow suite 2 passed · ruff/mypy clean · skeleton `.[dev]`-only venv: pdf tests skip. 1B gate
  still open (M5c + M6).

### 2026-08-21 — M5a: Parser — Markdown (first parser, Decision B)
- **What:** First real `Parser` plugin. `parsers/markdown.py` — `MarkdownParser` self-registered
  `@register("parser","markdown",...)`, `parser_version = "markdown-it-py:0.1"`. `MarkdownIt("commonmark")
  .enable("table")` (+ `front_matter` plugin when enabled) built once in `__init__`; one token-walk →
  `ParsedDocument` with heading hierarchy (`heading_path`/`section`/`parent_id`), 1-indexed line
  numbers, `toc`, frontmatter→`metadata`, GFM tables→`TableData`. `utf-8-sig` decode strips BOM,
  preserves unicode/emoji/CJK; inline text from `inline.content` (keeps `` `code` ``/`**bold**`).
  No typed parser errors (deferred to M5b). Moved `markdown-it-py` + `mdit-py-plugins` from
  `[parsers]` extra to core `dependencies` (skeleton runs without torch); added `types-PyYAML` to
  `dev` for mypy strict.
- **Tests added:** 13 — `tests/contracts/test_markdown_parser_contract.py` (3), `tests/unit/parsers/
  test_builtin_parsers.py` (4), `tests/unit/parsers/test_markdown.py` (9: edges 2.1/2.9/2.11–2.15).
- **Verification:** `pytest` 184 passed · `ruff check .` + `ruff format --check .` clean (74 files) ·
  `mypy src/open_rag` clean (35 files). 1B exit gate still open (M5b/c + M6).

### 2026-08-18 — M4: DocumentSource — local folder + upload
- **What:** Two real `DocumentSource` plugins — **first milestone of 1B.** `sources/_errors.py`
  (`SourceError`, typed enumeration/read-failure surface for the §9.1/§10.6 safety invariant,
  re-exported from `open_rag.sources`); `sources/_fs.py` (shared internal walker — lazy `os.scandir`
  recursion, extension allowlist, symlink-cycle detection, streaming SHA-256, content-addressed
  `DocumentRef` via `doc_id_from_content`; not a plugin so neither source imports the other);
  `sources/local.py` `LocalFolderSource` + `sources/upload.py` `UploadSource`, both self-registered
  via `@register` against `default_registry` and matching the `openrag.sources` entry points. Both
  pass the shared `SourceContract`; enumeration errors raise `SourceError` (never truncate).
- **Tests added:** 48 new — `test_fs.py` (18), `test_local.py` (11, edges 1.1–1.8), `test_builtin_sources.py`
  (6, registry wiring), `test_local_source_contract.py` (4), `test_upload_source_contract.py` (4),
  `test_upload_source.py` (5 integration). Edges 1.1–1.8 now `passing`.
- **Verification:** `pytest` 168 passed · `pytest -m contract` 36 passed · `ruff check`/`format --check`
  clean (69 files) · `mypy src/open_rag` clean (34 files) · coverage 97%. **M4 exit gate: PASSED.**

### 2026-08-16 — M3: Interfaces, registry, config, contract suites
- **What:** Empty `interfaces/ registry/ config/ observability/ pipeline/` markers → working plugin
  system (**Phase 1A foundation complete**). Per stage: an ABC (`__init_subclass__` override
  enforcement) **+** a `@runtime_checkable Protocol` (structural, for third-party packages).
  `PluginRegistry` (`(kind,name)→spec`, `@register` decorator + `importlib.metadata` entry points with
  per-entry `ImportError` isolation, `validate_pipeline` fail-fast). `config/models.py` per-provider
  configs + discriminated unions (each with a `fake` member) + `PipelineConfig`;
  `config/settings.py` `Settings` (env>YAML>defaults) + `load_settings` with friendly discriminator
  errors. `observability/logfire.py` `configure_offline` + `validate_attributes` (span/metric wrappers
  deferred to M11). `pipeline/assembly.py` minimal `assemble_pipeline`+`run_assembled` (wiring proof,
  not the M11 orchestrator). Six `Fake*` impls + six contract suites (28 assertions). No real provider
  code — adding one (M4+) is "new module + `@register` + pass the contract suite," zero edits to
  existing code.
- **Tests added:** 51 new (6 contract suites = 28 assertions; `test_interfaces` 1; `test_config` +5;
  `test_registry` 8; `test_observability` 3; `test_assemble_pipeline` 2; marker tests 2). Edges 8.1–8.6
  + 11.2 now passing.
- **Verification:** `pytest` 120 passed · `pytest -m contract` 28 passed · `ruff check`/`format --check`
  clean (56 files) · `mypy src/open_rag` clean (30 files) · coverage 97%. **1A exit gate: PASSED.**

### 2026-07-31 — M2: Core domain models
- **What:** `core/ids.py` (deterministic id/hash helpers: `OPENRAG_NAMESPACE`, `normalize_text`,
  `content_hash`, `chunk_id`, `pos_key`, `doc_id_from_content`) + `core/types.py` (10 frozen stdlib
  dataclasses — DocumentRef, ElementMetadata, Element, TableData, ParsedDocument, Chunk, Vector,
  Record, DocumentRecord, ScoredDoc — + cached `pydantic.TypeAdapter` JSON codec). `core/__init__.py`
  re-exports. Reconciled `plan.md` M2 to impl-plan §4/§10.2/§12 (architecture-of-record).
- **Tests added:** `tests/unit/core/test_ids.py` (23) + `test_types.py` (46) = 69 total incl. smoke.
- **Verification:** `pytest` 69 passed; `ruff check` + `ruff format --check` clean; `mypy` clean (18 files).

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

> Format: Bug → Root cause → Fix → Test that prevents regression

- 2026-09-02 — **M5c (review): `<header>` pruning deleted the article's real `<h1>`.** Symptom: an
  article whose title sits in `<header><h1>` parsed with no heading at all (flat document, empty
  TOC). Root cause: `_PRUNE_TAGS` decomposed `<header>` wholesale before the walk. Fix: pruned
  containers that contain heading tags are unwrapped instead of decomposed. Test:
  `test_header_wrapped_heading_survives_pruning`.
- 2026-09-02 — **M5c (review): deeply nested HTML escaped as untyped `RecursionError`.** Symptom:
  ~4000 nested `<div>`s aborted `parse()` with a raw `RecursionError` — which (with no per-doc
  handler until M11) would abort a whole ingestion run. Fix: `_walk` wrapped; `RecursionError` maps
  to typed `CorruptDocumentError`. Test: `test_deeply_nested_html_raises_typed_error`.

- 2026-09-02 — **M5c: UTF-16/32 BOM text refused as binary.** Symptom: a valid UTF-16 document
  raised `CorruptDocumentError` ("binary data, not text"). Root cause: UTF-16/32 codecs encode
  most characters with NUL bytes, which the plan's NUL binary-sniff (edge 2.4) flags before
  charset detection ever runs. Fix: BOM-prefixed input (`FF FE`/`FE FF`/UTF-32 BOMs) skips the
  sniff. Test: `test_utf16_detected_and_bom_consumed`.

- 2026-09-01 — **docling's default threaded PDF backend intermittently loses pages (M5b).** Symptom:
  `Page N failed to parse` on arbitrary pages of multi-page PDFs (6/7 runs), one segfault. Root cause:
  docling 2.123.1's new default `ThreadedDoclingParseDocumentBackend` (native multi-threaded parser)
  is nondeterministic on this box; single-threaded backends convert identical bytes 3/3 clean. Fix:
  `PDFParser` pins `DoclingParseDocumentBackend`. Test: `test_pdf_multi_page_all_pages_convert`.

## Decision Log

> Record non-obvious choices (library picks, interface shapes, config format, defaults).

- 2026-09-02 — **M5c: hybrid HTML parser (trafilatura + bs4).** Deviation from plan.md's
  trafilatura-only sketch (which flattens headings/tables into plain text): trafilatura supplies
  metadata, bs4/lxml walks the pruned DOM for structure so M7's SectionChunker gets real headings.
  User-approved in the M5c design review.
- 2026-09-02 — **M5c: DOCX page numbers are synthetic.** python-docx cannot see Word's rendered
  pagination; `page_number` increments only at explicit `w:br[@w:type="page"]` breaks — approximate
  by construction, best-effort metadata only.
- 2026-09-02 — **M5c: encoding-detection ambiguity accepted.** charset-normalizer needs realistic
  text length for coherent scoring (short phrases can match an unrelated codec, e.g. cp1006);
  latin-1-family ambiguity at sentence length is inherent. Never decode to mojibake: no confident
  match → `CorruptDocumentError`. Documented in `parsers/_encoding.py` + edge-cases.md.
- 2026-09-01 — **M5b: docling `DoclingParseDocumentBackend` pinned; memory budget recalibrated to
  600MB marginal.** Two deviations from the plan's written expectations, both evidence-backed: (1)
  the threaded default backend (above) is avoided in favor of the single-threaded engine — still
  Docling, still MIT-only (A1); (2) the 2.3 "<150MB" estimate was unmeetable (docling marginal peak
  ~3.7-4 MB/page, no documented option reduces it) → calibrated to 600MB post-warm-up per plan
  step 14's own "calibrate against real run, keep headroom" directive. Full evidence:
  `docs/phase-1/progress.md` Issues log.
- 2026-08-18 — **M4: typed `SourceError` for source enumeration/read failures.** The §9.1/§10.6
  safety invariant ("permission error raises, never silently truncates — indexer aborts, deletes
  nothing") gets a typed surface: `SourceError(Exception)` in `sources/_errors.py`, re-exported
  from `open_rag.sources`, raised chained from any `OSError`/`PermissionError` during
  `list_documents`/`read()`. Chosen over raw `OSError` propagation so cloud connectors (Phase 4,
  non-`OSError` auth/503 errors) share one catchable type. Edge 1.5 asserts `SourceError` for a real
  filesystem permission error; the contract suite asserts generic propagation.
- 2026-08-18 — **M4: shared `_fs` walker (private non-plugin) — no plugin imports another plugin.**
  `LocalFolderSource` and `UploadSource` share the directory walk + hashing + `DocumentRef` build via
  `sources/_fs.py` (no `@register`, no entry point) so `upload.py` doesn't import `local.py`
  (architecture-diagram §6). `UploadSource` reuses the walker with `extensions=None`,
  `follow_symlinks=False`; assumes the M12 upload API writes atomically (temp + rename), so no
  partial-file logic in M4.
- 2026-08-16 — **M3: dual ABC + `runtime_checkable Protocol` per interface.** Every stage exposes both:
  an ABC (built-ins subclass it; `__init_subclass__` raises at class-definition time if any
  abstractmethod isn't overridden) and a structural Protocol (third-party packages satisfy
  `isinstance(x, XProtocol)` + the contract suite **without importing the ABC**). The registry stores
  the class ref and calls `spec.cls(cfg)`; **contract conformance is the gate, not the base class** —
  this is what makes "new provider by config alone, zero edits to existing code" real.
- 2026-08-16 — **M3: Logfire span/metric wrappers deferred to M11.** `logfire` 4.39.0 has no
  `logfire.metrics` namespace; `logfire.metric_counter/gauge/histogram/up_down_counter(...)` return
  private OTel `_Proxy*` instruments (and `Gauge` isn't importable from `opentelemetry.metrics`), so
  typing the wrappers cleanly under `mypy --strict` is awkward. M3 ships only the tested surface
  (`configure_offline` + `validate_attributes` low-cardinality gate); per-stage spans land in M11
  (where they're actually emitted). See `STUDY.md`.
- 2026-08-16 — **M3: `Fake*` config models live in the config layer, `Fake*` impls in `tests/`.** The
  `fake` member of every discriminated union is a real Pydantic model in `config/models.py`
  (forward-compatible, mirrors how `ollama`/`qdrant` configs pre-exist their plugins); the `Fake*`
  behavior lives in `tests/contracts/fakes.py` and is wired via `register_fakes(registry)`.
- 2026-08-16 — **M3: env > YAML precedence via a per-call `Settings` subclass.**
  `load_settings(config_path)` builds a dynamic `_Settings(Settings)` subclass that injects the
  caller-supplied path into `settings_customise_sources` (source tuple `(init, env, dotenv, yaml,
  file_secret)` — order = precedence). YAML must enter via the yaml *source* (never init kwargs) or env
  couldn't override it. Edge 8.3 passes: `OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama` over a fake YAML
  loads with `type=ollama` (leftover fake fields ignored — extra not forbidden on per-provider models).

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
- 2026-08-21 — **M5a: `markdown-it-py` + `mdit-py-plugins` moved to core dependencies** (out of the
  `[parsers]` extra). Markdown is the skeleton-enabling first parser, so a plain `pip install -e
  ".[dev]"` must run the pipeline without pulling docling/torch (the `[parsers]` extra still owns the
  heavy libs for M5b). Added `types-PyYAML` to the `dev` extra for the new `yaml` import under mypy
  strict.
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
- 2026-07-31 — **M2 domain models = frozen stdlib dataclasses + cached `pydantic.TypeAdapter`**
  (not `BaseModel`). The chunker/embedder hot path builds thousands of `Chunk`/`Vector`; `BaseModel`
  validates on every `__init__` (cost), frozen dataclasses are zero-cost. `TypeAdapter` handles JSON
  (de)serialization at cold boundaries (M10 manifest, M12 API). `mypy` strict enforces `Literal`
  (stdlib dataclasses don't validate `Literal` at runtime — documented).
- 2026-07-31 — **M2: `doc_id` is content-addressed & path-decoupled** (`doc_id_from_content`,
  not `doc_id_from_path`). A path-based UUIDv5 would make a moved file look like delete+add and break
  edge 7.5 ("moved → zero embedding"). The path→doc_id mapping lives in the StateStore (M10).
  `chunk_id` includes `section` (per §10.2): `f"{sv}::{doc_id}::{sha256(f'{section or ''}|{ch}')[:16]}"`,
  `chunk_index` excluded. `Record` (§4 vector-store) vs `DocumentRecord` (StateStore manifest) split.
  `OPENRAG_NAMESPACE = uuid.UUID("c50a6693-cfc4-4521-8f92-88796bb1e615")` (hardcoded, never changes).