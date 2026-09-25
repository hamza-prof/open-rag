# Phase 1 — Progress (phase-wise tracker)

Detailed, within-phase tracking for Phase 1 (Production Ingestion Platform). The cross-phase,
project-level view lives in repo-root `PROGRESS.md`; this file holds the per-milestone detail and
the issues faced *in this phase*.

> **Conventions**
> - Status values: `not started` · `in progress` · `done` · `blocked` · `skipped`
> - Update this file **and** `PROGRESS.md` whenever a milestone completes or a phase-specific issue
>   is found. This file = detail; `PROGRESS.md` = one-line summary + any decision.
> - Newest entries in the Logs go on top. Don't delete history — mark superseded items.

---

## Phase-level status

- **Phase 1 overall:** in progress (M1–M5b done — 1A foundation complete; 1B underway)
- **Phase 1A — Foundation & skeleton:** **done** (exit gate: `Fake*` impls pass every contract suite; empty pipeline assembles from config) — M1/M2/M3 complete
- **Phase 1B — Sources & parsing:** in progress (M4 DocumentSource + M5a Markdown + M5b PDF + M5c HTML/DOCX/TXT parsers done; M6 metadata remaining) — exit gate: any source doc parses through any parser; permission errors raise
- **Phase 1C — Chunking & embedding:** not started (exit gate: Ollama + OpenAI pass the *same* Embedder contract suite; swap = zero code changes)
- **Phase 1D — Vector store & incremental indexing:** not started (exit gate: re-ingest unchanged = zero embed calls / zero writes; crash leaves reconcilable state)
- **Phase 1E — Orchestration, delivery & operability:** not started (exit gate: `docker compose up` → upload → ingest → re-trigger = no-op, observable in Logfire)

---

## Milestone status

| ID | Milestone | Phase | Status | Exit gate / verify | Notes |
|---|---|---|---|---|---|
| M1 | Project skeleton | 1A | done | `pytest` empty-green, `ruff`/`mypy` clean, Qdrant healthy in compose | All gate items met 2026-07-31; see Implementation log |
| M2 | Core domain models | 1A | done | unit tests pass; `ruff`/`mypy` clean; edge 4.12 passing | 2026-07-31; see Implementation log |
| M3 | Interfaces, registry, config, contract suites | 1A | done | `Fake*` per interface passes contract suite; config rejects unknown `type`; env override works | 2026-08-16; see Implementation log |
| M4 | DocumentSource: local folder + upload | 1B | done | contract + edge-case tests pass | 2026-08-18; see Implementation log |
| M5a | Parser: Markdown | 1B | done | contract + edge-case tests pass; deterministic | 2026-08-21; first parser (Decision B); see Implementation log |
| M5b | Parser: PDF (Docling, A1) | 1B | done | contract + edge-case tests pass; deterministic; memory budget calibrated (600MB marginal, see log) | 2026-09-01; Decision A = A1; docling threaded-backend bug found + pinned around; see Implementation log |
| M5c | Parsers: HTML, DOCX, TXT | 1B | done | each passes Parser contract suite + format edge cases | 2026-09-02; hybrid HTML (trafilatura+bs4), synthetic DOCX pages, shared decode helper; see Implementation log |
| M6 | MetadataExtractor | 1B | not started | contract + edge-case tests; idempotent | |
| M7 | Chunkers | 1C | not started | stable chunk IDs across re-runs; deterministic | |
| M8 | Embedder: Ollama + OpenAI | 1C | not started | both pass the *same* contract suite; Ollama deterministic | Proves plugin portability |
| M9 | VectorStore: Qdrant | 1D | not started | contract + edge-case tests (testcontainers); idempotent upsert | |
| M10 | Incremental indexing | 1D | not started | re-ingest unchanged → zero embed calls / zero writes; modified/deleted/moved diffs correct; permission error aborts | The core feature |
| M11 | Pipeline orchestrator + JobRunner | 1E | not started | end-to-end ingest → search returns doc in top-k; re-run = no-op; Logfire spans | Includes search smoke-test |
| M12 | API (FastAPI) | 1E | not started | endpoint tests pass; upload idempotent; job status correct | |
| M13 | Dashboard (Jinja2 + HTMX) | 1E | not started | pages render; live job status; manual smoke | |
| M14 | Observability hardening | 1E | not started | spans/metrics present; tests run offline (no network sink) | Logfire send disabled in tests |
| M15 | Docker deployment hardening | 1E | not started | `docker compose up` → healthy app + Qdrant; ingest via API; dashboard works | |

Legend legend for "Exit gate met?" column will be filled per milestone as work lands.

---

## Implementation log (Phase 1)

> Newest on top. Format: `### YYYY-MM-DD — <milestone>` then What / Tests added / Verification.

### 2026-09-02 — M5c: Parsers — HTML, DOCX, TXT
- **What:** The three remaining built-in `Parser` plugins, all following the M5b pattern (lazy
  third-party imports; module + `@register` load in the skeleton `.[dev]` install):
  `parsers/_encoding.py` — shared `decode_bytes` (charset-normalizer `from_bytes().best()` →
  `str(match)`; NUL-byte binary sniff → `CorruptDocumentError`; UTF-16/32-BOM input skips the sniff
  since those codecs legitimately contain NULs; UTF-8 BOM stripped; no confident match →
  `CorruptDocumentError`, never mojibake); `parsers/txt.py` — `TxtParser` (blank-line paragraph
  elements with 1-indexed `line_start`/`line_end`, CRLF normalized, empty/whitespace input = valid
  empty document); `parsers/html.py` — `HTMLParser` (user-approved **hybrid**: trafilatura
  `bare_extraction(with_metadata=True)` for title/author/sitename/language/date metadata — `None`
  return is a valid no-metadata case — + bs4/lxml structural walk with heading stack
  (`heading_path`/`section`/`parent_id`), `main`/`article` content-root preference and boilerplate
  decomposition when `include_boilerplate=False`, tables → `TableData` with caption, `pre` → code
  verbatim, lists → newline-joined); `parsers/docx.py` — `DocxParser` (`iter_inner_content()`
  document-order walk, `Heading N` styles → heading stack, tables → `TableData` unless
  `include_tables=False`, synthetic `page_number` incremented at explicit `w:br[@w:type="page"]`,
  not-a-zip/OPC → `CorruptDocumentError`, valid-but-contentless → `EmptyDocumentError`).
  mypy overrides extended for charset_normalizer/trafilatura/bs4/docx.
- **Tests added:** 105 new — `tests/unit/parsers/test_encoding.py` (9), `test_txt.py` (10),
  `test_html.py` (17 incl. 2 review-fix tests), `test_docx.py` (12), contract suites for
  txt/html/docx (3 each), builtin registration tests (+4 per parser), plus pre-existing suites
  re-run green.
- **Verification:** new-file runs 9/25/34/34 + 56 combined passed · full suite 283 passed + 1
  pre-existing xfail · ruff/format/mypy clean · skeleton rule proven two ways: meta-path blocker
  hiding all five optional libs in the main venv → registration/module-import tests pass (73) +
  parser tests skip (13), 0 failures (dev-only venv CI-sim was blocked by a WSL2 network stall —
  uv and pip both die on files.pythonhosted.org keep-alives; curl-fetched-wheel venv run is a
  belt-and-braces follow-up, recorded in the SDD ledger).
- **Final review (fresh reviewer):** 0 Critical, 2 Important (both fixed same-day, TDD:
  header-wrapped headings now survive pruning; deep-nest `RecursionError` → typed
  `CorruptDocumentError`; commit 4a81ff4), 5 Minor (2 addressed in docs — registry 2.1 note,
  table-cell page-break caveat; 3 deferred, see PROGRESS.md / SDD ledger).
- **Issues faced:** (1) charset-normalizer's `CharsetMatch` decoded string is `str(match)` —
  `match.output(encoding)` re-encodes to bytes; (2) UTF-16 BOM text contains NULs — conflicts with
  the NUL binary sniff, resolved by exempting BOM-prefixed input; (3) short latin-1 phrases fall
  below charset-normalizer's coherence threshold (cp1006 → mojibake) — realistic-length samples
  detect cp1250 with `é` correct; (4) trafilatura's `bare_extraction` returns `None` for too-thin
  HTML (metadata = `{}`, not an error) and is typed `Document | dict` — narrowed via `getattr`.
- **Decisions:** hybrid HTML (deviation from plan.md's trafilatura-only, which flattens structure);
  synthetic DOCX pages (python-docx cannot see rendered pagination — approximate by construction);
  TXT paragraph elements; empty-input asymmetry (html/txt → valid empty, docx → `EmptyDocumentError`).

### 2026-08-18 — M4: DocumentSource — local folder + upload
- **What:** Turned the M3 `DocumentSource` surface into two working plugins — **first milestone of
  1B.** `src/open_rag/sources/_errors.py` — `SourceError(Exception)`, the typed enumeration/read-
  failure surface the indexer (M10/M11) catches to decide "abort, delete nothing" (§9.1/§10.6),
  re-exported from `open_rag.sources`. `src/open_rag/sources/_fs.py` — shared internal filesystem
  helpers (not a plugin, so `upload.py` doesn't import `local.py` — layering §6): `_iter_files`
  (lazy `os.scandir` recursive walk, case-insensitive extension allowlist, optional symlink
  following with realpath cycle detection, `OSError`→`SourceError` raise-not-truncate),
  `_sha256_file` (streaming 1 MiB-chunk SHA-256 of raw bytes → bounded memory; 0-byte → empty-input
  hash), `_make_ref` (content-addressed `DocumentRef` via `ids.doc_id_from_content` + stat + mime),
  `_read_bytes` (`read()` with `SourceError` wrapping). `src/open_rag/sources/local.py` —
  `LocalFolderSource(DocumentSource)` self-registered `@register("source","local",...)`;
  `src/open_rag/sources/upload.py` — `UploadSource` self-registered `@register("source","upload",...)`
  (recursive walk of `upload_dir`, no extension filter, no symlink following — files streamed to
  disk by the future M12 API). `tests/conftest.py` — root offline-logfire session fixture (extends
  coverage to `tests/unit` + `tests/integration` without touching M3's contracts conftest). Stale
  `plan.md` M4 line fixed: `ids.doc_id_from_path` → `ids.doc_id_from_content` (architecture-of-record).
- **Tests added:** 48 new — `tests/unit/sources/test_fs.py` (18: helper building blocks incl. hash
  streaming, extension/case filter, symlink cycle, no-follow, permission-raise, hash-on-dir error),
  `tests/unit/sources/test_local.py` (11: edges 1.1–1.8 + read/connector_type), `tests/unit/sources/
  test_builtin_sources.py` (6: `@register` wiring + `__config_model__` + `registry.build` + SourceError
  re-export), `tests/contracts/test_local_source_contract.py` (4: `TestLocalSourceContract`), and
  `tests/integration/test_upload_source.py` (5) + `tests/contracts/test_upload_source_contract.py` (4:
  `TestUploadSourceContract`). Edges 1.1–1.8 now `passing`; both real sources pass the shared
  `SourceContract` (incl. `test_enumeration_failure_propagates`).
- **Verification:** `pytest` 168 passed · `pytest -m contract` 36 passed · `ruff check .` clean ·
  `ruff format --check .` clean (69 files) · `mypy src/open_rag` clean (34 files) · coverage 97%
  (603 stmts; `_fs.py` 91% — remaining lines are race-condition defensive `OSError`→`SourceError`
  guards that can't be triggered reliably without mocks). **M4 exit gate: PASSED.** 1B exit gate
  still open (needs M5a/b/c parsers + M6 metadata).

### 2026-09-01 — M5b: Parser — PDF (Docling, Decision A1)
- **What:** Second `Parser` plugin, first binary one. `src/open_rag/parsers/pdf.py` —
  `PDFParser` self-registered `@register("parser","pdf", config_model=PdfParserConfig)` with docling
  imports **lazy** (module import + `@register` never require the `[parsers]` extra; constructing
  without it raises a friendly `ImportError` pointing at `open-rag[parsers]`). `parse()` takes raw
  bytes via `DocumentStream` (no temp files): pre-conversion `/Encrypt` byte sniff →
  `PasswordProtectedError` (docling reports encrypted PDFs as generically "not valid", so the trailer
  marker is the reliable token; false-positive risk documented); conversion failures classify into
  typed errors from the new `src/open_rag/parsers/errors.py` (`ParseError` base +
  `CorruptDocumentError`/`PasswordProtectedError`/`EmptyDocumentError`); zero extractable elements →
  `EmptyDocumentError`. `iterate_items()` maps docling's document model in reading order →
  sequential `e{idx}` elements: text items by `DocItemLabel` (TITLE/SECTION_HEADER→heading,
  LIST_ITEM→list, CODE→code) with `page_number` (1-indexed from provenance), bbox `coordinates`,
  `reading_order_index`, `content_layer`; tables → `kind="table"` + `TableData` with grid rebuilt
  from `TableCell` offsets and merged cells recorded in `spans` as `(row, col, row_span, col_span)`.
  `ParsedDocument.pages` carries per-page dims; `parser_version = docling:{ver}:O={ocr}:T={mode|off}`
  (config change → cache invalidation, same contract as markdown).
  **Config:** `PdfParserConfig` extended with `table_structure: bool = True` and
  `table_mode: Literal["fast","accurate"] = "accurate"` (joins existing `ocr_enabled`/`page_numbers`).
  **Two docling-2.123 findings (see Issues):** the default `ThreadedDoclingParseDocumentBackend`
  intermittently drops pages (pinned to `DoclingParseDocumentBackend`), and the original 150 MB
  memory-budget estimate was recalibrated to 600 MB marginal after probing every documented lever.
- **Tests added:** 30 new — `tests/unit/parsers/test_errors.py` (4: error hierarchy/chaining),
  `tests/unit/parsers/test_pdf_fixtures.py` (5: docling-free fixture sanity),
  `tests/unit/parsers/test_pdf.py` (11: happy path, `parser_version` version+config sensitivity,
  edges 2.2/2.6/2.7/2.8(xfail)/2.9/2.10, empty PDF, multi-page all-pages regression,
  2.15 determinism, 2.3 memory slow test), `tests/contracts/test_pdf_parser_contract.py`
  (3 via `ParserContract` subclass with `sample_bytes` override — binary parsers must reject
  non-PDF, so the contract's parse tests run on real fixture bytes),
  `tests/unit/parsers/test_builtin_parsers.py` (+4: registry wiring, config model, docling-free
  module import, `registry.build` from raw config), `tests/unit/test_config.py` (+2:
  PdfParserConfig defaults + table_mode validation). **Fixtures:** 8 committed binaries +
  checked-in byte-stable generator `tests/fixtures/pdf/make_fixtures.py` (hand-rolled raw PDF
  syntax for text fixtures; pypdf for encryption; Pillow for the scanned image page).
- **Issues faced:** see Issues log — threaded-backend page loss; 2.8 xfail; memory calibration.
- **Verification:** `pytest -m "not slow"` 212 passed + 1 xfailed · `pytest -m contract` 42 passed
  · slow suite 2 passed (2.3 memory @600MB budget, 2.7 OCR) · `ruff check .` / `ruff format --check .`
  clean · `mypy src/open_rag` clean (37 files) · skeleton proof: fresh venv `.[dev]` only — pdf tests
  skip, nothing fails. 1B exit gate still open (needs M5c + M6).

### 2026-08-21 — M5a: Parser — Markdown (first parser, Decision B)
- **What:** The first real `Parser` plugin. `src/open_rag/parsers/markdown.py` — `MarkdownParser(Parser)`
  self-registered `@register("parser","markdown",...)` with `parser_version = "markdown-it-py:0.1"`
  (stamped into `ParsedDocument`, part of the determinism contract §12). `MarkdownIt("commonmark")
  .enable("table")` (+ `front_matter` plugin when `cfg.frontmatter`) built once in `__init__` and
  reused; a single token-walk maps `heading_open`/`paragraph_open`/`fence`/`code_block`/
  `bullet_list_open`/`ordered_list_open`/`table_open`/`front_matter` tokens to `Element`s. Heading
  hierarchy via a `(level, text, eid)` stack → each element carries `heading_path`/`section`/
  `parent_id`; 1-indexed line numbers from `token.map` (`utf-8-sig` decode strips a BOM that would
  otherwise break leading-`#` heading detection; strict decode preserves unicode/emoji/CJK exactly).
  Inline text read from the `inline` token's `.content` (faithful raw source — preserves `` `code` ``
  and `**bold**` markup, never a `children` walk which would drop delimiters). Frontmatter →
  `yaml.safe_load` → `ParsedDocument.metadata`; tables → `TableData(rows=[header, *body])`
  (GFM has no spans/caption, so `spans=[]`/`html=None`); heading `toc` populated, else `None`.
  No typed parser errors introduced (markdown is permissive; corrupt/binary edges deferred to M5b).
  `MarkdownParserConfig` (M3) and the `openrag.parsers.markdown` entry point (M1) already existed —
  only the module was missing. **Deps:** moved `markdown-it-py` + `mdit-py-plugins` from the
  `[parsers]` extra to core `dependencies` so the skeleton runs on `pip install -e ".[dev]"` without
  pulling docling/torch (Decision B rationale: markdown-first end-to-end skeleton). Added
  `types-PyYAML` to the `dev` extra for the new `yaml` import under mypy strict.
- **Tests added:** 13 new — `tests/contracts/test_markdown_parser_contract.py` (3:
  `TestMarkdownParserContract(ParserContract)` — version nonempty, complete `ParsedDocument` with
  propagated `doc_id`/`source`/`content_hash`, identical JSON across two parses), `tests/unit/parsers/
  test_builtin_parsers.py` (4: `@register` wiring + `__config_model__` + `registry.build` from raw
  config incl. `frontmatter: False`), `tests/unit/parsers/test_markdown.py` (9: edges 2.1 empty→zero
  elements/not an error, 2.9 GFM table→`TableData`, 2.11 no headings, 2.12 frontmatter-only +
  frontmatter-disabled, 2.13 fenced/indented/inline code verbatim, 2.14 unicode/emoji + BOM strip,
  2.15 determinism + heading hierarchy + sequential ids). Edges 2.1/2.9/2.11–2.15 now `passing`.
- **Verification:** `pytest` 184 passed (was 171) · `ruff check .` clean · `ruff format --check .`
  clean (74 files) · `mypy src/open_rag` clean (35 files). 1B exit gate still open (needs M5b/c + M6).

### 2026-08-16 — M3: Interfaces, registry, config, contract suites
- **What:** Turned the empty `interfaces/ registry/ config/ observability/ pipeline/` markers into a
  working plugin system — **exit-gate 1A foundation complete.** Per stage (`source, parser, metadata,
  chunker, embedder, store`): an ABC (`@abstractmethod` + `__init_subclass__` runtime override
  enforcement via `enforce_overrides`) **and** a `@runtime_checkable Protocol` mirroring its surface
  (third-party packages satisfy the contract structurally, without importing the ABC).
  `src/open_rag/registry/registry.py` — `PluginSpec` (frozen, slots) + `PluginRegistry` mapping
  `(kind, name) → spec`, populated by a `@register` decorator (→ `default_registry`) and
  `load_plugins` via `importlib.metadata` entry points with per-entry `ImportError` isolation +
  duplicate last-wins warning; `build(kind, name, raw_cfg)` validates raw config against the spec's
  `config_model` then constructs; `validate_pipeline(settings)` fail-fasts on an unregistered-but-valid
  `type` at startup. `src/open_rag/config/models.py` — all per-provider `BaseModel` configs + per-stage
  discriminated unions (`Annotated[A | B | C, Field(discriminator="type")]`, every union has a `fake`
  member resolvable now) + `PipelineConfig`; `SemanticChunkerConfig` included as a parseable
  discriminator (impl deferred); `OpenAIEmbedderConfig.api_key: SecretStr | None` (no leak).
  `src/open_rag/config/settings.py` — `Settings(BaseSettings)` (env_prefix `OPENRAG_`,
  env_nested_delimiter `__`, env > YAML > defaults) + `load_settings(path=None)` wrapping Pydantic
  discriminator errors into a friendly `ValueError` naming the valid `type` literals per stage.
  `src/open_rag/observability/logfire.py` — `configure_offline()` + `validate_attributes` (low-
  cardinality label gate); span/metric wrappers **deferred to M11** (see in-phase decisions).
  `src/open_rag/pipeline/assembly.py` — minimal `assemble_pipeline` + `async run_assembled`
  (throwaway wiring proof, NOT the M11 orchestrator); backfills `chunk_id` on the frozen `Vector` by
  reconstruction. `tests/contracts/fakes.py` — all six `Fake*` impls + configs + `register_fakes`;
  `tests/contracts/test_{source,parser,metadata,chunker,embedder,store}_contract.py` — six shared
  contract suites + `TestFake*Contract` subclasses (28 contract assertions). `pyproject.toml` —
  entry-point groups `openrag.sources`/`metadata`/`chunkers` + 5 pytest markers + `--strict-markers`.
- **Tests added:** 51 new — 6× contract suites (28 assertions across `tests/contracts/`) +
  `tests/unit/test_interfaces.py` (1) + `test_config.py` (+5) + `test_registry.py` (8) +
  `test_observability.py` (3) + `test_assemble_pipeline.py` (2) + `test_config.py` marker test (2).
  Edges 8.1–8.6 (config/registry) + 11.2 (logfire low-cardinality) now `passing`.
- **Verification:** `pytest` 120 passed · `pytest -m contract` 28 passed (92 deselected) ·
  `ruff check .` clean · `ruff format --check .` clean (56 files) · `mypy src/open_rag` clean (30 files) ·
  coverage 97% (483 stmts, 14 missing — registry `@register` decorator + entry-point error branches,
  exercised when real plugins land in M4+). **M3 exit gate + 1A exit gate: PASSED.**

### 2026-07-31 — M2: Core domain models
- **What:** `src/open_rag/core/ids.py` (`OPENRAG_NAMESPACE` fixed UUID, `normalize_text` NFKC +
  whitespace collapse, `content_hash` sha256-of-normalized, `chunk_id` doc-namespaced + section-baked,
  `pos_key`, `doc_id_from_content` content-addressed UUIDv5) and `src/open_rag/core/types.py` (10
  frozen stdlib dataclasses + cached `pydantic.TypeAdapter` JSON codec `to_json`/`from_json`).
  `core/__init__.py` re-exports. **Reconciled `plan.md` M2 → impl-plan §4/§10.2/§12** (architecture-
  of-record wins): field sets are the union of both (user-confirmed); `doc_id_from_path` →
  `doc_id_from_content` (path-decoupled, else edge 7.5 breaks); `Vector` fields renamed
  `embed_model`/`embed_dims`; `Record` split into §4 `Record` (vector-store) + `DocumentRecord`
  (manifest); `Chunk` gained §12 provenance + §4 fields; `TableData.html` added; `ParsedDocument.
  is_complete=False` default is load-bearing.
- **Tests added:** `tests/unit/core/test_ids.py` (23) + `tests/unit/core/test_types.py` (46) = 69 new
  (incl. edge 4.12 `test_chunk_id_namespaced_by_doc`, `test_chunk_id_includes_section`,
  `test_chunk_id_ignores_chunk_index`, `test_tabledata_spans_roundtrip_tuple`, `test_all_models_frozen`).
- **Verification:** `pytest tests/unit/core/ -v` 68 pass (+1 smoke = 69 total); `ruff check` clean;
  `ruff format --check` clean; `mypy src/open_rag` clean (18 files). **M2 exit gate: PASSED.**

### 2026-07-31 — M1: Project skeleton
- **What:** `open_rag` package (15 subpackages) + `__version__ = "0.1.0"`; `pyproject.toml` (split deps:
  core / `[parsers]` extra / `[dev]` extra; entry-point groups `openrag.parsers|embedders|stores`;
  ruff `extend-exclude=["docs"]`, line 100, py311, `ANN` on, tests ignore `ANN`; mypy strict on
  `open_rag`; pytest `asyncio_mode="auto"`); `tests/unit/test_smoke.py`; `docker-compose.yml`
  (Qdrant v1.16.2 + `app` under `profiles:[app]` so it doesn't start in M1); `Dockerfile`;
  `.env.example`; `config.yaml` (ollama + qdrant); `.github/workflows/ci.yml`; `.gitignore` fixed
  (docs tracked, `.logfire/` ignored).
- **Tests added:** `test_package_imports_with_version` (1).
- **Verification:** `pytest` 1 passed · `ruff check .` clean · `ruff format --check .` clean (25 files) ·
  `mypy src/open_rag` clean (16 files) · `docker compose up -d qdrant` → `healthy`, HTTP 6333 + gRPC 6334
  responding, Qdrant v1.16.2. **M1 exit gate: PASSED.**

---

## Issues faced in Phase 1

> The dedicated "what went wrong in this phase" log. Newest on top. Format:
> `### YYYY-MM-DD — <issue>` then Symptom → Root cause → Fix → Regression test.
> Capture even minor surprises — they're the value of a phase-specific log.

### 2026-09-01 — docling's default threaded backend intermittently drops pages
- **Symptom:** `PDFParser.parse()` on multi-page PDFs intermittently returned
  `CorruptDocumentError: Page 2 failed to parse; Page 3 failed to parse` (6 of 7 runs on a
  10-page fixture; varying page sets each run) and segfaulted the interpreter once. Single-page
  docs were always fine.
- **Root cause:** docling 2.123.1 made `ThreadedDoclingParseDocumentBackend` (native
  multi-threaded `DoclingThreadedPdfParser`) the default PDF backend. Its native parser fails to
  decode some pages nondeterministically. Not a fixture problem: the same bytes convert 3/3 clean
  with `DoclingParseDocumentBackend` (single-threaded) and 3/3 with `PyPdfiumDocumentBackend`, and a
  serial pypdfium2 load of all 100 pages had zero failures across 3 trials.
- **Fix:** pin the backend in `PDFParser._build_converter`
  (`PdfFormatOption(backend=DoclingParseDocumentBackend)`) — still docling-internal (Decision A1),
  no new dependency, restores determinism.
- **Regression test:** `test_pdf_multi_page_all_pages_convert` (10-page in-memory fixture, asserts
  all pages convert) — RED against the threaded default, GREEN with the pin.

### 2026-09-01 — docling memory budget: the 150 MB exit-gate estimate is unmeetable
- **Symptom:** edge 2.3 (`<150MB peak for a large PDF`) failed with a 1.59 GB ru_maxrss delta.
- **Root cause:** two components. (1) Docling lazy-loads its models (~1.6 GB) on the first
  *convert*, not at constructor time — that fixed cost must be excluded from a per-document budget
  via a warm-up parse. (2) The marginal per-document peak is ~3.7-4 MB/page (358-409 MB for 100
  text pages), and **no documented option reduces it**: `do_ocr=False`/`do_table_structure=False`
  (no change), `settings.perf.page_batch_size=1` (no change), windowed `page_range` conversion
  (worse: 549 MB — per-window native allocations accumulate), threaded backend with
  `parser_threads=1` (stable but 687 MB), CPU-only inference (1.3 GB). Repeated small parses
  plateau (~1.6 GB baseline + allocator warm-up) — a large bounded working set, not an unbounded leak.
- **Fix:** budget recalibrated per plan step 14 ("calibrate against real run, keep headroom") to
  **600 MB marginal post-warm-up** — headroom over the observed 358-409 MB, still failing the
  pathological paths (threaded default 687 MB, CPU-only 1.3 GB). Documented in the test body.
- **Regression test:** `test_parser_large_pdf_memory` (slow) — warm-up + 100-page parse + ru_maxrss
  high-water delta < 600 MB.

### 2026-07-31 — PyPI unreachable from WSL (uv pip install hangs)
- **Symptom:** `uv pip install -e ".[dev]"` hangs indefinitely; venv gets zero packages after 10+ min.
- **Root cause:** WSL's resolver (`10.255.255.254` in `/etc/resolv.conf`) returns **IPv6-only** for
  `pypi.org` (`2a04:4e42::223`), and **IPv6 connectivity is broken** in this WSL2 distro
  (`curl -6` → "Couldn't connect"). `files.pythonhosted.org` resolves to IPv4 and works (HTTP 200),
  but uv needs the `pypi.org` *index* to resolve packages, so it stalls.
- **Diagnosis:** `dig @8.8.8.8 pypi.org A +short` → `151.101.0.223/64.223/128.223/192.223` (pypi.org
  has IPv4; the local resolver is the problem, not PyPI).
- **Fix:** pin `pypi.org` to a Fastly IPv4 in `/etc/hosts` (needs sudo — no passwordless sudo here,
  so user-run): `echo '151.101.128.223 pypi.org' | sudo tee -a /etc/hosts`. After that, uv reaches
  the index over IPv4. (Persistent fix: `[network] generateHosts=false` in `/etc/wsl.conf`, or fix
  WSL IPv6.) Note: WSL auto-generates `/etc/hosts`, so this pin is per-session until wsl.conf is set.
- **Regression test:** N/A (environment, not code). Recorded so we don't re-debug it next session.
- **Update 2026-07-31:** RESOLVED — user reported they had changed network mid-install; once on a
  stable network, `uv pip install -e ".[dev]"` completed (exit 0). The WSL-resolver/IPv6 theory was
  a red herring; no `/etc/hosts` pin required.

---

## Blockers / waiting

> Anything blocking progress, and what's needed to unblock. Include the date raised.

- **2026-07-31 — PyPI unreachable (WSL IPv6/DNS).** RESOLVED. Root cause was the user's network
  changing mid-install (not the WSL resolver as first theorized — see issue log). `uv pip install
  -e ".[dev]"` completed cleanly once the network was stable. No `/etc/hosts` pin needed.

---

## Phase 1 decisions (in-phase choices, not project-level)

> Non-obvious choices made *during* Phase 1 implementation (signature tweaks, library version pins,
> test fixtures). Project-level decisions stay in `PROGRESS.md`; this is for in-phase detail.

### 2026-09-01 — M5b: pin `DoclingParseDocumentBackend`; threaded default avoided
- docling 2.123.1's default PDF backend is the new native multi-threaded parser
  (`ThreadedDoclingParseDocumentBackend`), which we found flaky (intermittent page-loss, one
  segfault). The parser pins single-threaded `DoclingParseDocumentBackend` — same docling-parse
  engine, stable 3/3, still inside Decision A1 (no new dependency). Note the older
  `DoclingParseV4DocumentBackend` was tried first but is deprecated since docling 2.74 ("Use
  DoclingParseDocumentBackend instead") — don't "upgrade" back to it.
- Encrypted-PDF detection (2.6) is a pre-conversion `b"/Encrypt"` byte sniff, because docling
  reports encrypted files as generically "not valid" with no password token. Documented caveat: a
  content stream containing the literal string false-positives into `PasswordProtectedError` —
  acceptable for Phase 1 (no credential plumbing; any encrypted file is unparseable regardless).
- Contract tension resolved with a `sample_bytes: bytes = b"hello"` class attribute on
  `ParserContract`; binary parsers override it with real fixture bytes (PDF) while text parsers
  keep the default.

### 2026-08-18 — M4: typed `SourceError` for enumeration/read failures
- The §9.1/§10.6 safety invariant ("permission error must raise, never silently truncate — the
  indexer aborts and deletes nothing") needs a typed surface the indexer can catch. M4 introduces
  `SourceError(Exception)` in `src/open_rag/sources/_errors.py` (re-exported from `open_rag.sources`),
  raised chained (`raise SourceError(...) from e`) for any `OSError`/`PermissionError` during
  `list_documents` or `read()`. Chosen over propagating raw `OSError` because cloud connectors
  (Phase 4) will raise non-`OSError` auth/503 errors — a single typed surface lets the indexer catch
  "enumeration failed" independent of provider exception taxonomy. The contract suite only asserts
  *some* exception propagates (`test_enumeration_failure_propagates`); M4's edge 1.5 asserts
  `SourceError` specifically for a real filesystem permission error.

### 2026-08-18 — M4: shared `_fs` walker (not a plugin) so neither source imports the other
- `LocalFolderSource` and `UploadSource` share the same lazy directory walk + hashing + `DocumentRef`
  construction. Putting the shared helper in `local.py` would force `upload.py` to import it —
  violating architecture-diagram §6 ("no plugin imports another plugin"). The helpers live in
  `src/open_rag/sources/_fs.py` as a private non-plugin module (no `@register`, no entry point);
  both sources are thin wrappers. `UploadSource` = the same walker with `extensions=None` and
  `follow_symlinks=False`. Assumes the M12 upload API writes atomically (temp file + rename), so any
  file visible to `UploadSource` is already finalized — no partial-file skipping logic in M4.

### 2026-08-16 — M3: dual ABC + runtime_checkable Protocol per interface
- Every stage has **both** an ABC (internal: built-ins subclass it; `__init_subclass__` + a shared
  `enforce_overrides` helper raise `TypeError` at class-definition time if any abstractmethod is not
  overridden) **and** a `@runtime_checkable Protocol` (public, structural — a third-party
  `openrag-cohere` package can declare `class CohereEmbedder:` with no base and still satisfy
  `isinstance(x, EmbedderProtocol)` + the contract suite). The Protocol mirrors the ABC's abstract
  surface exactly (DRY rule). The registry stores the class ref and calls `spec.cls(cfg)`; **contract
  conformance is the gate, not the base class** — this is what lets new providers be added by config
  alone with zero edits to existing code (CLAUDE.md plugin-model rule).

### 2026-08-16 — M3: Logfire span/metric wrappers deferred to M11
- `logfire` 4.39.0 has **no `logfire.metrics` namespace**; metrics are created via
  `logfire.metric_counter/gauge/histogram/up_down_counter(name, *, unit, description)`, which return
  **private OpenTelemetry `_Proxy*` instruments** (`Gauge` is not importable from
  `opentelemetry.metrics`). Typing those return types cleanly under `mypy --strict` requires the real
  OTel instrument types or `Any`. Per the minimum-code principle, M3 implements only the tested M3
  surface (`configure_offline` + `validate_attributes` low-cardinality gate) and **defers the
  span/metric wrappers to M11** (the orchestration milestone, where per-stage spans are actually
  emitted). Recorded in `STUDY.md` so the logfire metric API reality isn't re-discovered.

### 2026-08-16 — M3: `Fake*` config models live in the config layer (not `tests/`)
- The `Fake*Config` Pydantic models are defined in `src/open_rag/config/models.py` alongside the real
  provider configs (as the `fake` member of every discriminated union), while the `Fake*`
  **implementations** live in `tests/contracts/fakes.py`. Splitting data-from-behavior this way keeps
  the union exhaustive and the config layer self-contained; the registry wires the `fake` type to the
  test `Fake*` class via `register_fakes(registry)`. This mirrors how `ollama`/`qdrant` configs exist
  before their plugins — config data is forward-compatible, plugins register when their milestone lands.

### 2026-08-16 — M3: env > YAML precedence via a per-call `Settings` subclass
- `load_settings(config_path)` needs (a) a caller-supplied YAML path in tests and (b) env vars to still
  override that YAML. `pydantic-settings`' `YamlConfigSettingsSource` defaults `yaml_file=PosixPath('.')`
  (must always pass an explicit path), and YAML must enter via the yaml *source* — not as init kwargs,
  or env couldn't override it. Solution: `load_settings` builds a per-call dynamic `_Settings(Settings)`
  subclass that injects the given path into `settings_customise_sources`, returning the source tuple
  `(init, env, dotenv, yaml, file_secret)` — order = precedence, so env stays above yaml. Edge 8.3
  (`OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama` over a fake YAML) passes: leftover fake fields are ignored
  by `OllamaEmbedderConfig` (extra not forbidden on per-provider models), so it loads with `type=ollama`.

### 2026-07-31 — M2 domain models: frozen dataclasses + cached `TypeAdapter` (not pydantic BaseModel)
- Representation = **frozen stdlib dataclasses** (`frozen=True, slots=True`) per impl-plan §4, with a
  cached `pydantic.TypeAdapter` per type for JSON (`to_json`/`from_json`). Chose this over
  `pydantic.BaseModel(frozen=True)` because the chunker/embedder hot path builds thousands of
  `Chunk`/`Vector` — `BaseModel.__init__` validates on every construction (cost); dataclasses are
  zero-cost. `TypeAdapter` pays schema-build once and handles nested dataclasses, tuple[int,4],
  `dict[int,Any]` keys, `Optional`, `Literal` at JSON boundaries (cold paths: M10 manifest, M12 API).
  `mypy` strict is the `Literal` enforcement layer (stdlib dataclasses don't validate `Literal` at
  runtime — documented in `types.py`).

### 2026-07-31 — M2 reconciliation: `plan.md` M2 → impl-plan §4/§10.2/§12 (architecture-of-record wins)
- Field sets = **union** of both specs (user-confirmed). Three architecture-of-record corrections:
  (1) `doc_id_from_path` → **`doc_id_from_content(content_hash)`** — path-decoupled, else a moved file
  looks like delete+add and edge 7.5 breaks; path→doc_id mapping lives in StateStore (M10).
  (2) `Vector` fields renamed `model_version→embed_model`, `dim→embed_dims` per §12.
  (3) `Record` name collision → §4 `Record` (vector-store: `id, vector, metadata`) keeps the name;
  plan.md M2 manifest row renamed **`DocumentRecord`**. Both defined in M2.
- `chunk_id` includes `section` per §10.2, in the readable `{sv}::{doc_id}::{short}` shape:
  `short = sha256(f"{section or ''}|{content_hash}")[:16]`. `chunk_index` excluded (reordering stable).
  `section or ""` encoding (never the literal `"None"`). `OPENRAG_NAMESPACE` = hardcoded UUID literal
  `c50a6693-cfc4-4521-8f92-88796bb1e615` (not `uuid.NAMESPACE_OID`). `Chunk` carries §12 provenance
  (`parser_version`, `chunker_version`); `ParsedDocument.is_complete` defaults `False` (§4: empty
  parse is explicit, never silent `[]`). `docs/phase-1/plan.md` M2 updated to match.

### 2026-07-31 — `[parsers]` extra split
- Heavy parser libs (docling → torch, ~GBs) moved out of core `dependencies` into a `[parsers]` optional
  extra. M1 installs `.[dev]` only (fast, lightweight); `.[parsers]` is added at M5 when the first real
  parser lands. Keeps the skeleton install seconds-fast and torch-free until parsing is built.

### 2026-07-31 — Docs tracked in git + `.logfire/` ignored
- Repo is private, so planning docs are tracked. Removed the 6 `.gitignore` lines that excluded `/docs`,
  `CLAUDE.md`, `ARCHITECTURE.md`, `PROGRESS.md`, `PROJECT-STRUCTURE.md`, `STUDY.md`. Added `.logfire/`
  (local Logfire telemetry buffer) to `.gitignore`. User will re-remove doc tracking when open-sourcing.

### 2026-07-31 — ruff `extend-exclude = ["docs"]`
- `ruff format` was rewriting the hand-maintained Python code-fence sketches inside
  `docs/implementation-plan.md` (re-aligning comment columns). Added `extend-exclude = ["docs"]` to
  `[tool.ruff]` so the formatter/linter apply to `src/` + `tests/` only. CI's `ruff format --check .`
  now passes without touching plan docs.

---

## Exit-gate checklist (fill as each gate is met)

- [x] **1A exit gate:** `Fake*` impls pass every interface contract suite; empty pipeline assembles from config and runs with no real providers. — **Met 2026-08-16 (M3).** `pytest -m contract` 28 green; `test_assemble_pipeline_fake_end_to_end` + `test_assemble_pipeline_empty_source_runs_clean` prove end-to-end fake wiring; no real provider code exists.
- [ ] **1B exit gate:** source doc parses through any format parser to a populated `ParsedDocument`; all parsers pass shared `Parser` contract suite; permission errors raise, not truncate.
- [ ] **1C exit gate:** any chunker → stable-ID chunks; Ollama + OpenAI pass identical `Embedder` contract suite; swapping `embedder.type` = zero pipeline code changes (demonstrated by test).
- [ ] **1D exit gate:** end-to-end ingest into Qdrant via indexer; second run unchanged = proven no-op (zero embed, zero writes); modified/deleted/moved diffs exact; crash → reconcilable `in_progress`, not corruption.
- [ ] **1E exit gate:** `docker compose up` → healthy app + Qdrant; upload → ingest → re-trigger = no-op, observable in Logfire, all under test.