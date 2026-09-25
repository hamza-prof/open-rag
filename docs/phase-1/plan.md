# Phase 1 — Production Ingestion Platform: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development`
> (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic, reproducible, plugin-based, config-driven RAG *ingestion* pipeline
that turns raw documents into a searchable Qdrant vector index, with first-class incremental
indexing (re-ingest unchanged = no-op) and crash-safe state — delivered in five sequential phases
(1A–1E, milestones M1–M15).

**Architecture:** Every stage (`DocumentSource`, `Parser`, `MetadataExtractor`, `Chunker`,
`Embedder`, `VectorStore`) is a plugin behind an ABC+Protocol interface, resolved by config via a
hybrid entry-points+decorator `PluginRegistry`. A SQLite/WAL `StateStore` manifest is the source of
truth; Qdrant vectors are derived. `IncrementalIndexer` diffs old vs new chunk sets with a two-level
hash gate (document hash → chunk hash), writes manifest-first in a saga, and reconciles via a
janitor. Orchestration is async (FastAPI `BackgroundTasks` behind a `JobRunner` interface).
Observability is Pydantic Logfire (spans + low-cardinality metrics).

**Tech Stack:** Python 3.11+ · FastAPI (async) · Pydantic v2 + pydantic-settings (discriminated
unions) · Qdrant (`AsyncQdrantClient`, gRPC, COSINE, int8 scalar quantization) · Ollama API
(primary embedder, `ollama.embed` async) + OpenAI (interface proof) · Docling (PDF, MIT) +
markdown-it-py (Markdown) + trafilatura (HTML) + python-docx (DOCX) + charset-normalizer (TXT) ·
SQLite WAL (manifest + embedding cache) · Pydantic Logfire · pytest + pytest-asyncio +
testcontainers[qdrant] · Docker Compose.

## Global Constraints

- **Python 3.11+**, fully type-hinted, `mypy src/open_rag` clean, `ruff check .` and
  `ruff format --check .` clean before any milestone is done.
- **TDD:** write the failing test first, make it pass, refactor. No retrofitted tests.
- **Deterministic & reproducible (Phase 1):** no AI decision-making, no generation. Deterministic
  chunk IDs = `{strategy_version}::{doc_id}::{content_hash[:16]}`; pos_key =
  `{doc_id}::{section}::{chunk_index}`. Embeddings cached by `model_version + content_hash`.
  Vector equality is cosine-with-tolerance (Decision C) — hosted APIs are not byte-deterministic.
- **Plugin contract:** every implementation passes its interface's shared contract suite
  (`tests/contracts/`). New provider = new package + entry point + passing the suite; **zero edits
  to existing code**.
- **Logfire in tests/CI:** `logfire.configure(send_to_logfire=False, console=False)` — offline,
  deterministic, no network sink. Low-cardinality metric labels only (`provider`, `chunker`,
  `parser`, `stage`, `status`); `doc_id`/`run_id`/`chunk_id` are span/log fields, **not** labels.
- **Incremental indexing invariants:** refuse to sync an empty incoming list (would wipe the
  collection); guard large deletion counts; if `list_documents` raises (permission/auth), abort the
  whole pass and delete **nothing** — a permission error must never masquerade as a deletion.
- **Secrets:** never leak in serialized config (Pydantic `SecretStr` / redacted).
- **Karpathy rules:** state assumptions explicitly, write the minimum code that solves the problem,
  touch only what the milestone requires, turn each milestone into verifiable success criteria.
- **Doc sync:** on milestone completion update `docs/phase-1/progress.md` (detail) **and** root
  `PROGRESS.md` (summary); move `docs/phase-1/edge-cases.md` rows `planned → test-written → passing`.
- **Qdrant API notes (from research):** `search`/`search_batch` are removed on current
  `qdrant-client` — use `query_points`/`query_batch_points` (`query=`, `using=`). COSINE scores are
  returned raw in **[-1, 1]** — OpenRAG normalizes to [0, 1] via `(score + 1) / 2`. Quantization is
  `models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(type=ScalarType.INT8,
  quantile=0.99, always_ram=True))`. Upsert uses `models.PointStruct`. Pin Qdrant image
  `qdrant/qdrant:v1.16.2` in compose and testcontainers.

> **Granularity convention:** M1 (the first milestone to execute) is written as bite-sized TDD
> steps with real code, ready to run. M2–M15 are written as **detailed milestone specs** — exact
> files, interface signatures (Consumes/Produces), the test list (cross-referenced to
> `docs/phase-1/edge-cases.md`), and verify/acceptance criteria. When a milestone becomes next to
> execute, expand it into bite-sized TDD steps (per `superpowers:executing-plans`). This avoids
> speculative code for milestones whose signatures may still shift during earlier milestones.

---

## File structure (target by end of Phase 1)

```
src/open_rag/
├─ __init__.py                      # __version__
├─ core/
│  ├─ types.py                      # DocumentRef, ParsedDocument, Element, ElementMetadata,
│  │                                #   TableData, Chunk, Vector, Record, ScoredDoc
│  └─ ids.py                        # doc_id, chunk_id, pos_key, content_hash helpers
├─ interfaces/
│  ├─ __init__.py
│  ├─ source.py                     # DocumentSource ABC + Protocol
│  ├─ parser.py                     # Parser ABC + Protocol
│  ├─ metadata.py                   # MetadataExtractor ABC + Protocol
│  ├─ chunker.py                    # BaseChunker ABC + Chunker Protocol
│  ├─ embedder.py                   # Embedder ABC + Protocol
│  └─ store.py                      # VectorStore ABC + Protocol
├─ registry/
│  └─ registry.py                   # PluginRegistry (entry points + @register decorator)
├─ config/
│  ├─ settings.py                   # BaseSettings (YAML + env_nested_delimiter="__")
│  └─ models.py                     # per-provider discriminated-union config models
├─ sources/
│  ├─ local.py                      # LocalFolderSource
│  └─ upload.py                     # UploadSource
├─ parsers/
│  ├─ markdown.py                   # MarkdownParser (M5a)
│  ├─ pdf.py                        # PDFParser / Docling (M5b)
│  ├─ html.py                       # HTMLParser / trafilatura (M5c)
│  ├─ docx.py                       # DocxParser / python-docx (M5c)
│  └─ txt.py                        # TxtParser / charset-normalizer (M5c)
├─ metadata/
│  └─ default.py                    # DefaultMetadataExtractor
├─ chunkers/
│  ├─ base.py                       # BaseChunker (normalize, content_hash, chunk_id)
│  ├─ recursive.py                  # RecursiveChunker (default)
│  ├─ fixed.py                      # FixedChunker
│  └─ section.py                    # SectionChunker
├─ embedders/
│  ├─ ollama.py                     # OllamaEmbedder (primary)
│  └─ openai.py                     # OpenAIEmbedder (interface proof)
├─ stores/
│  └─ qdrant.py                     # QdrantVectorStore (async)
├─ indexing/
│  ├─ state.py                      # StateStore ABC + SQLiteStateStore (WAL)
│  ├─ diff.py                       # diff_chunk_sets
│  └─ incremental.py                # IncrementalIndexer.sync + saga + janitor
├─ pipeline/
│  ├─ pipeline.py                   # Pipeline orchestrator (async, per-stage spans)
│  └─ jobs.py                       # JobRunner ABC + BackgroundJobRunner
├─ api/
│  ├─ main.py                       # FastAPI app
│  └─ routes.py                     # /api/v1/* + /health
├─ dashboard/
│  ├─ routes.py
│  └─ templates/                    # Jinja2 + HTMX
└─ observability/
   └─ logfire.py                    # configure() + span/metric helpers
tests/
├─ unit/                            # per-module unit tests
├─ integration/                     # pipeline + Qdrant (testcontainers) + incremental
└─ contracts/                       # per-interface contract suites (every plugin must pass)
```

---

# Phase 1A — Foundation & skeleton

**Exit gate 1A:** `Fake*` implementations pass every interface contract suite; config loads +
validates against the registry; the empty pipeline assembles from config and runs with no real
providers. No parsing/chunking/embedding code exists yet.

---

### Task M1: Project skeleton  *(bite-sized TDD steps — execute first)*

**Files:**
- Create: `pyproject.toml`, `src/open_rag/__init__.py`, `src/open_rag/{core,interfaces,registry,
  config,sources,parsers,metadata,chunkers,embedders,stores,indexing,pipeline,api,dashboard,
  observability}/__init__.py`, `tests/__init__.py`, `tests/unit/__init__.py`,
  `tests/unit/test_smoke.py`, `docker-compose.yml`, `Dockerfile`, `.env.example`,
  `.github/workflows/ci.yml`, `config.yaml`, `.gitignore`
- Test: `tests/unit/test_smoke.py`

**Interfaces:** Consumes none. Produces an importable `open_rag` package with `__version__` and the
toolchain (ruff/mypy/pytest) configured.

- [ ] **Step 1: Write the failing smoke test**

```python
# tests/unit/test_smoke.py
import open_rag


def test_package_imports_with_version():
    assert isinstance(open_rag.__version__, str)
    assert open_rag.__version__  # non-empty
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/unit/test_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'open_rag'` (package not created yet).

- [ ] **Step 3: Create `pyproject.toml` with deps + tool config + entry-point groups**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "open-rag"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "fastapi",
  "uvicorn[standard]",
  "pydantic>=2.5",
  "pydantic-settings>=2.5",
  "pyyaml",
  "logfire",
  "httpx",
  "tenacity",
  "anyio",
  "docling",
  "markdown-it-py",
  "mdit-py-plugins",
  "trafilatura>=2.0",
  "python-docx",
  "charset-normalizer",
  "beautifulsoup4",
  "lxml",
  "ollama",
  "openai",
  "tiktoken",
  "qdrant-client>=1.12",
]

[project.optional-dependencies]
dev = [
  "pytest>=8",
  "pytest-asyncio>=0.24",
  "pytest-cov",
  "ruff",
  "mypy",
  "testcontainers[qdrant]",
]

# Built-in plugins self-register via @register; external packages use these groups.
[project.entry-points."openrag.parsers"]
markdown = "open_rag.parsers.markdown:MarkdownParser"
pdf = "open_rag.parsers.pdf:PDFParser"
html = "open_rag.parsers.html:HTMLParser"
docx = "open_rag.parsers.docx:DocxParser"
txt = "open_rag.parsers.txt:TxtParser"

[project.entry-points."openrag.embedders"]
ollama = "open_rag.embedders.ollama:OllamaEmbedder"
openai = "open_rag.embedders.openai:OpenAIEmbedder"

[project.entry-points."openrag.stores"]
qdrant = "open_rag.stores.qdrant:QdrantVectorStore"

[tool.hatch.build.targets.wheel]
packages = ["src/open_rag"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "ANN"]

[tool.mypy]
python_version = "3.11"
strict = true
packages = ["open_rag"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
testpaths = ["tests"]
addopts = "-ra"
```

- [ ] **Step 4: Create the package skeleton**

```python
# src/open_rag/__init__.py
__version__ = "0.1.0"
```

Create empty `__init__.py` in each subpackage listed in the file-structure map (so imports resolve
and `mypy --packages` works). No code yet — just `# package marker` placeholders.

- [ ] **Step 5: Run the smoke test to verify it passes**

Run (from repo root): `pip install -e ".[dev]" && pytest tests/unit/test_smoke.py -v`
Expected: PASS.

- [ ] **Step 6: Write `docker-compose.yml`, `Dockerfile`, `.env.example`, `config.yaml`**

```yaml
# docker-compose.yml
services:
  qdrant:
    image: qdrant/qdrant:v1.16.2
    ports: ["6333:6333", "6334:6334"]
    volumes: ["qdrant_data:/qdrant/storage"]
    healthcheck:
      test: ["CMD-SHELL", "bash -c '</dev/tcp/localhost/6333'"]
      interval: 5s
      timeout: 3s
      retries: 10
  app:
    build: .
    ports: ["8000:8000"]
    env_file: [.env]
    volumes: ["./data:/data", "./config.yaml:/app/config.yaml:ro"]
    depends_on:
      qdrant: { condition: service_healthy }
volumes: { qdrant_data: {} }
```

```dockerfile
# Dockerfile
FROM python:3.11-slim AS base
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev]"
COPY . .
CMD ["uvicorn", "open_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

```bash
# .env.example
OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama
OPENRAG_PIPELINE__EMBEDDER__HOST=http://localhost:11434
OPENRAG_PIPELINE__EMBEDDER__MODEL=nomic-embed-text
OPENRAG_PIPELINE__STORE__TYPE=qdrant
OPENRAG_PIPELINE__STORE__HOST=localhost
OPENRAG_PIPELINE__STORE__GRPC_PORT=6334
LOGFIRE_SEND_TO_LOGFIRE=false
```

```yaml
# config.yaml
pipeline:
  source: { type: local, path: ./data }
  parser: { type: markdown }
  chunker: { type: recursive, chunk_size: 1024, overlap: 128 }
  embedder: { type: ollama, host: http://localhost:11434, model: nomic-embed-text }
  store: { type: qdrant, host: localhost, grpc_port: 6334, collection: openrag }
```

- [ ] **Step 7: Write the CI workflow**

```yaml
# .github/workflows/ci.yml
name: ci
on: [push, pull_request]
jobs:
  lint-type-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -e ".[dev]"
      - run: ruff check .
      - run: ruff format --check .
      - run: mypy src/open_rag
      - run: pytest -q
        env: { LOGFIRE_SEND_TO_LOGFIRE: "false" }
```

- [ ] **Step 8: Run the full verification suite**

Run:
```bash
ruff check . && ruff format --check . && mypy src/open_rag && pytest -q
docker compose up -d qdrant && docker compose ps   # qdrant healthy
```
Expected: all clean; Qdrant reports healthy; `docker compose down` after.

- [ ] **Step 9: Commit**

```bash
git init && git add -A
git commit -m "feat(M1): project skeleton — package, tooling, compose, CI"
```

**Verify (M1 done):** `pytest` empty-green, `ruff`/`mypy` clean, `docker compose up qdrant` healthy.
Update `docs/phase-1/progress.md` (M1 → done) + `PROGRESS.md`.

---

### Task M2: Core domain models

**Files:**
- Create: `src/open_rag/core/types.py`, `src/open_rag/core/ids.py`
- Test: `tests/unit/core/test_types.py`, `tests/unit/core/test_ids.py`

**Interfaces:**
- Consumes: none.
- Produces (used by every later milestone). Field sets reconcile this spec with
  `docs/implementation-plan.md` §4/§10.2/§12 (architecture-of-record); see M2 decision log in
  `docs/phase-1/progress.md`. Representation = **frozen stdlib dataclasses**; JSON codec via a cached
  `pydantic.TypeAdapter` (`to_json(obj, T)` / `from_json(T, str)` in `types.py`).
  - `DocumentRef(doc_id, path, size, mtime, ctime, content_hash, mime: str|None = None)`
  - `ElementMetadata(source: str, *, section: str|None, heading_path: list[str], heading_level: int|None, page_number: int|None, line_start: int|None, line_end: int|None, parent_id: str|None, reading_order_index: int|None, content_layer: str|None, languages: list[str], base_dir: str|None, ocr_confidence: float|None, coordinates: tuple[4 floats]|None, tags: list[str], extra: dict[str,Any])`
  - `Element(element_id, kind: Literal["text","heading","table","code","list"], text, metadata: ElementMetadata, level: int|None = None, table: TableData|None = None)`
  - `TableData(rows: list[list[str]], caption: str|None, spans: list[tuple[int,int,int,int]], html: str|None)`
  - `ParsedDocument(doc_id, source, parser_version, content_hash, *, elements: list[Element] = [], pages: dict[int,Any]|None = None, toc: list[dict]|None = None, is_complete: bool = False, metadata: dict[str,Any] = {})`
  - `Chunk(chunk_id, doc_id, pos_key, text, content_hash, strategy, strategy_version, chunk_index, *, section: str|None = None, start_char/end_char/token_count/page/source/content_type: str|None = None, heading_path: list[str] = [], parser_version: str = "", chunker_version: str = "", metadata: dict[str,Any] = {})`
  - `Vector(chunk_id, values: list[float], embed_dims: int, embed_model: str)`
  - `Record(id, vector: list[float], metadata: dict[str,Any] = {})` — §4 vector-store canonical (M9 expands; point id `uuid5("{doc_id}#{section}:{chunk_index}")` computed in M9).
  - `DocumentRecord(doc_id, path, content_hash, metadata_hash, status: Literal["in_progress","committed","failed"], updated_at: str, *, chunk_ids: list[str] = [], vector_ids: list[str] = [])` — StateStore manifest row (plan.md M2 `Record` renamed to avoid §4 collision; M10 expands).
  - `ScoredDoc(chunk_id, score: float, *, payload: dict[str,Any] = {}, distance: float|None = None)`
  - `ids.py`: `OPENRAG_NAMESPACE` (fixed UUID literal), `normalize_text(text) -> str` (NFKC + whitespace collapse), `content_hash(text) -> str` (sha256 hex of normalized text — the *chunk-text* hash, distinct from the raw-bytes document hash), `chunk_id(strategy_version, doc_id, section: str|None, content_hash) -> str` (`f"{sv}::{doc_id}::{sha256(f'{section or ''}|{content_hash}')[:16]}"` — doc-namespaced + section-baked per §10.2; `chunk_index` excluded), `pos_key(doc_id, section: str|None, chunk_index) -> str` (`f"{doc_id}::{section or ''}::{chunk_index}"`), `doc_id_from_content(content_hash) -> str` (content-addressed UUIDv5, **path-decoupled** per §10.1; path→doc_id mapping lives in StateStore M10).

**Tests** (cross-ref `edge-cases.md`):
- `test_types_roundtrip_json` — every model serializes to JSON and back unchanged (via `to_json`/`from_json`).
- `test_types_empty_*` — empty `ParsedDocument` (`is_complete=False`), empty `TableData`, `[]` chunks.
- `test_types_unicode_emoji` — CJK + emoji preserved in `Element.text`.
- `test_types_datetime_serialization` — `updated_at` ISO-8601 round-trip.
- `test_ids_deterministic` — same inputs → same `chunk_id`/`pos_key`/`doc_id`/`content_hash`.
- `test_chunk_id_namespaced_by_doc` — same content under two `doc_id`s → different `chunk_id` (edge 4.12).
- `test_chunk_id_includes_section` / `test_chunk_id_ignores_chunk_index` — §10.2 reconciliation.
- `test_content_hash_stable` — normalized text hashing is order/whitespace-stable per defined rule.
- `test_tabledata_spans_roundtrip_tuple` — `tuple[int,int,int,int]` survives JSON (regression guard).
- `test_all_models_frozen` — `setattr` raises `FrozenInstanceError` on every model.

**Verify:** unit tests pass; `ruff`/`mypy` clean. Update progress + edge-case row 4.12 to `passing`.

---

### Task M3: Interfaces, registry, config, contract suites

**Files:**
- Create: `src/open_rag/interfaces/{source,parser,metadata,chunker,embedder,store}.py`,
  `src/open_rag/registry/registry.py`, `src/open_rag/config/{settings,models}.py`,
  `src/open_rag/observability/logfire.py`,
  `tests/contracts/{test_source_contract,test_parser_contract,test_metadata_contract,
  test_chunker_contract,test_embedder_contract,test_store_contract}.py`,
  `tests/unit/test_registry.py`, `tests/unit/test_config.py`, plus `Fake*` impls in
  `tests/contracts/fakes.py`.

**Interfaces:**
- Produces (signatures later milestones rely on):
  - `DocumentSource.list_documents() -> AsyncIterator[DocumentRef]`; `read(ref) -> bytes`
  - `Parser.parse(ref: DocumentRef, raw: bytes) -> ParsedDocument` (property `parser_version`)
  - `MetadataExtractor.extract(parsed: ParsedDocument) -> dict[str, Any]`
  - `Chunker.chunk(parsed: ParsedDocument) -> list[Chunk]` (`BaseChunker` provides normalize/hash/id)
  - `Embedder.embed(texts: list[str]) -> list[Vector]` (async); property `model_version`, `dim`
  - `VectorStore.upsert(vectors, payloads)`, `delete(ids)`, `query(vector, top_k, filter) -> list[ScoredDoc]`, `ensure_collection(dim, model_version)`
  - `PluginRegistry.build(kind, name, cfg) -> Plugin`; `load_plugins(kind)` (per-entry `ImportError` isolation)
  - `Settings` (pydantic-settings, `env_prefix="OPENRAG_"`, `env_nested_delimiter="__"`, YAML source with env override)
- Each interface = one ABC (`@abstractmethod`, shared utils, runtime enforcement) + one Protocol
  (structural, zero coupling for 3rd-party plugins).
- Config = Pydantic discriminated unions (`Annotated[Union[...], Field(discriminator="type")]`)
  per stage; `type: Literal["ollama"]` etc.
- Logfire helper: `configure_offline()` = `logfire.configure(send_to_logfire=False, console=False)`;
  `span(name, **attrs)`; `metric_counter`/`metric_histogram` wrappers enforcing low-cardinality.

**Tests** (cross-ref `edge-cases.md` §8):
- `test_config_unknown_type_rejected` (8.1), `test_config_missing_discriminator` (8.2),
  `test_config_env_override` (8.3 — `OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama`),
  `test_registry_bad_plugin_isolated` (8.4), `test_config_no_secret_leak` (8.5 — `SecretStr`),
  `test_registry_fail_fast` (8.6).
- `Fake*` impl per interface passes its contract suite (parametrized conftest).

**Verify (exit gate 1A):** `Fake*` impls pass every contract suite; config validates against the
registry; an empty `Pipeline` assembles from config and runs end-to-end with `Fake*` providers.

---

# Phase 1B — Sources & parsing

**Exit gate 1B:** a document from `LocalFolderSource` parses through any format parser to a
populated `ParsedDocument` with structure + metadata; all parsers pass the shared `Parser` contract
suite; permission errors raise rather than truncate.

---

### Task M4: DocumentSource — local folder + upload

**Files:** `src/open_rag/sources/local.py`, `src/open_rag/sources/upload.py`, `tests/unit/sources/test_local.py`, `tests/integration/test_upload_source.py`

**Interfaces:** Consumes `DocumentSource` (M3), `ids.doc_id_from_content`. Produces `LocalFolderSource`, `UploadSource`.

**Tests** (edge-cases §1): 1.1 empty dir, 1.2 nested, 1.3 unsupported types, 1.4 symlink cycle, 1.5 permission error raises, 1.6 large dir streaming, 1.7 empty file, 1.8 same content two paths.

**Verify:** contract + edge-case tests pass. `UploadSource` streams to disk (bounded memory).

---

### Task M5a: Parser — Markdown  *(first parser — Decision B)*

**Files:** `src/open_rag/parsers/markdown.py`, `tests/unit/parsers/test_markdown.py`

**Interfaces:** Consumes `Parser` (M3), `core.types`. Produces `MarkdownParser` (`parser_version = "markdown-it-py:0.1"`), heading hierarchy via token walk + line numbers (`token.map`), frontmatter via `mdit_py_plugins.front_matter`.

**Tests** (edge-cases §2): 2.1 empty, 2.11 no headings, 2.12 frontmatter only, 2.13 code blocks, 2.14 unicode/emoji, 2.15 determinism, plus `test_md_tables` (2.9).

**Verify:** contract + edge-case tests; deterministic (same input+version → identical elements).

---

### Task M5b: Parser — PDF (Docling, Decision A = A1)

**Files:** `src/open_rag/parsers/pdf.py`, `tests/unit/parsers/test_pdf.py`, `tests/fixtures/`

**Interfaces:** Consumes `Parser` (M3). Produces `PDFParser` using `docling.document_converter.DocumentConverter` with `PdfPipelineOptions(do_ocr=True, do_table_structure=True, table_structure_options=TableStructureOptions(mode=TableFormerMode.ACCURATE))`; maps `doc.texts` (with `item.prov[0].page_no`) + `doc.tables` (`export_to_dataframe`/`export_to_markdown`) to `Element`/`TableData`; `parser_version` includes Docling version.

**Tests** (edge-cases §2): 2.2 corrupt, 2.3 large PDF memory <150MB, 2.6 password-protected (typed `ParseError`), 2.7 scanned OCR, 2.8 multi-column, 2.9 tables, 2.10 footnotes/form fields, 2.15 determinism.

**Verify:** contract + edge-case tests; deterministic; peak <150MB on large test PDF.

---

### Task M5c: Parsers — HTML, DOCX, TXT

**Files:** `src/open_rag/parsers/{html,docx,txt}.py`, `tests/unit/parsers/test_{html,docx,txt}.py`

**Interfaces:** Consumes `Parser`. Produces `HTMLParser` (hybrid: trafilatura `bare_extraction(with_metadata=True)` for metadata + bs4/lxml structural walk with heading stack and boilerplate pruning — user-approved deviation from trafilatura-only, which flattens structure), `DocxParser` (python-docx `iter_inner_content()` + `Heading N` styles + synthetic `page_number` at explicit `w:br[@w:type="page"]`), `TxtParser` (shared `parsers/_encoding.py` charset-normalizer decode; blank-line paragraph elements). Shared: `parsers/_encoding.py` (`decode_bytes`).

**Tests:** each passes `Parser` contract suite + format edge cases (2.4 binary-as-text, 2.5 non-UTF-8/BOM/CJK/RTL, 2.14 unicode).

**Verify:** each passes the shared `Parser` contract suite.

---

### Task M6: MetadataExtractor

**Files:** `src/open_rag/metadata/default.py`, `tests/unit/metadata/test_default.py`

**Interfaces:** Consumes `MetadataExtractor` (M3), `ParsedDocument`. Produces `DefaultMetadataExtractor` (filename, doc_id, page, section, headings, timestamps, source, tags).

**Tests** (edge-cases §3): 3.1 missing fields, 3.2 duplicate ids, 3.3 None values, 3.4 idempotent.

**Verify:** contract + edge-case tests; idempotent.

---

# Phase 1C — Chunking & embedding (provider-agnostic plumbing)

**Exit gate 1C:** any chunker produces stable-ID chunks; `OllamaEmbedder` and `OpenAIEmbedder` both
pass the identical `Embedder` contract suite; switching `embedder.type` in config swaps the provider
with **zero pipeline code changes** (demonstrated by test).

---

### Task M7: Chunkers

**Files:** `src/open_rag/chunkers/{base,recursive,fixed,section}.py`, `tests/unit/chunkers/test_*.py`

**Interfaces:** Consumes `Chunker`/`BaseChunker` (M3), `core.ids`. Produces `BaseChunker` (normalize whitespace → `content_hash` → `chunk_id` → `pos_key`; `strategy_version`), `RecursiveChunker` (token-aware, pinned `tiktoken` tokenizer, `chunk_size=1024 overlap=128`), `FixedChunker`, `SectionChunker` (heading-aware, no heading crossing). Defer `SemanticChunker`.

**Tests** (edge-cases §4): 4.1 invalid size, 4.2 overlap≥size, 4.3 negative overlap, 4.4 doc<size, 4.5 empty→[], 4.6 huge paragraph, 4.7 unicode boundaries, 4.8 no heading cross, 4.9 code block intact, 4.10 table unit, 4.11 stable IDs, 4.12 no cross-doc collision.

**Verify:** contract + edge-case tests; **stable chunk IDs across re-runs**; deterministic.

---

### Task M8: Embedder — Ollama (primary) + OpenAI (interface proof)

**Files:** `src/open_rag/embedders/{ollama,openai}.py`, `src/open_rag/embedders/base.py` (batching + tenacity retry + cache hook), `tests/unit/embedders/test_*.py`, `tests/integration/test_ollama_embed.py` (needs Ollama running)

**Interfaces:**
- Consumes `Embedder` (M3). Produces:
  - `OllamaEmbedder` — async via `ollama.AsyncClient(host=...).embed(model=..., input=list[str], truncate=True, options={"seed":42,"num_ctx":2048})` → `resp.embeddings`; `model_version = f"ollama:{model}"`; `dim` from first vector (768 for nomic-embed-text, 1024 for mxbai-embed-large/bge-m3).
  - `OpenAIEmbedder` — `openai.AsyncOpenAI(api_key=SecretStr).embeddings.create(model=..., input=list[str])` → `.data[i].embedding`.
  - `batched_embed(texts, batch_size)` with `tenacity` retry (exp backoff) on 429/5xx; mid-batch failure retries failed items only.
- Embedding cache (SQLite table in `StateStore`, M10): `embeddings(model_version TEXT, content_hash TEXT, vector BLOB, PRIMARY KEY(model_version, content_hash))`. Hook lives here; backed by `StateStore` in M10.

**Tests** (edge-cases §5): 5.1 `[]`→`[]` (no API call), 5.2 empty string, 5.3 oversize (truncate policy), 5.4 mid-batch failure, 5.5 429 retry, 5.6 dim mismatch, 5.7 cosine tolerance (Decision C), 5.8 cache hit, 5.9 Ollama deterministic, 5.10 provider swap = zero code changes (both pass same suite).

**Verify:** contract + edge-case tests; **both providers pass the same `Embedder` contract suite** (proves provider-agnostic interface); `OllamaEmbedder` deterministic across runs.

---

# Phase 1D — Vector store & incremental indexing (the core feature)

**Exit gate 1D:** end-to-end ingest into Qdrant via the indexer; second run on unchanged corpus =
proven no-op (zero embed calls, zero vector writes); modified/deleted/moved diffs exact; crash mid-run
leaves a reconcilable `in_progress` state, not corruption.

---

### Task M9: VectorStore — Qdrant

**Files:** `src/open_rag/stores/qdrant.py`, `tests/integration/test_qdrant_store.py` (testcontainers)

**Interfaces:**
- Consumes `VectorStore` (M3). Produces `QdrantVectorStore` with `AsyncQdrantClient(host, grpc_port, prefer_grpc=True)`:
  - `ensure_collection(dim, model_version)` — `get_collection` or `create_collection(vectors_config=VectorParams(size=dim, distance=Distance.COSINE), hnsw_config=HnswConfigDiff(m=16, ef_construct=200, full_scan_threshold=10000), quantization_config=ScalarQuantization(scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=True)))`; store `model_version`+`dim` in collection metadata; **refuse mismatched embed model**.
  - `upsert(vectors, payloads)` — `PointStruct(id=str(UUIDv5(chunk_id)), vector=values, payload=payload)`, `wait=True`.
  - `delete(ids)` — `PointIdsList`; `delete_by_filter(Filter)`.
  - `query(vector, top_k, filter)` — `client.query_points(collection_name=..., query=vector, limit=top_k, query_filter=..., with_payload=True)` → `ScoredPoint`; **normalize score `(s+1)/2`** to [0,1] (Qdrant COSINE returns [-1,1]).
  - `set_payload`, `create_payload_index(field_schema=PayloadSchemaType.KEYWORD)` for `doc_id`/`section`/`status`.
  - Canonical `Filter` DSL (must/must_not/should + `FieldCondition`/`MatchValue`/`Range`) transpiled to Qdrant `models.Filter`.

**Tests** (edge-cases §6, testcontainers `QdrantContainer("qdrant/qdrant:v1.16.2").get_async_client()`): 6.1 auto-create, 6.2 dim mismatch, 6.3 empty batch no-op, 6.4 delete-missing no-op, 6.5 concurrent upsert same id, 6.6 huge batch chunking, 6.7 connection drop retry, 6.8 score normalization [0,1], 6.9 filter translation, 6.10 collection metadata gate.

**Verify:** contract + edge-case tests (testcontainers); idempotent upsert; collection metadata gates model/dim.

---

### Task M10: Incremental indexing

**Files:** `src/open_rag/indexing/{state,diff,incremental}.py`, `tests/integration/test_incremental.py`, `tests/integration/test_state_store.py`

**Interfaces:**
- Consumes `StateStore` ABC (M3), `Embedder`+`VectorStore` (M8/M9), `core.ids`. Produces:
  - `StateStore` ABC + `SQLiteStateStore` (WAL, file lock, transactions, janitor). Tables: `documents(...)`, `chunks(...)`, `embeddings(model_version, content_hash, vector BLOB, PRIMARY KEY(...))`. Saga statuses `in_progress→committed→failed`.
  - `diff_chunk_sets(old, new) -> Diff(added, removed, changed, unchanged)` keyed on `pos_key`, comparing `content_hash`.
  - `IncrementalIndexer.sync(source, manifest)` — enumerate → stat hint → content_hash gate → classify (added/modified/unchanged/moved/deleted) → embed+upsert only changed → manifest commit (saga) → janitor reconcile (`scoped_full`: delete orphans, backfill missing, flag stale `in_progress`). **Refuse empty incoming list; guard large deletions; abort on source error (delete nothing).**

**Tests** (edge-cases §7 — **the defining tests**): 7.1 re-ingest unchanged → `num_unchanged==N`, **zero embed calls, zero vector writes**; 7.2 modified fewer chunks (orphan removal); 7.3 modified more chunks; 7.4 deleted doc; 7.5 moved doc (zero embedding); 7.6 refcount two paths; 7.7 mtime-only no-op; 7.8 concurrent same doc; 7.9 permission error aborts (deletes nothing); 7.10 janitor reconcile; 7.11 backfill after loss; 7.12 crash recovery (saga); 7.13 refuse empty wipe.

**Verify (exit gate 1D):** the defining no-op test passes; modified/deleted/moved diffs exact; crash → reconcilable.

---

# Phase 1E — Orchestration, delivery & operability

**Exit gate 1E (= Phase 1 done):** `docker compose up` → healthy app + Qdrant; upload → ingest →
re-trigger = no-op, observable in Logfire, all under test.

---

### Task M11: Pipeline orchestrator + JobRunner

**Files:** `src/open_rag/pipeline/{pipeline,jobs}.py`, `tests/integration/test_pipeline.py`

**Interfaces:** Consumes all stages + indexer. Produces `Pipeline.run(run_id) -> RunReport` (async, per-stage Logfire spans/metrics, per-doc continue/abort), `BackgroundJobRunner` (FastAPI `BackgroundTasks` behind `JobRunner` ABC).

**Tests** (edge-cases §9): 9.1 per-doc continue, 9.2 rerun no-op, 9.3 **search returns ingested doc in top-k** (smoke — `vector_store.query` after ingest, no LLM), 9.4 `RunReport` counts.

**Verify:** end-to-end integration test passes; `RunReport` correct; Logfire spans present.

---

### Task M12: API (FastAPI)

**Files:** `src/open_rag/api/{main,routes}.py`, `tests/integration/test_api.py`

**Interfaces:** Produces endpoints (§11 of `docs/implementation-plan.md`): `POST /api/v1/jobs`, `GET /api/v1/jobs/{id}`, `POST /api/v1/upload` (streaming), `GET /api/v1/config`, `GET /api/v1/plugins`, `GET /health`.

**Tests** (edge-cases §10): 10.1 large upload streaming, 10.2 upload idempotent, 10.3 job status lifecycle, 10.4 invalid request 4xx.

**Verify:** endpoint tests pass; upload idempotent; job status correct.

---

### Task M13: Dashboard (Jinja2 + HTMX)

**Files:** `src/open_rag/dashboard/{routes.py,templates/*}`

**Interfaces:** Produces pages: jobs, upload, config, plugins, chunks, logs; HTMX fragment pattern for live job status.

**Verify:** pages render; live job status updates via HTMX; manual smoke test.

---

### Task M14: Observability hardening

**Files:** `src/open_rag/observability/logfire.py` (expand), tests for offline + low-cardinality.

**Interfaces:** Logfire spans/metrics wired at every stage; `logfire.instrument_pydantic()`; local console exporter for tests; optional `/metrics`.

**Tests** (edge-cases §11): 11.1 tests offline (no network sink — `send_to_logfire=False`), 11.2 low-cardinality labels (no `doc_id`/`run_id` as metric attributes).

**Verify:** spans/metrics present in a run; tests run offline.

---

### Task M15: Docker deployment hardening

**Files:** `Dockerfile` (multi-stage slim), `docker-compose.yml` (healthchecks), install docs.

**Verify:** `docker compose up` → healthy app + Qdrant; ingest via API succeeds; dashboard works. Update `PROGRESS.md` Phase 1 → done.

---

## Self-review (against the spec / `docs/implementation-plan.md`)

- **Spec coverage:** every Phase-1 section of `docs/implementation-plan.md` (domain models §4,
  interfaces §5, registry §6, config §7, pipeline §8, stages §9, incremental §10, API §11,
  determinism §12, Logfire §13, dashboard §14, testing §15, Docker §16, milestones §17, edge cases
  §18) maps to a milestone above. M5c was added explicitly (HTML/DOCX/TXT) so no parser is silently
  dropped. The M11 search smoke-test was added so the index is provably queryable without a
  retrieval product (keeps Phase 1 ingestion-only).
- **Placeholder scan:** no "TBD"/"TODO"/"implement later". M2–M15 are detailed specs by design
  (stated in the granularity convention), not placeholders — each lists files, interface
  signatures, tests, and verify criteria. Bite-sized TDD steps are written for M1 (next to execute)
  and are expanded per-milestone at execution time.
- **Type consistency:** `chunk_id`/`pos_key`/`content_hash` shapes are identical across M2 (ids.py),
  M7 (BaseChunker), M9 (payload), M10 (diff). `ScoredDoc.score` is [0,1] everywhere (M9 normalizes
  Qdrant's [-1,1]). `model_version` format `"{provider}:{model}"` is consistent across M8/M9/M10.
- **Research corrections applied:** Qdrant `query_points` (not removed `search`), COSINE [-1,1] →
  normalize `(s+1)/2`, `PointStruct`/`ScalarQuantization`/`always_ram`/`ScalarType.INT8`, Ollama
  `AsyncClient.embed` with `options={"seed":...}` + `truncate`, testcontainers pin `v1.16.2` +
  `get_async_client()`, charset-normalizer over chardet, trafilatura ≥2.0 (Apache-2.0).

## Execution handoff

Plan complete and saved to `docs/phase-1/plan.md`. Two execution options when you greenlight:

1. **Subagent-Driven (recommended)** — I dispatch a fresh subagent per milestone, review between
   milestones, fast iteration. REQUIRED SUB-SKILL: `superpowers:subagent-driven-development`.
2. **Inline Execution** — execute milestones in this session with checkpoints. REQUIRED SUB-SKILL:
   `superpowers:executing-plans`.

Phase 1 does **not** start until you explicitly greenlight (per CLAUDE.md: research → edge cases →
plan → approval → implement). M1 is the first milestone.