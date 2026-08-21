# PROJECT-STRUCTURE.md

Directory and file layout of the OpenRAG Ingestion Platform. Update as the structure evolves.

## Planned layout

```
open-rag/
├─ CLAUDE.md                     # operating contract for Claude Code
├─ ARCHITECTURE.md               # complete architecture / design
├─ PROJECT-STRUCTURE.md          # this file
├─ PROGRESS.md                   # implementation + bug/fix log
├─ STUDY.md                      # learning notes (new tools/topics)
├─ README.md                     # project intro, quickstart
├─ pyproject.toml                # deps, tool config (ruff, mypy, pytest)
├─ docker-compose.yml            # app + qdrant + backing services
├─ Dockerfile
├─ .gitignore
├─ docs/
│  ├─ implementation-plan.md
│  ├─ architecture-diagram.md
│  ├─ phase-wise-implementation-plans.md
│  └─ phase-1/                    # Phase 1 working directory (mirror for each phase)
│     ├─ README.md                # index: contents + dual progress-tracking convention
│     ├─ plan.md                  # execution-ready Phase 1 plan (milestones M1–M15, TDD steps)
│     ├─ progress.md              # phase-wise tracker: per-milestone status, issues, blockers
│     └─ edge-cases.md            # Phase 1 edge-case/test registry (every edge → owning test)
├─ src/
│  └─ open_rag/
│     ├─ __init__.py
│     ├─ config/                 # Pydantic settings, pipeline config models
│     ├─ core/                   # domain models: Document, Chunk, Metadata, Vector
│     ├─ interfaces/             # abstract base classes (Parser, Chunker, Embedder,
│     │                          #   VectorStore, MetadataExtractor, DocumentSource)
│     ├─ pipeline/               # orchestrator that assembles stages from config
│     ├─ sources/                # DocumentSource plugins + shared _fs walker + SourceError
│     │  ├─ _errors.py           # SourceError — typed enumeration/read-failure surface
│     │  ├─ _fs.py               # shared internal walker (lazy scan, SHA-256, DocumentRef build)
│     │  ├─ local.py             # LocalFolderSource — local directory tree
│     │  └─ upload.py            # UploadSource — uploads directory (M12 API writes here)
│     ├─ parsers/                # Parser plugins: pdf, docx, markdown, html, txt
│     │  └─ markdown.py          # MarkdownParser — markdown-it-py → ParsedDocument (M5a, Decision B)
│     ├─ metadata/               # MetadataExtractor plugins
│     ├─ chunkers/                # Chunker plugins: fixed, recursive, semantic, section
│     ├─ embedders/               # Embedder plugins: openai, ollama, ...
│     ├─ stores/                  # VectorStore plugins: qdrant, ...
│     ├─ indexing/                # incremental indexing / diff logic
│     ├─ api/                    # FastAPI app + routes
│     ├─ dashboard/               # web UI
│     └─ observability/          # structured logging, metrics
└─ tests/
   ├─ conftest.py                # root session fixture (offline logfire for all tests)
   ├─ unit/                      # per-module unit tests
   │  ├─ sources/                # source edge-case + helper + registry-wiring tests (M4)
   │  └─ parsers/                # parser edge-case + registry-wiring tests (M5a)
   ├─ integration/               # pipeline + external-service integration tests
   │  └─ test_upload_source.py   # UploadSource over a live filesystem upload dir (M4)
   └─ contracts/                 # per-interface contract test suites every plugin must pass
      └─ test_{local,upload}_source_contract.py  # real-source SourceContract subclasses (M4)
```

## Notes

- `tests/contracts/` holds the shared contract suites referenced in CLAUDE.md: each plugin
  implementation is verified against its interface's contract suite, not just its own ad-hoc tests.
- Plugin packages (parsers, embedders, stores, etc.) register themselves with the central registry;
  see ARCHITECTURE.md "Plugin registry".
- **Phase directories** (`docs/phase-1/`, `docs/phase-2/`, …) hold each phase's execution-ready `plan.md`,
  phase-wise `progress.md`, and `edge-cases.md` test registry. Project-wise progress stays in
  repo-root `PROGRESS.md`; see CLAUDE.md "Phase-wise progress tracking".
- This file is a plan; it is updated to match reality as code is added.