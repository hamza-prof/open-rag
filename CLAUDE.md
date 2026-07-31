# CLAUDE.md

This file gives guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project: OpenRAG Ingestion Platform

A production-grade, open-source **RAG ingestion** framework — the part of a RAG system that turns raw
documents into searchable vector indexes. The focus is the ingestion lifecycle (parsing, metadata,
chunking, embedding, vector storage, incremental indexing), deliberately *not* retrieval/chat.
This is Phase 1 of a multi-phase roadmap; deterministic and reproducible pipelines come first,
AI agents arrive only in Phase 3. See `ARCHITECTURE.md` for the full design and
`docs/phase-wise-implementation-plans.md` for the roadmap.

**Tech stack (defaults — confirm before deviating):** Python 3.11+, FastAPI (API + dashboard),
pytest, Docker/Docker Compose, Pydantic (config), Pydantic-settings / pydantic-settings. Vector DB
default: Qdrant. Embedding default: **Ollama** (via the Ollama API — user has an Ollama Pro plan; this is
the primary provider for testing and local dev), interface generic so OpenAI/others can be added.
Observability/logging: **Pydantic Logfire**. Parser default: one parser implemented well (start with PDF
or Markdown), interface generic.

## Workflow you MUST follow — research before implementation

**Never jump straight to implementation.** For any non-trivial task, follow this loop in order:

1. **Research** — read relevant existing code, the relevant interface definitions, google search (if required) and `ARCHITECTURE.md`.
   Understand how the requested change fits the plugin model before writing anything.
2. **Consider edge cases** — explicitly enumerate edge cases (empty files, malformed input, huge files,
   binary blobs, deleted/modified docs, concurrent ingestion, partial failures, retries, Unicode,
   non-UTF-8 encodings, network failures, empty chunks, overlapping chunks, id collisions, etc.).
   Write them down in the plan.
3. **Plan** — produce a step-by-step plan (use `superpowers:writing-plans`). Break the feature into
   small, independently verifiable tasks. Reference the interfaces the work will touch.
4. **Get approval** — present the plan and wait for explicit approval before implementing.
   Do not start coding while planning is still open.
5. **Implement** — only after approval, using `superpowers:executing-plans` and TDD
   (`superpowers:test-driven-development`).

If you are about to do creative/design work (new feature, new component, new behavior), invoke
`superpowers:brainstorming` **first**, before the research step above. Bugs/unexpected behavior →
`superpowers:systematic-debugging` first, before proposing a fix.

## The completion loop — do not stop early

You are not done when the code "works on the happy path." You stop only when **all** of these hold:

- Every unit + integration test passes (`pytest`).
- Edge cases enumerated in the plan have explicit tests covering them.
- New code is covered by tests written **first** (TDD), not retrofitted.
- Type checking / linting is clean (the command below exits 0).
- No `TODO`/`FIXME`/`skip`/`xfail` left in what you touched unless explicitly agreed.
- You have run the relevant verification step (`superpowers:verification-before-completion`).
- `PROGRESS.md` (project-wise) **and the current phase's `docs/phase-N/progress.md`** are updated with
  what was implemented, bugs found, and fixes applied. See "Phase-wise progress tracking" below.

Keep iterating — run tests, fix failures, add the edge-case test you missed, repeat — until the loop
closes. Do not hand back partial work. If something is genuinely blocked, say so plainly rather than
declaring success.

## Testing standards

- **Write as many tests as you can, including edge cases.** Tests are not optional and not "extra."
- Use TDD: write the failing test, make it pass, refactor. `superpowers:test-driven-development`.
- Every public interface (Parser, Chunker, Embedder, VectorStore, MetadataExtractor) must have a
  contract test suite that every plugin implementation must pass. Plugin correctness is verified
  against the shared interface contract, not per-implementation ad-hoc tests.
- Test edge cases explicitly: empty input, single-element, boundary sizes, malformed/missing data,
  idempotency, re-ingestion of unchanged docs (must be a no-op), concurrent runs.
- Run a single test file: `pytest tests/path/to/test_file.py -v`
- Run a single test: `pytest tests/path/to/test_file.py::test_name -v`
- Run with coverage: `pytest --cov=src/open_rag --cov-report=term-missing`

## Skills you must use

This project is skills-driven. Invoke the relevant skill **before** the corresponding action:

| Situation | Skill |
|---|---|
| Any creative/design work (new feature/component) | `superpowers:brainstorming` |
| Writing an implementation plan | `superpowers:writing-plans` |
| Executing an approved plan | `superpowers:executing-plans` |
| Writing tests / TDD | `superpowers:test-driven-development` |
| Any bug, test failure, unexpected behavior | `superpowers:systematic-debugging` |
| Before declaring done | `superpowers:verification-before-completion` |
| Requesting / receiving code review | `superpowers:requesting-code-review`, `superpowers:receiving-code-review` |
| Parallelizing independent work | `superpowers:dispatching-parallel-agents` |
| Working in isolation | `superpowers:using-git-worktrees` |

**Andrej Karpathy skill:** The `andrej-karpathy` skill (Karpathy's four rules: Think Before Coding,
Simplicity First, Surgical Changes, Goal-Driven Execution) is a required working style. It is
installed at `~/.claude/skills/andrej-karpathy/SKILL.md` and composes with — does not replace — the
Superpowers skill set. Invoke it before and during any coding task. Apply its principles: state
assumptions explicitly, write the minimum code that solves the problem, touch only what the request
requires, and transform every task into verifiable success criteria ("fix the bug" → "write a test
that reproduces it, then make it pass").

## Architecture principles — the plugin model is the contract

Everything is built on **interfaces, not concrete implementations.** New providers must be addable by
configuration alone, with zero edits to existing code. Core interfaces:

- `Parser` → `{PDF, DOCX, Markdown, HTML, TXT, ...}`
- `Chunker` → `{Fixed, Recursive, Semantic, Section-based, ...}`
- `Embedder` → `{OpenAI, Voyage, Jina, Cohere, BGE, Nomic, Ollama, ...}`
- `VectorStore` → `{Qdrant, Pinecone, Weaviate, Milvus, pgvector, Chroma, ES, ...}`
- `MetadataExtractor` → filename, doc_id, page, section, headings, timestamps, source, tags
- `DocumentSource` → `{Local folder, Upload API, ... (S3/GDrive/Notion/Confluence/GitHub later)}`

Rules:
- **SOLID where practical.** Each interface has one responsibility; depend on abstractions.
- Plugins register via a registry/entry-point mechanism; the pipeline is assembled from config.
- The pipeline is **deterministic and reproducible** in Phase 1 — no AI decision-making.
- **Incremental indexing is a first-class feature**, not an afterthought: detect added/modified/deleted
  docs, update only affected chunks, remove obsolete vectors. Re-ingesting unchanged docs is a no-op
  (test this explicitly).
- Cloud connectors must be addable later without refactoring — design `DocumentSource` for that now.
- Every stage emits **structured logs**; metrics are collected for monitoring (see `ARCHITECTURE.md`).
- Config-driven: parser/chunker/embedder/vectorstore choices come from config, not from code imports.

## Coding standards

Readable, maintainable, modular, testable, **fully type-hinted**, documented. Clean architecture.
Avoid unnecessary abstractions but design for extensibility. Match the style of surrounding code.

## Commands

Once code exists, these are the standard commands (all run from repo root):

```bash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Lint + type check (must be clean before done)
ruff check .
ruff format --check .
mypy src/open_rag

# Tests
pytest                      # all tests
pytest tests/unit/           # unit only
pytest tests/integration/    # integration only (needs docker services up)
pytest tests/path/to/test_file.py::test_name -v   # single test

# Run services / dashboard
docker compose up -d         # qdrant + any backing services
uvicorn open_rag.api.main:app --reload   # API + dashboard
```

If any of these commands do not yet exist (greenfield), the first implementation task is to make them
exist — do not invent results.

## Phase-wise progress tracking

Progress is tracked at **two levels**, on purpose:

- **Project-wise** — repo-root `PROGRESS.md`: cross-phase status, the running decision log, and
  bugs/fixes that matter across the whole project. Read it to know *where the project is*.
- **Phase-wise** — `docs/phase-N/progress.md` inside each phase's directory: per-milestone status, the
  specific issues faced *in that phase*, blockers, and what's left. Detailed-oriented. Read it to
  know *where this phase is*.

Each phase has its own directory (`docs/phase-1/`, `docs/phase-2/`, …) containing:

- `plan.md` — the execution-ready, milestone-by-milestone plan for that phase (with bite-sized TDD
  steps for the next milestone to execute).
- `progress.md` — the phase-wise tracker (per-milestone status, issues faced in the phase,
  blockers, exit-gate checklist).
- `edge-cases.md` — that phase's edge-case/test registry: every edge case mapped to the milestone
  + interface + test that owns it. An edge case with no owning test is a plan gap.

**When a milestone completes or a phase-specific issue is found, update BOTH** — the phase's
`progress.md` gets the detail, root `PROGRESS.md` gets the one-line summary + any decision. Keep
`docs/phase-N/edge-cases.md` test statuses current as tests move `planned → test-written → passing`.

Current phase: **Phase 1** — see `docs/phase-1/` (start at `docs/phase-1/README.md`).

## Repo map (see PROJECT-STRUCTURE.md for detail, PROGRESS.md for status)

- `CLAUDE.md` — this file, the operating contract.
- `ARCHITECTURE.md` — complete architecture: interfaces, pipeline, data flow, plugin registry.
- `PROJECT-STRUCTURE.md` — directory/file layout (keep updated as structure evolves).
- `PROGRESS.md` — project-wise progress: what's implemented, bugs found + fixes, decisions log.
- `STUDY.md` — new tools/topics encountered, so the human learns alongside the build.
- `docs/implementation-plan.md` — detailed, research-backed Phase 1 build plan (milestones, edge
  cases, interface contracts, verification). **Read this before implementing any milestone.**
- `docs/architecture-diagram.md` — Mermaid + ASCII architecture diagrams (topology, pipeline,
  registry, incremental indexing, crash recovery, layering, request flow).
- `docs/phase-wise-implementation-plans.md` — long-term roadmap (Phases 1–5).
- `docs/phase-1/` — Phase 1 working directory: `README.md` (index), `plan.md` (execution-ready
  Phase 1 plan, milestone-by-milestone), `progress.md` (phase-wise tracker), `edge-cases.md`
  (Phase 1 edge-case/test registry). Mirror this layout for each phase (`docs/phase-2/`, …) as
  work begins.

## Updating these docs

- When you implement a feature or fix a bug: update `PROGRESS.md` in the same change.
- When architecture/structure changes: update `ARCHITECTURE.md` / `PROJECT-STRUCTURE.md`.
- When you learn a new tool/concept: add it to `STUDY.md`.
- Keep `docs/phase-wise-implementation-plans.md` current with phase status.
- When a milestone completes or a phase-specific issue appears: update the phase's
  `docs/phase-N/progress.md` (the detail) **and** root `PROGRESS.md` (the one-line summary + any
  decision). Keep `docs/phase-N/edge-cases.md` test statuses current as tests move
  `planned → test-written → passing`. When a phase's `plan.md` and `docs/implementation-plan.md`
  disagree, `docs/implementation-plan.md` is the architecture-of-record; update
  `docs/phase-N/plan.md` to match.