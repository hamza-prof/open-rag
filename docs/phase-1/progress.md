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

- **Phase 1 overall:** in progress (M1 done)
- **Phase 1A — Foundation & skeleton:** in progress (exit gate: `Fake*` impls pass every contract suite; empty pipeline assembles from config) — M1 done, M2–M3 remain
- **Phase 1B — Sources & parsing:** not started (exit gate: any source doc parses through any parser; permission errors raise)
- **Phase 1C — Chunking & embedding:** not started (exit gate: Ollama + OpenAI pass the *same* Embedder contract suite; swap = zero code changes)
- **Phase 1D — Vector store & incremental indexing:** not started (exit gate: re-ingest unchanged = zero embed calls / zero writes; crash leaves reconcilable state)
- **Phase 1E — Orchestration, delivery & operability:** not started (exit gate: `docker compose up` → upload → ingest → re-trigger = no-op, observable in Logfire)

---

## Milestone status

| ID | Milestone | Phase | Status | Exit gate / verify | Notes |
|---|---|---|---|---|---|
| M1 | Project skeleton | 1A | done | `pytest` empty-green, `ruff`/`mypy` clean, Qdrant healthy in compose | All gate items met 2026-07-31; see Implementation log |
| M2 | Core domain models | 1A | not started | unit tests pass; `mypy` clean | |
| M3 | Interfaces, registry, config, contract suites | 1A | not started | `Fake*` per interface passes contract suite; config rejects unknown `type`; env override works | |
| M4 | DocumentSource: local folder + upload | 1B | not started | contract + edge-case tests pass | |
| M5a | Parser: Markdown | 1B | not started | contract + edge-case tests; deterministic | First parser (Decision B) |
| M5b | Parser: PDF (Docling, A1) | 1B | not started | contract + edge-case tests; deterministic; <150MB peak | Decision A = A1 |
| M5c | Parsers: HTML, DOCX, TXT | 1B | not started | each passes Parser contract suite + format edge cases | |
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

(none yet)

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

- [ ] **1A exit gate:** `Fake*` impls pass every interface contract suite; empty pipeline assembles from config and runs with no real providers.
- [ ] **1B exit gate:** source doc parses through any format parser to a populated `ParsedDocument`; all parsers pass shared `Parser` contract suite; permission errors raise, not truncate.
- [ ] **1C exit gate:** any chunker → stable-ID chunks; Ollama + OpenAI pass identical `Embedder` contract suite; swapping `embedder.type` = zero pipeline code changes (demonstrated by test).
- [ ] **1D exit gate:** end-to-end ingest into Qdrant via indexer; second run unchanged = proven no-op (zero embed, zero writes); modified/deleted/moved diffs exact; crash → reconcilable `in_progress`, not corruption.
- [ ] **1E exit gate:** `docker compose up` → healthy app + Qdrant; upload → ingest → re-trigger = no-op, observable in Logfire, all under test.