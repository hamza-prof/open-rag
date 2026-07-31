# Phase-Wise Implementation Plans

The long-term roadmap for OpenRAG. Phase 1 is the current focus; later phases are gated on the
previous being stable. Update each phase's status in `PROGRESS.md` as work lands.

> **How to read this:** every phase has a **Goal**, the **new interfaces/components** it
> introduces, its **scope**, explicit **edge cases**, and an **exit gate** (the phase is not done
> until the gate passes). Phases are strictly sequential — a phase does not start until its
> predecessor's exit gate is met. See `docs/implementation-plan.md` for Phase 1's milestone-level
> detail (1A–1E).

## Where the retrieval playground + evaluation live, and why

The retrieval playground (interactive query → search → LLM answer with citations) and the
evaluation pipeline both belong in **Phase 2**, not Phase 1. Reasoning:

- Phase 1's contract (see `CLAUDE.md`) is **ingestion only, deliberately not retrieval/chat.** The
  pipeline is deterministic and contains no generation. Holding that line keeps Phase 1 small,
  testable, and free of LLM nondeterminism.
- The playground needs an **LLM `Generator`** — a new interface that does not exist in Phase 1
  (Phase 1 has no generation). Introducing it in Phase 1 would break the ingestion-only contract.
- The playground and the evaluation framework are **natural companions**: the playground is the
  *manual* evaluation surface, the eval pipeline is the *automated* one. Building them together in
  Phase 2 lets the playground double as a tool for inspecting eval failures.

To keep Phase 1 honest while still *proving the index is queryable*, Phase 1E's end-to-end
integration test asserts that `VectorStore.search` returns an ingested doc in top-k — that uses
an interface method Phase 1 already defines (`search`), with **no LLM and no playground UI**. The
real playground arrives in Phase 2.

---

## Phase 1 — Production Ingestion Platform (current)

Transform raw documents into searchable vector indexes. Deterministic, reproducible, no AI
decision-making, no generation.

Scope:
- Document sources: local folder, upload API (cloud connectors designed-for, added in Phase 4).
- Parsing layer: Markdown first (M5a), then PDF via Docling (M5b, Decision A = A1), then
  HTML/DOCX/TXT (M5c); interface generic.
- Metadata extraction: filename, doc_id, page, section, headings, timestamps, source, tags.
- Chunking: recursive (default), fixed, section; semantic deferred. Common interface.
- Embedding layer: Ollama API primary (Decision: user Pro plan), OpenAI second to prove the
  interface is provider-agnostic; interface generic.
- Vector DB: Qdrant; interface generic.
- Incremental indexing: detect modified/deleted/added docs, update only affected chunks, remove
  obsolete vectors; crash-safe saga; re-ingest unchanged = no-op.
- Dashboard, Logfire observability, Docker deployment.

Interfaces introduced: `DocumentSource`, `Parser`, `MetadataExtractor`, `Chunker`, `Embedder`,
`VectorStore`, `StateStore`, `JobRunner`. Determinism contract per Decision C.

Milestone-level detail (1A–1E, M1–M15): see `docs/implementation-plan.md`.

Exit gate: see Phase 1E exit gate in `docs/implementation-plan.md` §17.

---

## Phase 2 — Evaluation Framework + Retrieval Playground

Gated on Phase 1's exit gate. Goal: **measure** ingestion/retrieval quality automatically and
**interactively verify** it by hand, so config changes (swapping chunker/embedder/parser) can be
judged by evidence, not vibes.

### New interfaces
- **`Generator` (LLM)** — `chat(messages) -> str` / `generate(prompt) -> str`, plugin pattern
  identical to `Embedder`: config-driven `type`, registered in `PluginRegistry`, contract suite.
  **Ollama first** (`type: ollama`, chat API) — consistent with the Phase 1 embedder choice and
  the user's Pro plan; OpenAI/Anthropic/others configurable with zero pipeline changes. Used by
  the playground (answer generation) and the eval pipeline (LLM-as-judge). No `Generator` exists
  in Phase 1.
- **`Evaluator`** — scores a configured pipeline against a golden dataset; plugin per metric
  family (retrieval metrics, generation metrics).

### Scope

**A. Evaluation pipeline (automated)**
- **Golden dataset:** `(query, relevant_doc_ids | relevant_chunk_ids, optional reference_answer)`,
  stored as versioned JSONL. A small CLI to build/curate/import; refresh quarterly to fight
  ground-truth drift.
- **Retrieval metrics (no LLM):** recall@k, precision@k, MRR, NDCG@k, hit rate, context recall —
  computed by querying the existing `VectorStore.search`. These directly answer "did the ingest
  pipeline make the right things retrievable?"
- **Generation metrics (LLM-as-judge via `Generator`):** faithfulness, answer relevancy, context
  precision (RAGAS-style). **Judge model must be a different family from the generator** to avoid
  same-provider forgiveness (a known blind spot).
- **Eval runner:** batch-score the golden set against a fully-configured pipeline
  (embedder+chunker+store+generator), emit a report with **per-metric, p95, and per-query-class
  breakdowns** — never a single average (a 90% average can hide a 60% on the class that matters).
- **Framework layering (research-backed, not pick-one):** [RAGAS](https://callsphere.ai/blog/rag-evaluation-frameworks-2026-ragas-trulens-deepeval)
  for fast dev iteration (batch metrics, experiment comparison); [DeepEval](https://aitestingguide.com/deepeval-vs-ragas/)
  as a **pytest-native CI gate** that fails builds on regression; optional TruLens-style sampled
  online eval arrives in Phase 4. Layered: dev → CI gate → prod.
- **A/B config comparison:** run the same golden set across two configs (e.g. two chunkers or two
  embedders) and diff metrics — this is the concrete tool for the "does swapping the embedder hurt
  retrieval quality?" question (interface conformance ≠ quality, per Decision C discussion).

**B. Retrieval playground (interactive)**
- Extends the Phase 1 Jinja2+HTMX dashboard: query box → embed query (reuse `Embedder`) →
  `VectorStore.search` top-k → optional `Generator` answer with **citations + per-chunk scores**
  → side-by-side chunk inspection. Configurable `Generator` provider (Ollama default).
- Used to manually sanity-check chunking/embedding/parser changes against real queries — the
  human complement to the automated eval.
- No new retrieval algorithms in Phase 2 (hybrid/rerank/GraphRAG are Phase 5); the playground only
  exercises what Phase 1 built plus the new `Generator`.

### Edge cases
Empty golden set → skip + warn (don't score zeros); query with zero matches; judge returns
non-JSON (retry with stricter prompt, then fallback to a deterministic scorer); metric NaN
(RAGAS brittleness with non-OpenAI judges — detect and report, don't silently average in);
stale golden set (warn on age); LLM-as-judge cost (token accounting, sample large sets); playground
query against an empty/uninitialized collection.

### Exit gate
A golden dataset scores the Phase 1 pipeline end-to-end; the DeepEval CI gate fails on a
deliberate regression (e.g. worsened chunking); the playground returns grounded answers with
citations drawn from the Phase 1 index; an A/B run comparing two embedders produces a metric
diff. All new code under the `Generator`/`Evaluator` contract suites + TDD.

---

## Phase 3 — Agentic Ingestion

Gated on Phases 1–2. Goal: **agents make real decisions** — but they solve decision problems;
they do **not** replace the deterministic pipeline, which remains the default and the fallback.

### New interfaces
- **`DecisionPolicy` / `Agent`** — pluggable, config-driven; every agent decision is **logged and
  human-overridable** (the deterministic default is one config switch away).

### Scope
- **Per-file routing:** parser/OCR selection (scanned PDF → OCR; digital → Docling; image-heavy
  → VLM), chunking-strategy selection per doc (section vs recursive vs semantic based on detected
  structure).
- **Embedding-model routing** per collection (which model fits this corpus?).
- **Failure handling:** classify parse failures, retry with a different strategy, escalate.
- **Metadata enrichment:** LLM-extracted tags/summaries beyond what the deterministic extractor
  produces.

### Edge cases
Agent picks a worse path than the deterministic default (must not silently degrade — compare
against Phase 2 eval baseline); agent loop runaway (budget/step caps); agent unavailable at
runtime (fall back to deterministic, never block ingestion); conflicting decisions across runs
(deterministic given same input + same agent version).

### Exit gate
An agent-routed run matches or beats the deterministic baseline on the Phase 2 golden set; every
agent decision is observable in Logfire and overridable per-doc; the deterministic pipeline still
runs unchanged when agents are disabled.

---

## Phase 4 — Enterprise Features

Gated on Phases 1–3. Goal: make OpenRAG safe to run for multiple tenants at scale, with cloud
sources and full operational controls.

### Scope
- **Multi-tenancy + RBAC:** per-tenant Qdrant collections/namespaces, per-tenant `StateStore`
  partitions, API keys, role-based permissions, tenant isolation enforced by contract tests.
- **Auth:** SSO/OIDC, API-key management, secret management (vault integration; no secrets in
  serialized config — already a Phase 1 constraint, hardened here).
- **Cloud `DocumentSource` connectors** (interfaces designed in Phase 1, now implemented): S3,
  GDrive, Notion, Confluence, GitHub.
- **Operational controls:** audit logs, cost tracking (tokens/latency per run/tenant), API
  gateway + rate limits, guardrails, security validation (prompt-injection defense on the
  playground, PII redaction), sampled online eval (TruLens-style) alongside Logfire.
- **Scale:** swap `BackgroundJobRunner` → Huey/RQ/Celery workers; sharded state; Qdrant cluster.

### Edge cases
Cross-tenant data leakage (isolation contract tests); a tenant's source auth expires mid-ingest
(abort that tenant, never others); cloud connector partial failure (resume, don't re-ingest);
secret rotation without downtime.

### Exit gate
A multi-tenant deploy with two isolated tenants (leakage proven impossible by test); an S3
connector ingests a corpus end-to-end with incremental indexing intact; audit trail queryable;
cost report per tenant.

---

## Phase 5 — Complete Agentic RAG Platform (retrieval + generation product)

Gated on Phases 1–4. Goal: retrieval + generation becomes a **product**, not just a test
playground. This is where OpenRAG stops being ingestion-only.

### New interfaces
- **`Retriever`** (hybrid), **`Reranker`**, **`Generator`** (already in P2, now product-grade),
  **`Tuner`** (auto-pipeline-tuning).

### Scope
- **Advanced retrieval:** hybrid search (BM25 + dense with reciprocal rank fusion),
  parent-document retrieval, context compression, multi-query, HyDE, cross-encoder reranking,
  GraphRAG for multi-hop.
- **Generation product:** streaming chat with citations, conversation memory, multi-agent
  orchestration.
- **Automatic pipeline tuning:** auto-select chunker/embedder/reranker per query or corpus, using
  the **Phase 2 eval framework as the reward signal** (the eval pipeline built earlier becomes
  the optimizer's objective).
- **Production serving:** query API, result caching, load balancing, SLOs.

### Edge cases
Tuning overfits the golden set (hold out a set); reranker latency budget exceeded (fall back to
unranked); streaming partial-failure mid-answer; multi-hop retrieval cycles (depth cap).

### Exit gate
An end-to-end RAG chat product returns grounded, cited answers; it is evaluated against the
Phase 2 golden set plus a new generation golden set; auto-tuning measurably improves metrics over a
fixed baseline without overfitting (proven on the hold-out set).

---

## Cross-phase interface additions (when each capability arrives)

| Interface | Phase | Purpose |
|---|---|---|
| `DocumentSource`, `Parser`, `MetadataExtractor`, `Chunker`, `Embedder`, `VectorStore`, `StateStore`, `JobRunner` | 1 | ingestion |
| `Generator` (LLM), `Evaluator` | 2 | playground answers + LLM-as-judge eval |
| `DecisionPolicy` / `Agent` | 3 | agentic routing decisions |
| Cloud `DocumentSource` impls (S3/GDrive/Notion/Confluence/GitHub), auth/RBAC | 4 | enterprise |
| `Retriever` (hybrid), `Reranker`, `Tuner` | 5 | retrieval product + auto-tuning |

## Gating summary

```
Phase 1 (ingestion, deterministic)
   └─ exit gate: queryable index, re-ingest = no-op, crash-safe
Phase 2 (eval + playground)            ← needs Phase 1 index + search
   └─ exit gate: golden-set scoring + CI regression gate + grounded playground answers
Phase 3 (agentic ingestion)             ← needs Phase 2 eval as the agent's quality signal
   └─ exit gate: agent run ≥ deterministic baseline, overridable, observable
Phase 4 (enterprise)                    ← needs Phase 1 sources/interfaces + Phase 3 stability
   └─ exit gate: multi-tenant isolation + cloud source + audit
Phase 5 (RAG product)                   ← needs Phase 2 eval (reward) + Phase 4 serving
   └─ exit gate: cited chat product + auto-tuning beats baseline without overfit
```