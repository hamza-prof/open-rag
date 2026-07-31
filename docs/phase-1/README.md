# Phase 1 — Production Ingestion Platform

This directory holds **everything specific to Phase 1**: the detailed implementation plan, the
phase-wise progress tracker, and the edge-case/test registry. It is the single source of truth for
*what Phase 1 is, how it's being built, and where it stands*.

## Contents

| File | Purpose |
|---|---|
| `plan.md` | The detailed Phase 1 implementation plan — phases 1A–1E, milestones M1–M15, per-milestone files / interface signatures / tests / verify criteria, plus bite-sized TDD steps for the first milestone (M1). |
| `progress.md` | **Phase-wise progress tracker.** Per-milestone status, what's done, issues faced in Phase 1, bugs + fixes, decisions, blockers. Detailed-oriented. |
| `edge-cases.md` | Consolidated Phase 1 edge-case catalog mapped to the milestone + interface that must test it. The test registry — every edge case has an owning test. |

## Two-level progress tracking

Progress is tracked at **two levels**, on purpose:

- **Project-wise** → repo-root `PROGRESS.md`. The cross-phase log: which phases are done, the
  running decision log, and bugs/fixes that matter across the whole project. Read this to know
  *where the project is*.
- **Phase-wise** → `docs/phase-N/progress.md` (this directory for Phase 1). The within-phase detail:
  per-milestone status, the specific issues faced *in this phase*, blockers, and what's left.
  Read this to know *where this phase is*.

Rule of thumb: when a milestone completes or a phase-specific issue is found, update **both** —
`docs/phase-1/progress.md` gets the detail, `PROGRESS.md` gets the one-line summary + any decision.

## Relationship to other docs

- `docs/implementation-plan.md` — the full Phase 1 build plan (all 21 sections: domain models,
  interfaces, incremental indexing, determinism, etc.). `docs/phase-1/plan.md` is the *execution-ready*
  view derived from it (milestone-by-milestone, TDD steps). When they disagree,
  `docs/implementation-plan.md` is the architecture-of-record and `docs/phase-1/plan.md` is updated to
  match.
- `docs/architecture-diagram.md` — the diagrams.
- `docs/phase-wise-implementation-plans.md` — the 5-phase roadmap (Phase 1–5).

## Status

Phase 1 is **not started**. All milestones pending. See `progress.md`.