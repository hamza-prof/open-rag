"""Progress events emitted while a pipeline run works (M11, design §5.1).

The indexer emits the per-doc / per-stage events through an optional ``on_event`` callback;
``Pipeline`` adds ``RunStarted`` / ``RunFinished``. Consumers (the CLI printer, the Logfire
recorder, later the dashboard) all read the same stream. Events are observation only — a
subscriber can never change what an ingest does.

Lives under ``indexing`` (the emitter) so ``indexing`` never imports ``pipeline``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "DocDeleted",
    "DocFailed",
    "DocFinished",
    "DocKind",
    "DocStarted",
    "Event",
    "EventSink",
    "JanitorFinished",
    "PlanReady",
    "RunFinished",
    "RunStarted",
    "Stage",
    "StageFinished",
]

DocKind = Literal["added", "modified", "retry", "moved"]
Stage = Literal["parse", "chunk", "metadata", "embed", "upsert", "patch"]


@dataclass(frozen=True, slots=True)
class RunStarted:
    run_id: str


@dataclass(frozen=True, slots=True)
class PlanReady:
    """Classification counts, emitted once the wipe guards pass."""

    added: int
    modified: int
    moved: int
    deleted: int
    unchanged: int
    retried: int


@dataclass(frozen=True, slots=True)
class DocStarted:
    """``index`` is 1-based over the docs that do work (added + modified + retry + moved)."""

    path: str
    index: int
    total: int
    kind: DocKind


@dataclass(frozen=True, slots=True)
class StageFinished:
    """``parse`` includes the source read; ``count`` = items out (chunks / vectors / patched)."""

    path: str
    stage: Stage
    seconds: float
    count: int


@dataclass(frozen=True, slots=True)
class DocFinished:
    path: str
    outcome: Literal["added", "modified", "moved", "unchanged"]
    seconds: float


@dataclass(frozen=True, slots=True)
class DocFailed:
    """``stage`` = the stage that raised, or ``"lock"`` when another runner holds the doc."""

    path: str
    stage: str
    error: str


@dataclass(frozen=True, slots=True)
class DocDeleted:
    path: str
    vectors: int


@dataclass(frozen=True, slots=True)
class JanitorFinished:
    """Only emitted when the janitor pass actually did something."""

    orphans_deleted: int
    backfilled: int
    stale_repaired: int


@dataclass(frozen=True, slots=True)
class RunFinished:
    """``report`` is the ``pipeline.RunReport`` (typed ``object`` here: layering)."""

    run_id: str
    report: object


Event = (
    RunStarted
    | PlanReady
    | DocStarted
    | StageFinished
    | DocFinished
    | DocFailed
    | DocDeleted
    | JanitorFinished
    | RunFinished
)
EventSink = Callable[[Event], None]
