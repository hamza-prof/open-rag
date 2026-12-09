"""In-memory job event broker for Server-Sent Events (SSE) log streaming (M12)."""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from typing import Any

from open_rag.api.schemas import RunReportResponse
from open_rag.indexing.events import (
    DocDeleted,
    DocFailed,
    DocFinished,
    DocStarted,
    Event,
    JanitorFinished,
    PlanReady,
    RunFinished,
    RunStarted,
    StageFinished,
)
from open_rag.pipeline.jobs import Job, JobRunner
from open_rag.pipeline.pipeline import RunReport

__all__ = ["JobEventBroker", "serialize_event"]

_MAX_EVENTS_PER_RUN = 1000
_MAX_TRACKED_RUNS = 200


def serialize_event(job_id: str, event: Event) -> dict[str, Any]:
    """Convert an ``indexing.events.Event`` into a JSON-serializable SSE payload."""
    if isinstance(event, RunStarted):
        return {"type": "run_started", "run_id": job_id}
    if isinstance(event, PlanReady):
        return {
            "type": "plan_ready",
            "run_id": job_id,
            "added": event.added,
            "modified": event.modified,
            "moved": event.moved,
            "deleted": event.deleted,
            "unchanged": event.unchanged,
            "retried": event.retried,
        }
    if isinstance(event, DocStarted):
        return {
            "type": "doc_started",
            "run_id": job_id,
            "path": event.path,
            "index": event.index,
            "total": event.total,
            "kind": event.kind,
        }
    if isinstance(event, StageFinished):
        return {
            "type": "stage_finished",
            "run_id": job_id,
            "path": event.path,
            "stage": event.stage,
            "seconds": round(event.seconds, 6),
            "count": event.count,
        }
    if isinstance(event, DocFinished):
        return {
            "type": "doc_finished",
            "run_id": job_id,
            "path": event.path,
            "outcome": event.outcome,
            "seconds": round(event.seconds, 6),
        }
    if isinstance(event, DocFailed):
        return {
            "type": "doc_failed",
            "run_id": job_id,
            "path": event.path,
            "stage": event.stage,
            "error": event.error,
        }
    if isinstance(event, DocDeleted):
        return {
            "type": "doc_deleted",
            "run_id": job_id,
            "path": event.path,
            "vectors": event.vectors,
        }
    if isinstance(event, JanitorFinished):
        return {
            "type": "janitor_finished",
            "run_id": job_id,
            "orphans_deleted": event.orphans_deleted,
            "backfilled": event.backfilled,
            "stale_repaired": event.stale_repaired,
        }
    if isinstance(event, RunFinished):
        report_data = (
            RunReportResponse.from_report(event.report).model_dump(mode="json")
            if isinstance(event.report, RunReport)
            else None
        )
        return {"type": "run_finished", "run_id": job_id, "report": report_data}
    return {"type": "unknown", "run_id": job_id}  # pragma: no cover


def _format_sse(payload: dict[str, Any]) -> str:
    event_name = str(payload.get("type", "message"))
    data = json.dumps(payload)
    return f"event: {event_name}\ndata: {data}\n\n"


class JobEventBroker:
    """Buffers bounded per-run event history and fans out live events to SSE subscribers."""

    def __init__(
        self,
        *,
        max_events_per_run: int = _MAX_EVENTS_PER_RUN,
        max_tracked_runs: int = _MAX_TRACKED_RUNS,
    ) -> None:
        self._max_events_per_run = max_events_per_run
        self._max_tracked_runs = max_tracked_runs
        self._history: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self._terminated: set[str] = set()
        self._subscribers: list[tuple[str | None, asyncio.Queue[dict[str, Any] | None]]] = []

    def attach(self, runner: JobRunner) -> None:
        """Subscribe to both per-job progress events and terminal job callbacks."""
        runner.subscribe_job_events(self.on_event)
        runner.subscribe_done(self.on_done)

    def _bucket(self, run_id: str) -> deque[dict[str, Any]]:
        bucket = self._history.get(run_id)
        if bucket is None:
            bucket = deque(maxlen=self._max_events_per_run)
            self._history[run_id] = bucket
            self._evict_old_runs()
        return bucket

    def _evict_old_runs(self) -> None:
        if len(self._history) <= self._max_tracked_runs:
            return
        for old_id in list(self._history):
            if len(self._history) <= self._max_tracked_runs:
                break
            if old_id in self._terminated:
                del self._history[old_id]
                self._terminated.discard(old_id)

    def on_event(self, job_id: str, event: Event) -> None:
        payload = serialize_event(job_id, event)
        self._bucket(job_id).append(payload)
        for target_run, queue in self._subscribers:
            if target_run is None or target_run == job_id:
                queue.put_nowait(payload)

    def on_done(self, job: Job) -> None:
        self._terminated.add(job.id)
        err = f"{type(job.error).__name__}: {job.error}" if job.error is not None else None
        terminal: dict[str, Any] = {
            "type": "job_terminated",
            "run_id": job.id,
            "state": job.state,
            "error": err,
        }
        self._bucket(job.id).append(terminal)
        self._evict_old_runs()
        for target_run, queue in self._subscribers:
            if target_run is None or target_run == job.id:
                queue.put_nowait(terminal)
            if target_run == job.id:
                queue.put_nowait(None)

    def has_run(self, run_id: str) -> bool:
        return run_id in self._history or run_id in self._terminated

    async def stream(self, run_id: str | None = None) -> AsyncIterator[str]:
        """Yield SSE-formatted event strings, replaying buffered history first."""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        sub = (run_id, queue)
        self._subscribers.append(sub)
        try:
            if run_id is not None:
                snapshot = list(self._history.get(run_id, ()))
                already_done = run_id in self._terminated
            else:
                snapshot = [item for buf in self._history.values() for item in buf]
                already_done = False

            for item in snapshot:
                yield _format_sse(item)

            if already_done:
                return

            while True:
                nxt = await queue.get()
                if nxt is None:
                    break
                yield _format_sse(nxt)
        finally:
            if sub in self._subscribers:
                self._subscribers.remove(sub)
