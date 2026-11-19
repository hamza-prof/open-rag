"""Jobs: run a ``Pipeline`` in the background and stream its events (M11, design §5.4).

``JobRunner`` is the swap point (Huey / RQ / Celery later, impl-plan §11). Phase 1 ships one
implementation, ``AsyncioJobRunner``: each job is an ``asyncio`` task in the *current* event loop,
so the same runner serves the CLI (inside ``asyncio.run``) and FastAPI (its loop). Jobs live in
memory only — no persistence, no detached processes (design non-goal).
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import logfire

from open_rag.indexing.events import Event, EventSink
from open_rag.pipeline.pipeline import Pipeline, RunReport

__all__ = ["AsyncioJobRunner", "Job", "JobRunner", "JobState"]

JobState = Literal["queued", "running", "succeeded", "failed", "cancelled"]


@dataclass
class Job:
    """One submitted run. ``id`` is also the run's ``run_id``. ``error`` keeps the original
    exception so callers can map typed failures (collection locked, wipe refused, …)."""

    id: str
    state: JobState = "queued"
    report: RunReport | None = None
    error: BaseException | None = None
    started: datetime | None = None
    finished: datetime | None = None


class JobRunner(ABC):
    """Submit pipelines as jobs; every subscriber receives every job's events in order."""

    @abstractmethod
    def subscribe(self, fn: EventSink) -> None: ...

    @abstractmethod
    def submit(self, pipeline: Pipeline, *, allow_wipe: bool = False) -> Job:
        """Start the job and return immediately."""

    @abstractmethod
    async def wait(self, job_id: str) -> Job:
        """Wait for the job to end. Never raises the job's own error — read ``Job.error``."""

    @abstractmethod
    def get(self, job_id: str) -> Job | None: ...

    @abstractmethod
    def cancel(self, job_id: str) -> None: ...


class AsyncioJobRunner(JobRunner):
    """In-process runner: one ``asyncio`` task per job (call ``submit`` from a running loop)."""

    def __init__(self) -> None:
        self._subscribers: list[EventSink] = []
        self._jobs: dict[str, Job] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}  # strong refs: tasks must not be GC'd
        self._warned: set[int] = set()  # subscribers already reported as failing (index)

    def subscribe(self, fn: EventSink) -> None:
        self._subscribers.append(fn)

    def _fanout(self, event: Event) -> None:
        for i, fn in enumerate(self._subscribers):
            try:
                fn(event)
            except Exception as exc:  # observation only — never fails the job
                if i not in self._warned:  # once per subscriber, not once per event
                    self._warned.add(i)
                    logfire.warn("progress subscriber failed: {error}", error=repr(exc))

    def submit(self, pipeline: Pipeline, *, allow_wipe: bool = False) -> Job:
        job = Job(id=uuid.uuid4().hex)
        self._jobs[job.id] = job
        self._tasks[job.id] = asyncio.get_running_loop().create_task(
            self._run(job, pipeline, allow_wipe)
        )
        return job

    async def _run(self, job: Job, pipeline: Pipeline, allow_wipe: bool) -> None:
        job.state, job.started = "running", datetime.now(UTC)
        try:
            job.report = await pipeline.run(
                run_id=job.id, allow_wipe=allow_wipe, on_event=self._fanout
            )
            job.state = "succeeded"
        except asyncio.CancelledError:
            job.state = "cancelled"
            raise
        except Exception as exc:
            job.state, job.error = "failed", exc
        finally:
            job.finished = datetime.now(UTC)

    async def wait(self, job_id: str) -> Job:
        # asyncio.wait never raises the task's outcome (incl. its cancellation); a cancel of
        # the *waiter* itself (Ctrl-C) still propagates.
        await asyncio.wait({self._tasks[job_id]})
        return self._jobs[job_id]

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> None:
        self._tasks[job_id].cancel()
