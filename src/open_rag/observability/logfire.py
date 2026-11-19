"""Logfire observability helpers (M3 surface).

M3 exposes only what is tested and consumed now:
- ``configure_offline()`` — configure logfire for local/offline runs (no network, no console
  noise). Used by the contract ``conftest.py`` session fixture so importing logfire-instrumented
  modules doesn't warn. Idempotent.
- ``validate_attributes(attrs)`` — the low-cardinality metric-label gate (edge-cases §13). Metric
  labels must come from a fixed, small alphabet (``stage``/``provider``/``status``/``op``/…);
  high-cardinality ids (``doc_id``/``run_id``/``chunk_id``) are forbidden — they'd explode label
  cardinality and the metrics backend. ``validate_attributes`` raises ``ValueError`` on a forbidden
  key and returns the dict unchanged otherwise.

M11 adds ``LogfireRecorder`` — a progress-event subscriber (``indexing.events``) that turns each
finished stage into a ``stage.end`` log + an ``openrag.stage.duration`` histogram point, failed
docs into ``doc.failed`` errors, and finished docs into an ``openrag.docs`` counter. The run-level
span is ``Pipeline.run``'s. API reality recorded for STUDY.md: logfire 4.39 has **no
``logfire.metrics`` namespace**; use ``logfire.metric_counter/histogram(name, *, unit,
description)`` and call ``.add`` / ``.record(value, attributes={...})`` on the instrument.
"""

from __future__ import annotations

from typing import Any

import logfire

from open_rag.indexing.events import DocFailed, DocFinished, Event, RunStarted, StageFinished

__all__ = ["LogfireRecorder", "configure_offline", "validate_attributes"]

# Fixed, low-cardinality alphabet for metric labels (edge-cases §13).
_ALLOWED_LABELS: frozenset[str] = frozenset(
    {"stage", "provider", "status", "chunker", "parser", "op"}
)


def configure_offline() -> None:
    """Configure logfire for offline/local use. No network, no console output. Idempotent."""
    logfire.configure(send_to_logfire=False, console=False)


def validate_attributes(attrs: dict[str, Any]) -> dict[str, Any]:
    """Gate metric labels: raise ``ValueError`` if any key is outside the low-cardinality
    alphabet. Returns ``attrs`` unchanged when all keys are allowed."""
    bad = set(attrs) - _ALLOWED_LABELS
    if bad:
        raise ValueError(
            f"forbidden metric labels (high cardinality): {sorted(bad)}; "
            f"allowed: {sorted(_ALLOWED_LABELS)}"
        )
    return attrs


class LogfireRecorder:
    """Progress subscriber: stage logs + low-cardinality metrics (labels ``stage``/``status``
    only; ``run_id``/``path`` are log fields, never labels — edge 11.2)."""

    def __init__(self) -> None:
        self._run_id = ""
        self._duration = logfire.metric_histogram(
            "openrag.stage.duration", unit="s", description="Time spent in one pipeline stage"
        )
        self._docs = logfire.metric_counter(
            "openrag.docs", unit="1", description="Documents processed, by outcome"
        )

    def __call__(self, event: Event) -> None:
        if isinstance(event, RunStarted):
            self._run_id = event.run_id
        elif isinstance(event, StageFinished):
            logfire.info(
                "stage.end",
                stage=event.stage,
                seconds=event.seconds,
                count=event.count,
                path=event.path,
                run_id=self._run_id,
            )
            self._duration.record(
                event.seconds,
                attributes=validate_attributes({"stage": event.stage, "status": "ok"}),
            )
        elif isinstance(event, DocFailed):
            logfire.error(
                "doc.failed",
                stage=event.stage,
                error=event.error,
                path=event.path,
                run_id=self._run_id,
            )
            self._docs.add(1, attributes=validate_attributes({"status": "error"}))
        elif isinstance(event, DocFinished):
            self._docs.add(1, attributes=validate_attributes({"status": event.outcome}))
