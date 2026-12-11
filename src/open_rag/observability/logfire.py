"""Logfire observability helpers and low-cardinality metrics exporter (M3 / M11 / M14).

Provides:
- ``configure_offline()`` — configure Logfire for local/offline runs (no network, no console
  noise). Used by test conftest fixtures. Idempotent.
- ``configure_runtime()`` — env-aware runtime setup for CLI / API servers: defaults offline
  unless ``LOGFIRE_SEND_TO_LOGFIRE=true`` (with ``LOGFIRE_TOKEN`` or explicit override), and
  optionally wires ``logfire.instrument_pydantic()``.
- ``validate_attributes(attrs)`` — the low-cardinality metric-label gate (edge-cases §11). Metric
  labels must come from a fixed, small alphabet (``stage``/``provider``/``status``/``op``/…);
  high-cardinality ids (``doc_id``/``run_id``/``chunk_id``) are forbidden.
- ``LogfireRecorder`` — progress-event subscriber turning pipeline events into ``stage.end`` /
  ``doc.failed`` logs, Logfire instruments (``openrag.stage.duration``, ``openrag.docs``), and
  in-process Prometheus exposition metrics served at ``GET /metrics``.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Literal

import logfire

from open_rag.indexing.events import DocFailed, DocFinished, Event, RunStarted, StageFinished

__all__ = ["LogfireRecorder", "configure_offline", "configure_runtime", "validate_attributes"]

# Fixed, low-cardinality alphabet for metric labels (edge-cases §11).
_ALLOWED_LABELS: frozenset[str] = frozenset(
    {"stage", "provider", "status", "chunker", "parser", "op"}
)

_PYDANTIC_INSTRUMENTED = False


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    low = raw.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return None


def configure_offline() -> None:
    """Configure logfire for offline/local use. No network, no console output. Idempotent."""
    logfire.configure(send_to_logfire=False, console=False)


def configure_runtime(
    *,
    send_to_logfire: bool | None = None,
    console: bool | None = None,
    instrument_pydantic: bool = False,
) -> bool:
    """Configure Logfire for CLI/API runtime; defaults offline unless explicitly enabled.

    Returns ``True`` when remote Logfire export is active, ``False`` when running offline.
    """
    global _PYDANTIC_INSTRUMENTED  # noqa: PLW0603

    env_send = _parse_bool_env("LOGFIRE_SEND_TO_LOGFIRE")
    if send_to_logfire is not None:
        enabled = send_to_logfire
    elif env_send is not None:
        enabled = env_send
    else:
        enabled = bool(os.environ.get("LOGFIRE_TOKEN"))

    console_opt: Literal[False] | None = None if console else False

    logfire.configure(send_to_logfire=enabled, console=console_opt)
    if instrument_pydantic and not _PYDANTIC_INSTRUMENTED:
        logfire.instrument_pydantic()
        _PYDANTIC_INSTRUMENTED = True
    return enabled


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


def _prom_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class LogfireRecorder:
    """Progress subscriber: stage logs + low-cardinality metrics (labels ``stage``/``status``
    only; ``run_id``/``path`` are log fields, never labels — edge 11.2)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._run_id = ""
        self._runs_total = 0
        self._doc_counts: dict[str, int] = {}
        self._stage_counts: dict[tuple[str, str], int] = {}
        self._stage_seconds: dict[tuple[str, str], float] = {}
        self._duration = logfire.metric_histogram(
            "openrag.stage.duration", unit="s", description="Time spent in one pipeline stage"
        )
        self._docs = logfire.metric_counter(
            "openrag.docs", unit="1", description="Documents processed, by outcome"
        )

    def __call__(self, event: Event) -> None:
        if isinstance(event, RunStarted):
            with self._lock:
                self._run_id = event.run_id
                self._runs_total += 1
        elif isinstance(event, StageFinished):
            logfire.info(
                "stage.end",
                stage=event.stage,
                seconds=event.seconds,
                count=event.count,
                path=event.path,
                run_id=self._run_id,
            )
            attrs = validate_attributes({"stage": event.stage, "status": "ok"})
            self._duration.record(event.seconds, attributes=attrs)
            key = (str(attrs["stage"]), str(attrs["status"]))
            with self._lock:
                self._stage_counts[key] = self._stage_counts.get(key, 0) + 1
                self._stage_seconds[key] = self._stage_seconds.get(key, 0.0) + float(event.seconds)
        elif isinstance(event, DocFailed):
            logfire.error(
                "doc.failed",
                stage=event.stage,
                error=event.error,
                path=event.path,
                run_id=self._run_id,
            )
            attrs = validate_attributes({"status": "error"})
            self._docs.add(1, attributes=attrs)
            with self._lock:
                self._doc_counts["error"] = self._doc_counts.get("error", 0) + 1
        elif isinstance(event, DocFinished):
            attrs = validate_attributes({"status": event.outcome})
            self._docs.add(1, attributes=attrs)
            with self._lock:
                self._doc_counts[event.outcome] = self._doc_counts.get(event.outcome, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of low-cardinality in-process metric totals."""
        with self._lock:
            return {
                "runs_total": self._runs_total,
                "docs": dict(self._doc_counts),
                "stage_counts": dict(self._stage_counts),
                "stage_seconds": dict(self._stage_seconds),
            }

    def render_prometheus(self) -> str:
        """Render recorded low-cardinality metrics in Prometheus text exposition format."""
        snap = self.snapshot()
        lines: list[str] = [
            "# HELP openrag_runs_total Total pipeline runs started.",
            "# TYPE openrag_runs_total counter",
            f"openrag_runs_total {snap['runs_total']}",
            "# HELP openrag_docs_total Documents processed, by outcome status.",
            "# TYPE openrag_docs_total counter",
        ]
        for status_val in sorted(snap["docs"]):
            validate_attributes({"status": status_val})
            lines.append(
                f'openrag_docs_total{{status="{_prom_escape(status_val)}"}} '
                f"{snap['docs'][status_val]}"
            )
        lines.extend(
            [
                "# HELP openrag_stage_duration_seconds_sum Total seconds spent in pipeline stages.",
                "# TYPE openrag_stage_duration_seconds_sum counter",
            ]
        )
        for stage_val, status_val in sorted(snap["stage_seconds"]):
            validate_attributes({"stage": stage_val, "status": status_val})
            lines.append(
                f'openrag_stage_duration_seconds_sum{{stage="{_prom_escape(stage_val)}",'
                f'status="{_prom_escape(status_val)}"}} '
                f"{snap['stage_seconds'][(stage_val, status_val)]:.6f}"
            )
        lines.extend(
            [
                "# HELP openrag_stage_duration_seconds_count Count of completed stage executions.",
                "# TYPE openrag_stage_duration_seconds_count counter",
            ]
        )
        for stage_val, status_val in sorted(snap["stage_counts"]):
            validate_attributes({"stage": stage_val, "status": status_val})
            lines.append(
                f'openrag_stage_duration_seconds_count{{stage="{_prom_escape(stage_val)}",'
                f'status="{_prom_escape(status_val)}"}} '
                f"{snap['stage_counts'][(stage_val, status_val)]}"
            )
        return "\n".join(lines) + "\n"
