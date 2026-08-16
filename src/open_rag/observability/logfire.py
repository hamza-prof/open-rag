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

Deferred to M11 (the real ``Pipeline``), where they are first consumed: the ``span()`` context
manager (thin wrapper over ``logfire.span`` → ``logfire.LogfireSpan``) and the metric-instrument
wrappers (``metric_counter``/``metric_gauge``/``metric_histogram``/``metric_up_down_counter``).
They are deferred because (a) M3 has no caller, and (b) logfire 4.39's metric wrappers return
private ``_Proxy*`` instruments whose precise OTel types are awkward to annotate without guessing
— better to type them at the M11 call site against the real OTel interfaces. The key API reality
recorded for STUDY.md: logfire 4.39 has **no ``logfire.metrics`` namespace**; use
``logfire.metric_counter/gauge/histogram/up_down_counter(name, *, unit, description)`` and call
``.add(value, attributes={...})`` on the returned instrument.
"""

from __future__ import annotations

from typing import Any

import logfire

__all__ = ["configure_offline", "validate_attributes"]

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
