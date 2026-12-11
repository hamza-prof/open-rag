"""Unit tests for the Logfire observability helpers (M3) — cross-ref edge-cases.md §13.

M3 covers only the low-cardinality label gate (``validate_attributes``) and offline configure;
the span/metric wrappers are deferred to M11 (the real pipeline) where they're consumed.
"""

from __future__ import annotations

import pytest


def test_logfire_forbidden_label_rejected() -> None:
    """High-cardinality ids (doc_id/run_id/chunk_id) must never become metric labels — they'd
    blow up the label cardinality and the metrics backend."""
    from open_rag.observability.logfire import validate_attributes

    with pytest.raises(ValueError):
        validate_attributes({"doc_id": "x"})  # forbidden
    with pytest.raises(ValueError):
        validate_attributes({"chunk_id": "c", "run_id": "r"})


def test_logfire_allowed_labels_pass_through() -> None:
    from open_rag.observability.logfire import validate_attributes

    out = validate_attributes({"stage": "embed", "op": "upsert", "status": "ok"})
    assert out == {"stage": "embed", "op": "upsert", "status": "ok"}


def test_logfire_configure_offline_idempotent() -> None:
    """``configure_offline`` must not raise and must be safe to call repeatedly."""
    from open_rag.observability.logfire import configure_offline

    configure_offline()
    configure_offline()  # idempotent


# ---------------------------------------------------------------------------
# M11 — LogfireRecorder (events → stage logs + duration metric), edges 11.1/11.2
# ---------------------------------------------------------------------------


def _recorder_events() -> list[object]:
    from open_rag.indexing.events import (
        DocDeleted,
        DocFailed,
        DocFinished,
        PlanReady,
        RunStarted,
        StageFinished,
    )

    return [
        RunStarted("r1"),
        PlanReady(1, 0, 0, 1, 0, 0),
        StageFinished("/d/a.md", "embed", 0.25, 3),
        DocFinished("/d/a.md", "added", 0.3),
        DocFailed("/d/b.md", "parse", "bad bytes"),
        DocDeleted("/d/c.md", 2),
    ]


def _spans(capfire) -> list[dict]:  # type: ignore[no-untyped-def]
    return capfire.exporter.exported_spans_as_dict()


def test_recorder_logs_stage_end_with_run_id(capfire) -> None:  # type: ignore[no-untyped-def]
    from open_rag.observability.logfire import LogfireRecorder

    rec = LogfireRecorder()
    for e in _recorder_events():
        rec(e)  # type: ignore[arg-type]
    stage = [s for s in _spans(capfire) if s["name"] == "stage.end"]
    assert len(stage) == 1
    attrs = stage[0]["attributes"]
    assert attrs["run_id"] == "r1" and attrs["stage"] == "embed"
    assert attrs["seconds"] == 0.25 and attrs["count"] == 3 and attrs["path"] == "/d/a.md"


def test_recorder_failed_doc_logs_error(capfire) -> None:  # type: ignore[no-untyped-def]
    from open_rag.observability.logfire import LogfireRecorder

    rec = LogfireRecorder()
    for e in _recorder_events():
        rec(e)  # type: ignore[arg-type]
    failed = [s for s in _spans(capfire) if s["name"] == "doc.failed"]
    assert len(failed) == 1
    assert failed[0]["attributes"]["logfire.level_num"] >= 17  # error
    assert failed[0]["attributes"]["stage"] == "parse"


def test_recorder_metric_labels_low_cardinality(capfire) -> None:  # type: ignore[no-untyped-def]
    from open_rag.observability.logfire import LogfireRecorder

    rec = LogfireRecorder()
    for e in _recorder_events():
        rec(e)  # type: ignore[arg-type]
    metrics = {m["name"]: m for m in capfire.get_collected_metrics()}
    assert {"openrag.stage.duration", "openrag.docs"} <= set(metrics)
    for name in ("openrag.stage.duration", "openrag.docs"):
        for point in metrics[name]["data"]["data_points"]:
            assert set(point["attributes"]) <= {"stage", "status"}
    statuses = {p["attributes"]["status"] for p in metrics["openrag.docs"]["data"]["data_points"]}
    assert statuses == {"added", "error"}


def test_recorder_ignores_other_events(capfire) -> None:  # type: ignore[no-untyped-def]
    from open_rag.indexing.events import DocDeleted, JanitorFinished, PlanReady
    from open_rag.observability.logfire import LogfireRecorder

    rec = LogfireRecorder()
    rec(PlanReady(0, 0, 0, 0, 0, 0))
    rec(DocDeleted("/x", 0))
    rec(JanitorFinished(1, 0, 0))
    assert not [s for s in _spans(capfire) if s["name"] in {"stage.end", "doc.failed"}]


# ---------------------------------------------------------------------------
# M14 — Runtime config & Prometheus exposition (edges 11.1 / 11.2)
# ---------------------------------------------------------------------------


def test_configure_runtime_defaults_offline_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import logfire

    from open_rag.observability.logfire import configure_runtime

    monkeypatch.delenv("LOGFIRE_SEND_TO_LOGFIRE", raising=False)
    monkeypatch.delenv("LOGFIRE_TOKEN", raising=False)
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(logfire, "configure", lambda **kw: calls.append(kw))
    assert configure_runtime() is False
    assert calls == [{"send_to_logfire": False, "console": False}]


def test_configure_runtime_respects_env_and_pydantic_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    import logfire

    import open_rag.observability.logfire as obs

    monkeypatch.setenv("LOGFIRE_SEND_TO_LOGFIRE", "false")
    monkeypatch.setattr(obs, "_PYDANTIC_INSTRUMENTED", False)
    calls: list[dict[str, object]] = []
    pyd_calls: list[bool] = []
    monkeypatch.setattr(logfire, "configure", lambda **kw: calls.append(kw))
    monkeypatch.setattr(logfire, "instrument_pydantic", lambda: pyd_calls.append(True))

    assert obs.configure_runtime(instrument_pydantic=True) is False
    assert obs.configure_runtime(instrument_pydantic=True) is False  # idempotent
    assert len(pyd_calls) == 1
    assert calls[-1] == {"send_to_logfire": False, "console": False}


def test_recorder_render_prometheus_is_low_cardinality() -> None:
    from open_rag.observability.logfire import LogfireRecorder

    rec = LogfireRecorder()
    for e in _recorder_events():
        rec(e)  # type: ignore[arg-type]

    prom = rec.render_prometheus()
    assert "openrag_runs_total 1" in prom
    assert 'openrag_docs_total{status="added"} 1' in prom
    assert 'openrag_docs_total{status="error"} 1' in prom
    assert 'openrag_stage_duration_seconds_count{stage="embed",status="ok"} 1' in prom
    assert 'openrag_stage_duration_seconds_sum{stage="embed",status="ok"} 0.250000' in prom
    # High-cardinality identifiers must never appear in metric output (edge 11.2).
    assert "r1" not in prom
    assert "/d/a.md" not in prom
