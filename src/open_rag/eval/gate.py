"""Pure-Python pytest regression gate for retrieval & chunking quality (Phase 2A)."""

from __future__ import annotations

from pathlib import Path

from open_rag.eval.report import load_report_json
from open_rag.eval.types import EvalReport, SetupResult

__all__ = ["EvalGateError", "assert_eval_passes"]


class EvalGateError(AssertionError):
    """Raised when an evaluation result violates minimum floors or regresses vs baseline."""


def _resolve_baseline(
    baseline: SetupResult | EvalReport | str | Path, setup_id: str | None = None
) -> SetupResult:
    if isinstance(baseline, SetupResult):
        return baseline
    report = baseline if isinstance(baseline, EvalReport) else load_report_json(baseline)
    if not report.setups:
        raise EvalGateError("baseline report contains no setups")
    if setup_id is not None:
        for s in report.setups:
            if s.setup_id == setup_id:
                return s
    return report.setups[0]


def assert_eval_passes(
    result: SetupResult,
    *,
    min_hit_rate: float | None = None,
    min_recall: float | None = None,
    min_mrr: float | None = None,
    min_ndcg: float | None = None,
    min_token_recall: float | None = None,
    max_split_rate: float | None = None,
    per_class_floors: dict[str, dict[str, float]] | None = None,
    baseline: SetupResult | EvalReport | str | Path | None = None,
    max_drop: float = 0.03,
) -> None:
    """Assert that ``result`` meets configured score floors and baseline regression bounds."""
    failures: list[str] = []

    floors = {
        "hit_rate": min_hit_rate,
        "recall": min_recall,
        "mrr": min_mrr,
        "ndcg": min_ndcg,
    }
    for metric, floor in floors.items():
        if floor is None:
            continue
        actual = result.budget_metrics.get(metric)
        val = actual.mean if actual is not None else 0.0
        if val < floor:
            failures.append(f"{metric} {val:.3f} < floor {floor:.3f}")

    if min_token_recall is not None:
        tok_rec = result.chunk_metrics.get("token_recall")
        val = tok_rec.mean if tok_rec is not None else 0.0
        if val < min_token_recall:
            failures.append(f"token_recall {val:.3f} < floor {min_token_recall:.3f}")

    if (
        max_split_rate is not None
        and result.evidence_split_rate is not None
        and result.evidence_split_rate > max_split_rate
    ):
        failures.append(
            f"evidence_split_rate {result.evidence_split_rate:.3f} > max {max_split_rate:.3f}"
        )

    if per_class_floors:
        for qclass, reqs in per_class_floors.items():
            cls_scores = result.per_class.get(qclass)
            if cls_scores is None:
                failures.append(f"query_class {qclass!r} missing from result")
                continue
            for metric, floor in reqs.items():
                val = cls_scores.get(metric, 0.0)
                if val < floor:
                    failures.append(f"{qclass}.{metric} {val:.3f} < floor {floor:.3f}")

    if baseline is not None:
        base = _resolve_baseline(baseline, setup_id=result.setup_id)
        for metric in ("hit_rate", "recall", "mrr", "ndcg"):
            cur_m = result.budget_metrics.get(metric)
            base_m = base.budget_metrics.get(metric)
            if cur_m is None or base_m is None:
                continue
            drop = base_m.mean - cur_m.mean
            if drop > max_drop:
                failures.append(
                    f"{metric} dropped by {drop:.3f} ({base_m.mean:.3f} -> {cur_m.mean:.3f}, "
                    f"max_drop {max_drop:.3f})"
                )

    if failures:
        header = f"Eval regression gate failed for {result.setup_id!r}:"
        raise EvalGateError("\n".join([header, *(f"  - {f}" for f in failures)]))
