"""Report serialization, terminal/Markdown formatters, and paired A/B comparison."""

from __future__ import annotations

from pathlib import Path

from open_rag.eval.metrics import paired_bootstrap_test
from open_rag.eval.types import (
    CaseScore,
    CompareReport,
    EvalReport,
    PairedComparison,
    SetupResult,
    from_json,
    to_json,
)

__all__ = [
    "compare_reports",
    "format_compare_terminal",
    "format_markdown_report",
    "format_terminal_report",
    "load_report_json",
    "save_report_json",
]


def save_report_json(report: EvalReport, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_json(report, EvalReport), encoding="utf-8")


def load_report_json(path: str | Path) -> EvalReport:
    return from_json(EvalReport, Path(path).read_text(encoding="utf-8"))


def _fmt_ci(s: SetupResult, metric: str) -> str:
    m = s.budget_metrics.get(metric)
    if m is None:
        return "n/a"
    return f"{m.mean:.3f} [{m.ci_low:.2f},{m.ci_high:.2f}]"


def format_terminal_report(report: EvalReport, *, top_missed: int = 5) -> str:
    lines: list[str] = [
        f"OpenRAG Evaluation Report ({report.num_cases} cases · dataset {report.dataset_hash[:8]})"
    ]
    if not report.setups:
        lines.append("No setups completed.")
        for err in report.errors:
            lines.append(f"  ! {err}")
        return "\n".join(lines)

    k0 = report.setups[0].k_values[0] if report.setups[0].k_values else 5
    lines.append("")
    header = (
        f"{'Setup':<36} {'Mode':<9} {'Chunks':>6} {'Split':>6} "
        f"{'Hit@B':<17} {'MRR@B':<17} {'nDCG@B':<17} {f'Hit@{k0}':>6} {'TokIoU':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for s in report.setups:
        split_str = f"{s.evidence_split_rate:.0%}" if s.evidence_split_rate is not None else "n/a"
        hit_k = s.k_metrics.get(k0, {}).get("hit_rate")
        hit_k_str = f"{hit_k.mean:.3f}" if hit_k is not None else "n/a"
        iou = s.chunk_metrics.get("token_iou")
        iou_str = f"{iou.mean:.3f}" if iou is not None else "n/a"
        lines.append(
            f"{s.setup_id[:36]:<36} {s.mode:<9} {s.num_chunks:>6} {split_str:>6} "
            f"{_fmt_ci(s, 'hit_rate'):<17} {_fmt_ci(s, 'mrr'):<17} "
            f"{_fmt_ci(s, 'ndcg'):<17} {hit_k_str:>6} {iou_str:>7}"
        )

    best = report.setups[0]
    if best.per_class:
        lines.append("")
        lines.append(f"Per-query-class breakdown (top setup: {best.setup_id}):")
        for qclass, vals in best.per_class.items():
            cnt = int(vals.get("count", 0))
            lines.append(
                f"  {qclass:<16} (n={cnt:>2})  hit={vals['hit_rate']:.3f}  "
                f"recall={vals['recall']:.3f}  mrr={vals['mrr']:.3f}  ndcg={vals['ndcg']:.3f}"
            )

    missed = sorted(best.cases, key=lambda c: (c.budget_hit, c.budget_mrr, c.case_id))
    weak = [c for c in missed if c.budget_hit < 1.0 or c.budget_mrr < 0.5][:top_missed]
    if weak:
        lines.append("")
        lines.append(f"Worst missed/low-rank cases (top setup: {best.setup_id}):")
        for c in weak:
            q_prev = c.query if len(c.query) <= 65 else c.query[:62] + "..."
            lines.append(
                f"  [{c.case_id}] ({c.query_class}) hit={c.budget_hit:.0f} mrr={c.budget_mrr:.2f} "
                f"— {q_prev}"
            )

    total_hits = sum(s.cache_hits for s in report.setups)
    total_misses = sum(s.cache_misses for s in report.setups)
    lines.append("")
    lines.append(f"Embedding cache: {total_hits} hits · {total_misses} misses")

    if report.errors:
        lines.append("Warnings / Errors:")
        for err in report.errors:
            lines.append(f"  ! {err}")
    return "\n".join(lines)


def format_markdown_report(report: EvalReport) -> str:
    lines: list[str] = [
        f"# OpenRAG Retrieval Evaluation ({report.num_cases} cases)",
        "",
        f"- Dataset hash: `{report.dataset_hash[:12]}`",
        "",
        "| Setup | Mode | Chunks | Avg Tok | Split Rate "
        "| Hit@Budget | MRR@Budget | nDCG@Budget | Tok IoU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.setups:
        split_str = f"{s.evidence_split_rate:.1%}" if s.evidence_split_rate is not None else "n/a"
        iou = s.chunk_metrics.get("token_iou")
        iou_str = f"{iou.mean:.3f}" if iou is not None else "n/a"
        setup_cell = s.setup_id.replace("|", "\\|")
        lines.append(
            f"| {setup_cell} | {s.mode} | {s.num_chunks} | {s.avg_chunk_tokens:.0f} | "
            f"{split_str} | {_fmt_ci(s, 'hit_rate')} | {_fmt_ci(s, 'mrr')} | "
            f"{_fmt_ci(s, 'ndcg')} | {iou_str} |"
        )
    return "\n".join(lines) + "\n"


def _pick_setup(report: EvalReport, setup_id: str | None) -> SetupResult:
    if not report.setups:
        raise ValueError("report contains no setups to compare")
    if setup_id is None:
        return report.setups[0]
    for s in report.setups:
        if s.setup_id == setup_id:
            return s
    raise ValueError(f"setup {setup_id!r} not found in report")


def _case_val(case: CaseScore, metric: str) -> float | None:
    if metric == "hit_rate":
        return case.budget_hit
    if metric == "recall":
        return case.budget_recall
    if metric == "precision":
        return case.budget_precision
    if metric == "mrr":
        return case.budget_mrr
    if metric == "ndcg":
        return case.budget_ndcg
    if metric == "token_recall":
        return case.budget_token_recall
    if metric == "token_iou":
        return case.budget_token_iou
    return None


def compare_reports(
    report_a: EvalReport,
    report_b: EvalReport,
    *,
    setup_a: str | None = None,
    setup_b: str | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> CompareReport:
    """Run paired bootstrap A/B comparison on shared cases between two reports."""
    sa = _pick_setup(report_a, setup_a)
    sb = _pick_setup(report_b, setup_b)

    by_id_b = {c.case_id: c for c in sb.cases}
    paired_cases = [(ca, by_id_b[ca.case_id]) for ca in sa.cases if ca.case_id in by_id_b]
    if not paired_cases:
        raise ValueError("no overlapping case IDs between the two reports")

    comparisons: list[PairedComparison] = []
    for metric in ("hit_rate", "recall", "precision", "mrr", "ndcg", "token_recall", "token_iou"):
        vals_a: list[float] = []
        vals_b: list[float] = []
        for ca, cb in paired_cases:
            va = _case_val(ca, metric)
            vb = _case_val(cb, metric)
            if va is not None and vb is not None:
                vals_a.append(va)
                vals_b.append(vb)
        if vals_a:
            comparisons.append(
                paired_bootstrap_test(
                    metric,
                    sa.setup_id,
                    sb.setup_id,
                    vals_a,
                    vals_b,
                    n_boot=n_boot,
                    seed=seed,
                )
            )

    per_class_deltas: dict[str, dict[str, float]] = {}
    all_classes = sorted(set(sa.per_class) | set(sb.per_class))
    for qc in all_classes:
        ca_cls = sa.per_class.get(qc, {})
        cb_cls = sb.per_class.get(qc, {})
        per_class_deltas[qc] = {
            m: cb_cls.get(m, 0.0) - ca_cls.get(m, 0.0)
            for m in ("hit_rate", "recall", "mrr", "ndcg")
        }

    return CompareReport(
        setup_a=sa.setup_id,
        setup_b=sb.setup_id,
        comparisons=comparisons,
        per_class_deltas=per_class_deltas,
    )


def format_compare_terminal(cmp: CompareReport) -> str:
    lines = [
        f"Comparison: {cmp.setup_b} (B) vs {cmp.setup_a} (A)  [delta = B - A]",
        "",
        f"{'Metric':<15} {'Delta':>9} {'95% CI':<19} {'p-value':>9} {'Sig':>5}",
        "-" * 61,
    ]
    for item in cmp.comparisons:
        ci_str = f"[{item.ci_low:+.3f}, {item.ci_high:+.3f}]"
        sig_str = "YES" if item.significant else "no"
        lines.append(
            f"{item.metric:<15} {item.delta:>+9.3f} {ci_str:<19} {item.p_value:>9.4f} {sig_str:>5}"
        )
    if cmp.per_class_deltas:
        lines.append("")
        lines.append("Per-class deltas (B - A):")
        for qc, deltas in cmp.per_class_deltas.items():
            lines.append(
                f"  {qc:<16} hit={deltas['hit_rate']:+.3f}  "
                f"mrr={deltas['mrr']:+.3f}  ndcg={deltas['ndcg']:+.3f}"
            )
    return "\n".join(lines)
