"""Pure-Python retrieval metrics, token-budget selection, and bootstrap statistics."""

from __future__ import annotations

import math
import random

from open_rag.eval.types import MetricCI, PairedComparison, RetrievedChunk

__all__ = [
    "bootstrap_ci",
    "hit_rate",
    "mrr",
    "ndcg",
    "paired_bootstrap_test",
    "precision",
    "recall",
    "select_by_token_budget",
]


def select_by_token_budget(chunks: list[RetrievedChunk], token_budget: int) -> list[RetrievedChunk]:
    """Select leading ranked chunks whose cumulative token count fits within ``token_budget``.

    Always includes at least the top-1 chunk when ``chunks`` is non-empty so an oversized
    chunk never yields an empty context.
    """
    if not chunks:
        return []
    selected: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        tok = max(0, chunk.token_count)
        if selected and used + tok > token_budget:
            break
        selected.append(chunk)
        used += tok
    return selected


def hit_rate(per_chunk_hits: list[set[int]]) -> float:
    """1.0 if at least one retrieved chunk matched any evidence, else 0.0."""
    return 1.0 if any(hits for hits in per_chunk_hits) else 0.0


def recall(per_chunk_hits: list[set[int]], total_evidence: int) -> float:
    """Fraction of all required evidence items covered by at least one retrieved chunk."""
    if total_evidence <= 0 or not per_chunk_hits:
        return 0.0
    union = set().union(*per_chunk_hits)
    return min(1.0, len(union) / total_evidence)


def precision(per_chunk_hits: list[set[int]]) -> float:
    """Fraction of retrieved chunks that matched at least one evidence item."""
    if not per_chunk_hits:
        return 0.0
    relevant_chunks = sum(1 for hits in per_chunk_hits if hits)
    return relevant_chunks / len(per_chunk_hits)


def mrr(per_chunk_hits: list[set[int]]) -> float:
    """Reciprocal rank (1/rank) of the first retrieved chunk hitting any evidence."""
    for rank, hits in enumerate(per_chunk_hits, start=1):
        if hits:
            return 1.0 / rank
    return 0.0


def ndcg(per_chunk_hits: list[set[int]], total_evidence: int) -> float:
    """Binary nDCG deduplicating repeated hits to the same evidence item."""
    if total_evidence <= 0 or not per_chunk_hits:
        return 0.0
    seen: set[int] = set()
    dcg = 0.0
    for rank, hits in enumerate(per_chunk_hits, start=1):
        fresh = hits - seen
        if fresh:
            seen.update(fresh)
            # One binary gain per chunk when it introduces newly covered evidence
            dcg += 1.0 / math.log2(rank + 1)
    ideal_count = min(total_evidence, len(per_chunk_hits))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    if idcg <= 0.0:
        return 0.0
    return min(1.0, dcg / idcg)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(
    values: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> MetricCI:
    """Compute mean and deterministic 95% percentile bootstrap confidence interval."""
    n = len(values)
    if n == 0:
        return MetricCI(mean=0.0, ci_low=0.0, ci_high=0.0)
    mean = sum(values) / n
    if n == 1 or n_boot <= 0:
        return MetricCI(mean=mean, ci_low=mean, ci_high=mean)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += values[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    return MetricCI(
        mean=mean,
        ci_low=_percentile(means, 0.025),
        ci_high=_percentile(means, 0.975),
    )


def paired_bootstrap_test(
    metric: str,
    setup_a: str,
    setup_b: str,
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> PairedComparison:
    """Two-sided paired bootstrap significance test on ``scores_b - scores_a``."""
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"paired comparison requires equal case counts ({len(scores_a)} != {len(scores_b)})"
        )
    n = len(scores_a)
    if n == 0:
        return PairedComparison(
            metric=metric,
            setup_a=setup_a,
            setup_b=setup_b,
            delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
            significant=False,
        )
    diffs = [b - a for a, b in zip(scores_a, scores_b, strict=True)]
    observed = sum(diffs) / n
    if n_boot <= 0 or all(d == 0.0 for d in diffs):
        return PairedComparison(
            metric=metric,
            setup_a=setup_a,
            setup_b=setup_b,
            delta=observed,
            ci_low=observed,
            ci_high=observed,
            p_value=1.0,
            significant=False,
        )

    rng = random.Random(seed)
    boot_deltas: list[float] = []
    extreme = 0
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        m = total / n
        boot_deltas.append(m)
        # Centered around observed under null shift: H0 is mean=0 -> diff_centered = d - observed
        if abs(m - observed) >= abs(observed):
            extreme += 1
    boot_deltas.sort()
    ci_low = _percentile(boot_deltas, 0.025)
    ci_high = _percentile(boot_deltas, 0.975)
    p_value = (extreme + 1) / (n_boot + 1)
    significant = (ci_low > 0.0 or ci_high < 0.0) and p_value < 0.05
    return PairedComparison(
        metric=metric,
        setup_a=setup_a,
        setup_b=setup_b,
        delta=observed,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        significant=significant,
    )
