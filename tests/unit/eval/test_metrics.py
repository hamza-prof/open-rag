"""Unit tests for token-budget cutoff, retrieval metrics, bootstrap CIs, and paired A/B test."""

from __future__ import annotations

import math

import pytest

from open_rag.eval.metrics import (
    bootstrap_ci,
    hit_rate,
    mrr,
    ndcg,
    paired_bootstrap_test,
    precision,
    recall,
    select_by_token_budget,
)
from open_rag.eval.types import RetrievedChunk


def _rc(cid: str, tok: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid, doc_id="d1", source="a.md", text="x", score=0.9, token_count=tok
    )


def test_select_by_token_budget() -> None:
    assert select_by_token_budget([], 100) == []
    # Single oversize chunk still returned (never returns empty when chunks exist)
    assert [
        c.chunk_id for c in select_by_token_budget([_rc("big", 500), _rc("small", 10)], 100)
    ] == ["big"]
    # Exact packing
    chunks = [_rc("c1", 60), _rc("c2", 40), _rc("c3", 10)]
    assert [c.chunk_id for c in select_by_token_budget(chunks, 100)] == ["c1", "c2"]


def test_retrieval_metrics_hand_computed() -> None:
    # 3 retrieved chunks: chunk 0 misses, chunk 1 hits ev 0, chunk 2 hits ev 1; total_evidence=2
    per_chunk = [set(), {0}, {1}]
    assert hit_rate(per_chunk) == 1.0
    assert recall(per_chunk, 2) == 1.0
    assert precision(per_chunk) == pytest.approx(2.0 / 3.0)
    assert mrr(per_chunk) == pytest.approx(0.5)
    # IDCG for 2 items = 1/log2(2) + 1/log2(3) = 1 + 0.63092975
    # DCG at ranks 2,3 = 1/log2(3) + 1/log2(4) = 0.63092975 + 0.5
    expected_ndcg = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg(per_chunk, 2) == pytest.approx(expected_ndcg)


def test_retrieval_metrics_empty_and_zero_guards() -> None:
    assert hit_rate([]) == 0.0
    assert recall([], 2) == 0.0
    assert recall([{0}], 0) == 0.0
    assert precision([]) == 0.0
    assert mrr([]) == 0.0
    assert ndcg([], 2) == 0.0
    assert ndcg([{0}], 0) == 0.0


def test_bootstrap_ci_deterministic_and_edge_cases() -> None:
    empty = bootstrap_ci([], n_boot=100, seed=42)
    assert (empty.mean, empty.ci_low, empty.ci_high) == (0.0, 0.0, 0.0)

    single = bootstrap_ci([0.75], n_boot=100, seed=42)
    assert (single.mean, single.ci_low, single.ci_high) == (0.75, 0.75, 0.75)

    vals = [0.0, 0.5, 1.0, 1.0, 0.5, 1.0, 0.0, 1.0, 1.0, 0.5]
    a = bootstrap_ci(vals, n_boot=500, seed=42)
    b = bootstrap_ci(vals, n_boot=500, seed=42)
    assert a == b
    assert 0.0 <= a.ci_low <= a.mean <= a.ci_high <= 1.0


def test_paired_bootstrap_test_detects_real_difference_and_tie() -> None:
    base = [0.2, 0.3, 0.1, 0.4, 0.2, 0.3, 0.1, 0.4, 0.2, 0.3, 0.2, 0.3]
    better = [0.9, 0.8, 0.7, 0.9, 0.8, 0.9, 0.8, 0.9, 0.7, 0.9, 0.8, 0.9]

    comp = paired_bootstrap_test("mrr", "A", "B", base, better, n_boot=1000, seed=42)
    assert comp.delta > 0.4
    assert comp.ci_low > 0.0
    assert comp.p_value < 0.01
    assert comp.significant is True

    tie = paired_bootstrap_test("mrr", "A", "A", base, base, n_boot=1000, seed=42)
    assert tie.delta == 0.0
    assert tie.significant is False
