"""Unit tests for exact text-span matching, overlap intervals, and split rate."""

from __future__ import annotations

from open_rag.core import Chunk
from open_rag.eval.matching import (
    compute_evidence_split_rate,
    evaluate_case_matches,
    find_chunk_span,
    merge_intervals,
)
from open_rag.eval.types import EvalCase, EvalCorpus, Evidence, RetrievedChunk


def _chunk(
    cid: str, doc_id: str, source: str, text: str, score: float = 0.9, tok: int = 10
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        doc_id=doc_id,
        source=source,
        text=text,
        score=score,
        token_count=tok,
    )


def test_merge_intervals_handles_overlapping_and_adjacent() -> None:
    assert merge_intervals([]) == []
    assert merge_intervals([(10, 20), (15, 30), (30, 40), (50, 60)]) == [(10, 40), (50, 60)]


def test_find_chunk_span_exact_and_fallback() -> None:
    norm_doc = "alpha beta gamma delta epsilon zeta"
    assert find_chunk_span("beta gamma delta", norm_doc) == [(6, 22)]
    # Fallback when minor prefix/suffix differs
    spans = find_chunk_span("alpha beta gamma delta extra", norm_doc)
    assert spans and spans[0][0] == 0


def test_evaluate_case_matches_threshold_and_overlapping_windows() -> None:
    doc_text = "Intro words. Alpha beta gamma delta epsilon zeta eta theta. Outro words."
    doc_texts = {"/docs/a.md": doc_text}
    # Evidence quote is 44 chars: "Alpha beta gamma delta epsilon zeta eta theta"
    quote = "Alpha beta gamma delta epsilon zeta eta theta"
    case = EvalCase(
        id="q1",
        query="What is alpha?",
        query_class="factual",
        evidence=[Evidence(source="a.md", quote=quote)],
    )

    # Chunk 1 covers first ~60% of quote, Chunk 2 overlaps and covers last ~60%
    c1 = _chunk(
        "c1", "d1", "/docs/a.md", "Intro words. Alpha beta gamma delta epsilon", score=0.9, tok=8
    )
    c2 = _chunk(
        "c2", "d1", "/docs/a.md", "delta epsilon zeta eta theta. Outro words.", score=0.8, tok=8
    )

    # At hit_threshold=0.5, both chunks cover >=50% -> both match!
    res = evaluate_case_matches(case, [c1, c2], doc_texts, hit_threshold=0.5)
    assert res.matched_evidence_indices_per_chunk == [{0}, {0}]
    assert res.total_evidence == 1
    assert res.matched_evidence_union == {0}
    assert res.token_recall is not None and 0.95 <= res.token_recall <= 1.0
    assert res.token_precision is not None and 0.0 < res.token_precision <= 1.0
    assert res.token_iou is not None and 0.0 < res.token_iou <= 1.0

    # At hit_threshold=0.9, neither chunk hits 90%, yet union token recall stays ~1.0
    strict_res = evaluate_case_matches(case, [c1, c2], doc_texts, hit_threshold=0.9)
    assert strict_res.matched_evidence_indices_per_chunk == [set(), set()]
    assert strict_res.matched_evidence_union == set()
    assert strict_res.token_recall is not None and 0.95 <= strict_res.token_recall <= 1.0


def test_evaluate_case_matches_doc_only_skips_token_overlap() -> None:
    doc_texts = {"/docs/a.md": "Some content in doc a."}
    case = EvalCase(
        id="q1",
        query="What is in a?",
        query_class="factual",
        evidence=[Evidence(source="a.md", quote=None)],
    )
    c1 = _chunk("c1", "d1", "/docs/a.md", "Some content", score=0.9, tok=3)
    res = evaluate_case_matches(case, [c1], doc_texts, hit_threshold=0.5)
    assert res.matched_evidence_indices_per_chunk == [{0}]
    assert res.token_recall is None
    assert res.token_precision is None
    assert res.token_iou is None


def test_evaluate_case_matches_multi_evidence_and_repeated_phrase() -> None:
    doc_texts = {
        "/docs/a.md": "First section: use retry. Second section: use retry with backoff.",
        "/docs/b.md": "Third fact: Qdrant stores vectors.",
    }
    case = EvalCase(
        id="q_multi",
        query="How do retries and storage work?",
        query_class="multi_hop",
        evidence=[
            Evidence(source="a.md", quote="use retry with backoff"),
            Evidence(source="b.md", quote="Qdrant stores vectors"),
        ],
    )
    c1 = _chunk(
        "c1", "d1", "/docs/a.md", "Second section: use retry with backoff.", score=0.9, tok=8
    )
    c2 = _chunk("c2", "d2", "/docs/b.md", "Third fact: Qdrant stores vectors.", score=0.8, tok=6)
    res = evaluate_case_matches(case, [c1, c2], doc_texts, hit_threshold=0.5)
    assert res.matched_evidence_indices_per_chunk == [{0}, {1}]
    assert res.matched_evidence_union == {0, 1}
    assert res.token_recall == 1.0


def test_compute_evidence_split_rate() -> None:
    def _core_chunk(cid: str, text: str) -> Chunk:
        return Chunk(
            chunk_id=cid,
            doc_id="d1",
            pos_key=cid,
            text=text,
            content_hash=cid,
            strategy="fixed",
            strategy_version="fixed:0.1",
            chunk_index=0,
            source="/docs/a.md",
        )

    corpus = EvalCorpus(
        chunks=[
            _core_chunk("c1", "Part one of the answer"),
            _core_chunk("c2", "and part two of the answer."),
            _core_chunk("c3", "Complete intact answer in one chunk."),
        ],
        doc_texts={
            "/docs/a.md": (
                "Part one of the answer and part two of the answer.\n\n"
                "Complete intact answer in one chunk."
            )
        },
        doc_chunks={
            "/docs/a.md": [
                _core_chunk("c1", "Part one of the answer"),
                _core_chunk("c2", "and part two of the answer."),
                _core_chunk("c3", "Complete intact answer in one chunk."),
            ]
        },
    )
    cases = [
        EvalCase(
            id="split",
            query="Q1",
            query_class="factual",
            evidence=[
                Evidence(source="a.md", quote="Part one of the answer and part two of the answer.")
            ],
        ),
        EvalCase(
            id="intact",
            query="Q2",
            query_class="factual",
            evidence=[Evidence(source="a.md", quote="Complete intact answer in one chunk.")],
        ),
        EvalCase(
            id="doc_only",
            query="Q3",
            query_class="factual",
            evidence=[Evidence(source="a.md", quote=None)],
        ),
    ]
    # 1 out of 2 quoted evidence items is split -> 0.5
    assert compute_evidence_split_rate(cases, corpus) == 0.5
