"""Exact text-span matching, merged-interval token overlap, and evidence split rate."""

from __future__ import annotations

import difflib
from dataclasses import dataclass

from open_rag.chunkers.base import _count_tokens
from open_rag.core import ParsedDocument
from open_rag.eval.dataset import normalize_for_match, resolve_doc_source
from open_rag.eval.types import EvalCase, EvalCorpus, RetrievedChunk

__all__ = [
    "CaseMatchResult",
    "compute_evidence_split_rate",
    "corpus_doc_text",
    "evaluate_case_matches",
    "find_chunk_span",
    "merge_intervals",
]


@dataclass(frozen=True, slots=True)
class CaseMatchResult:
    """Span-match results for one ``EvalCase`` across a list of retrieved chunks."""

    matched_evidence_indices_per_chunk: list[set[int]]
    total_evidence: int
    matched_evidence_union: set[int]
    token_recall: float | None
    token_precision: float | None
    token_iou: float | None


def corpus_doc_text(parsed: ParsedDocument) -> str:
    """Build canonical document text matching chunker element joining (``\\n\\n``)."""
    return "\n\n".join(el.text for el in parsed.elements if el.text.strip())


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent ``[start, end)`` intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _find_all_occurrences(needle: str, haystack: str) -> list[tuple[int, int]]:
    if not needle or not haystack:
        return []
    out: list[tuple[int, int]] = []
    start = 0
    step = max(1, len(needle))
    while True:
        idx = haystack.find(needle, start)
        if idx == -1:
            break
        out.append((idx, idx + len(needle)))
        start = idx + step
    return out


def find_chunk_span(chunk_text: str, norm_doc: str) -> list[tuple[int, int]]:
    """Locate normalized ``chunk_text`` span(s) inside ``norm_doc``."""
    norm_chunk = normalize_for_match(chunk_text)
    if not norm_chunk or not norm_doc:
        return []
    exact = _find_all_occurrences(norm_chunk, norm_doc)
    if exact:
        return exact

    # Fast anchor-window fallback: locate a mid/head/tail probe in O(N) via str.find and
    # run SequenceMatcher only inside the local neighborhood instead of the full paper.
    clen = len(norm_chunk)
    probe_len = min(48, max(12, clen // 3))
    anchors: list[int] = []
    for offset in (0, max(0, (clen - probe_len) // 2), max(0, clen - probe_len)):
        probe = norm_chunk[offset : offset + probe_len]
        if len(probe) >= 12:
            pos = norm_doc.find(probe)
            if pos != -1:
                anchors.append(pos - offset)
                break

    if anchors:
        win_start = max(0, anchors[0] - 128)
        win_end = min(len(norm_doc), anchors[0] + clen + 128)
        window = norm_doc[win_start:win_end]
        matcher = difflib.SequenceMatcher(None, window, norm_chunk, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        if blocks:
            best = max(blocks, key=lambda b: b.size)
            if best.size >= min(12, clen):
                return [(win_start + best.a, win_start + best.a + best.size)]

    # Last-resort full fallback only for short documents where SequenceMatcher is cheap
    if len(norm_doc) <= 4000:
        matcher = difflib.SequenceMatcher(None, norm_doc, norm_chunk, autojunk=False)
        blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]
        if blocks:
            best = max(blocks, key=lambda b: b.size)
            if best.size >= min(12, clen):
                return [(best.a, best.a + best.size)]
    return []


def _interval_overlap_chars(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def _best_quote_span_for_chunks(
    quote_spans: list[tuple[int, int]],
    chunk_spans: list[tuple[int, int]],
) -> tuple[int, int] | None:
    if not quote_spans:
        return None
    if len(quote_spans) == 1 or not chunk_spans:
        return quote_spans[0]
    best_q = quote_spans[0]
    best_overlap = -1
    for qs in quote_spans:
        total = sum(_interval_overlap_chars(qs, cs) for cs in chunk_spans)
        if total > best_overlap:
            best_overlap = total
            best_q = qs
    return best_q


def _direct_quote_overlap_fraction(norm_quote: str, norm_chunk: str) -> float:
    if not norm_quote or not norm_chunk:
        return 0.0
    if norm_quote in norm_chunk:
        return 1.0
    matcher = difflib.SequenceMatcher(None, norm_quote, norm_chunk, autojunk=False)
    matched = sum(b.size for b in matcher.get_matching_blocks())
    return matched / len(norm_quote)


def evaluate_case_matches(
    case: EvalCase,
    retrieved: list[RetrievedChunk],
    doc_texts: dict[str, str],
    *,
    hit_threshold: float = 0.5,
    norm_docs: dict[str, str] | None = None,
    span_cache: dict[tuple[str, str], list[tuple[int, int]]] | None = None,
) -> CaseMatchResult:
    """Match ``retrieved`` chunks against ``case.evidence`` using exact span overlap."""
    nd_map: dict[str, str] = norm_docs if norm_docs is not None else {}

    def _norm_doc(doc_key: str) -> str:
        cached = nd_map.get(doc_key)
        if cached is None:
            cached = normalize_for_match(doc_texts[doc_key])
            nd_map[doc_key] = cached
        return cached

    # Resolve each retrieved chunk's source against doc_texts
    chunk_resolved_docs: list[str | None] = []
    chunk_spans_per_chunk: list[list[tuple[int, int]]] = []
    for ch in retrieved:
        resolved, _err = (
            resolve_doc_source(ch.source, doc_texts) if doc_texts else (ch.source, None)
        )
        chunk_resolved_docs.append(resolved)
        if resolved is not None and resolved in doc_texts:
            cache_key = (resolved, ch.chunk_id)
            if span_cache is not None and cache_key in span_cache:
                spans = span_cache[cache_key]
            else:
                spans = find_chunk_span(ch.text, _norm_doc(resolved))
                if span_cache is not None:
                    span_cache[cache_key] = spans
            chunk_spans_per_chunk.append(spans)
        else:
            chunk_spans_per_chunk.append([])

    # Resolve each evidence item and locate all quote occurrences in norm_doc
    ev_resolved: list[str | None] = []
    ev_norm_quotes: list[str | None] = []
    ev_quote_spans: list[list[tuple[int, int]]] = []
    for ev in case.evidence:
        res_doc, _err = resolve_doc_source(ev.source, doc_texts) if doc_texts else (ev.source, None)
        ev_resolved.append(res_doc)
        if ev.quote is None:
            ev_norm_quotes.append(None)
            ev_quote_spans.append([])
        else:
            nq = normalize_for_match(ev.quote)
            ev_norm_quotes.append(nq)
            if res_doc is not None and res_doc in doc_texts:
                ev_quote_spans.append(_find_all_occurrences(nq, _norm_doc(res_doc)))
            else:
                ev_quote_spans.append([])

    # Per-chunk evidence hit set
    per_chunk_hits: list[set[int]] = [set() for _ in retrieved]
    for ci, ch in enumerate(retrieved):
        c_doc = chunk_resolved_docs[ci]
        c_spans = chunk_spans_per_chunk[ci]
        norm_ch = normalize_for_match(ch.text)
        for ei, _ev in enumerate(case.evidence):
            e_doc = ev_resolved[ei]
            if c_doc is None or e_doc is None or c_doc != e_doc:
                continue
            quote_opt = ev_norm_quotes[ei]
            if quote_opt is None:
                per_chunk_hits[ci].add(ei)
                continue
            q_spans = ev_quote_spans[ei]
            if q_spans and c_spans:
                best_frac = max(
                    _interval_overlap_chars(qs, cs) / len(quote_opt)
                    for qs in q_spans
                    for cs in c_spans
                )
            else:
                best_frac = _direct_quote_overlap_fraction(quote_opt, norm_ch)
            if best_frac >= hit_threshold:
                per_chunk_hits[ci].add(ei)

    matched_union = set().union(*per_chunk_hits) if per_chunk_hits else set()

    # Token-level overlap over merged chunk intervals (only when at least one evidence has a quote)
    quoted_indices = [i for i, nq in enumerate(ev_norm_quotes) if nq]
    if not quoted_indices or not doc_texts:
        return CaseMatchResult(
            matched_evidence_indices_per_chunk=per_chunk_hits,
            total_evidence=len(case.evidence),
            matched_evidence_union=matched_union,
            token_recall=None,
            token_precision=None,
            token_iou=None,
        )

    # Group merged retrieved intervals per resolved document
    spans_by_doc: dict[str, list[tuple[int, int]]] = {}
    unaligned_tokens = 0
    for ci, ch in enumerate(retrieved):
        c_doc = chunk_resolved_docs[ci]
        c_spans = chunk_spans_per_chunk[ci]
        if c_doc is not None and c_spans:
            spans_by_doc.setdefault(c_doc, []).append(c_spans[0])
        else:
            unaligned_tokens += max(0, ch.token_count)

    merged_by_doc = {doc: merge_intervals(iv) for doc, iv in spans_by_doc.items()}

    total_retrieved_tokens = unaligned_tokens
    for doc, intervals in merged_by_doc.items():
        nd = _norm_doc(doc)
        for s, e in intervals:
            total_retrieved_tokens += _count_tokens(nd[s:e])

    total_ev_tokens = 0
    matched_ev_tokens = 0
    for ei in quoted_indices:
        quote_text = ev_norm_quotes[ei]
        assert quote_text is not None
        ev_toks = _count_tokens(quote_text)
        total_ev_tokens += ev_toks
        e_doc = ev_resolved[ei]
        q_spans = ev_quote_spans[ei]
        if e_doc is None or e_doc not in merged_by_doc or not q_spans:
            continue
        doc_intervals = merged_by_doc[e_doc]
        target_q = _best_quote_span_for_chunks(q_spans, doc_intervals)
        if target_q is None:
            continue
        nd = _norm_doc(e_doc)
        qs, qe = target_q
        ov_toks = 0
        for ms, me in doc_intervals:
            os_ = max(ms, qs)
            oe_ = min(me, qe)
            if os_ < oe_:
                ov_toks += _count_tokens(nd[os_:oe_])
        matched_ev_tokens += min(ev_toks, ov_toks)

    if total_ev_tokens == 0:
        tok_recall: float | None = 0.0
        tok_precision: float | None = 0.0
        tok_iou: float | None = 0.0
    else:
        tok_recall = min(1.0, matched_ev_tokens / total_ev_tokens)
        tok_precision = (
            min(1.0, matched_ev_tokens / total_retrieved_tokens)
            if total_retrieved_tokens > 0
            else 0.0
        )
        denom = total_ev_tokens + total_retrieved_tokens - matched_ev_tokens
        tok_iou = min(1.0, matched_ev_tokens / denom) if denom > 0 else 0.0

    return CaseMatchResult(
        matched_evidence_indices_per_chunk=per_chunk_hits,
        total_evidence=len(case.evidence),
        matched_evidence_union=matched_union,
        token_recall=tok_recall,
        token_precision=tok_precision,
        token_iou=tok_iou,
    )


def compute_evidence_split_rate(cases: list[EvalCase], corpus: EvalCorpus) -> float | None:
    """Share of quoted evidence items split across 2+ chunks (not intact in any single chunk)."""
    total = 0
    split = 0
    norm_chunks_by_doc: dict[str, list[str]] = {}
    for case in cases:
        for ev in case.evidence:
            if ev.quote is None:
                continue
            nq = normalize_for_match(ev.quote)
            if not nq:
                continue
            resolved, _err = resolve_doc_source(ev.source, corpus.doc_texts)
            if resolved is None:
                continue
            total += 1
            norm_chunks = norm_chunks_by_doc.get(resolved)
            if norm_chunks is None:
                chunks = corpus.doc_chunks.get(resolved, [])
                norm_chunks = [normalize_for_match(c.text) for c in chunks]
                norm_chunks_by_doc[resolved] = norm_chunks
            intact = any(nq in nc for nc in norm_chunks)
            if not intact:
                split += 1
    if total == 0:
        return None
    return split / total
