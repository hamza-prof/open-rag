"""``RetrievalEvaluator`` — deterministic retrieval + chunk-quality evaluator plugin."""

from __future__ import annotations

from pydantic import BaseModel

from open_rag.config.models import RetrievalEvaluatorConfig
from open_rag.eval.matching import compute_evidence_split_rate, evaluate_case_matches
from open_rag.eval.metrics import (
    bootstrap_ci,
    hit_rate,
    mrr,
    ndcg,
    precision,
    recall,
    select_by_token_budget,
)
from open_rag.eval.types import (
    CaseScore,
    EvalCorpus,
    EvalDataset,
    EvalMode,
    EvalRetriever,
    MetricCI,
    SetupResult,
)
from open_rag.interfaces.evaluator import Evaluator
from open_rag.registry.registry import register

__all__ = ["RetrievalEvaluator"]

_FETCH_FLOOR = 50
_METRIC_NAMES = ("hit_rate", "recall", "precision", "mrr", "ndcg")


@register("evaluator", "retrieval", config_model=RetrievalEvaluatorConfig)
class RetrievalEvaluator(Evaluator):
    """Scores retrieval quality at equal token budget and fixed ``k``, plus chunk metrics."""

    __config_model__: type[BaseModel] = RetrievalEvaluatorConfig

    def __init__(self, cfg: RetrievalEvaluatorConfig) -> None:
        self._cfg = cfg

    @property
    def evaluator_name(self) -> str:
        return "retrieval"

    @property
    def evaluator_version(self) -> str:
        return "retrieval:0.1"

    async def evaluate(
        self,
        dataset: EvalDataset,
        retriever: EvalRetriever,
        *,
        corpus: EvalCorpus | None = None,
        setup_id: str = "default",
        chunker: str = "",
        chunk_size: int | None = None,
        overlap: int | None = None,
        embed_model: str = "",
        embed_dims: int = 0,
        mode: EvalMode = "in_memory",
        num_chunks: int = 0,
        avg_chunk_tokens: float = 0.0,
        duration_s: float = 0.0,
        cache_hits: int = 0,
        cache_misses: int = 0,
    ) -> SetupResult:
        k_values = sorted(set(self._cfg.k_values))
        fetch_k = max(max(k_values), _FETCH_FLOOR)
        doc_texts = corpus.doc_texts if corpus is not None else {}
        norm_docs_cache: dict[str, str] = {}
        span_cache: dict[tuple[str, str], list[tuple[int, int]]] = {}

        case_scores: list[CaseScore] = []
        for case in dataset.cases:
            candidates = await retriever.retrieve(case.query, top_k=fetch_k)
            budget_chunks = select_by_token_budget(candidates, self._cfg.token_budget)
            b_match = evaluate_case_matches(
                case,
                budget_chunks,
                doc_texts,
                hit_threshold=self._cfg.hit_threshold,
                norm_docs=norm_docs_cache,
                span_cache=span_cache,
            )

            k_scores: dict[int, dict[str, float]] = {}
            for k in k_values:
                k_chunks = candidates[:k]
                k_match = evaluate_case_matches(
                    case,
                    k_chunks,
                    doc_texts,
                    hit_threshold=self._cfg.hit_threshold,
                    norm_docs=norm_docs_cache,
                    span_cache=span_cache,
                )
                k_scores[k] = {
                    "hit_rate": hit_rate(k_match.matched_evidence_indices_per_chunk),
                    "recall": recall(
                        k_match.matched_evidence_indices_per_chunk, k_match.total_evidence
                    ),
                    "precision": precision(k_match.matched_evidence_indices_per_chunk),
                    "mrr": mrr(k_match.matched_evidence_indices_per_chunk),
                    "ndcg": ndcg(
                        k_match.matched_evidence_indices_per_chunk, k_match.total_evidence
                    ),
                }

            case_scores.append(
                CaseScore(
                    case_id=case.id,
                    query_class=case.query_class,
                    query=case.query,
                    budget_hit=hit_rate(b_match.matched_evidence_indices_per_chunk),
                    budget_recall=recall(
                        b_match.matched_evidence_indices_per_chunk, b_match.total_evidence
                    ),
                    budget_precision=precision(b_match.matched_evidence_indices_per_chunk),
                    budget_mrr=mrr(b_match.matched_evidence_indices_per_chunk),
                    budget_ndcg=ndcg(
                        b_match.matched_evidence_indices_per_chunk, b_match.total_evidence
                    ),
                    budget_token_recall=b_match.token_recall,
                    budget_token_precision=b_match.token_precision,
                    budget_token_iou=b_match.token_iou,
                    k_scores=k_scores,
                    retrieved_sources=[c.source for c in budget_chunks],
                    top_score=candidates[0].score if candidates else None,
                )
            )

        n_boot = self._cfg.bootstrap_samples
        seed = self._cfg.seed

        budget_metrics: dict[str, MetricCI] = {
            "hit_rate": bootstrap_ci([c.budget_hit for c in case_scores], n_boot=n_boot, seed=seed),
            "recall": bootstrap_ci(
                [c.budget_recall for c in case_scores], n_boot=n_boot, seed=seed
            ),
            "precision": bootstrap_ci(
                [c.budget_precision for c in case_scores], n_boot=n_boot, seed=seed
            ),
            "mrr": bootstrap_ci([c.budget_mrr for c in case_scores], n_boot=n_boot, seed=seed),
            "ndcg": bootstrap_ci([c.budget_ndcg for c in case_scores], n_boot=n_boot, seed=seed),
        }

        k_metrics: dict[int, dict[str, MetricCI]] = {}
        for k in k_values:
            k_metrics[k] = {
                m: bootstrap_ci(
                    [c.k_scores[k][m] for c in case_scores],
                    n_boot=n_boot,
                    seed=seed,
                )
                for m in _METRIC_NAMES
            }

        chunk_metrics: dict[str, MetricCI] = {}
        tok_recalls = [
            c.budget_token_recall for c in case_scores if c.budget_token_recall is not None
        ]
        tok_precs = [
            c.budget_token_precision for c in case_scores if c.budget_token_precision is not None
        ]
        tok_ious = [c.budget_token_iou for c in case_scores if c.budget_token_iou is not None]
        if tok_recalls:
            chunk_metrics["token_recall"] = bootstrap_ci(tok_recalls, n_boot=n_boot, seed=seed)
            chunk_metrics["token_precision"] = bootstrap_ci(tok_precs, n_boot=n_boot, seed=seed)
            chunk_metrics["token_iou"] = bootstrap_ci(tok_ious, n_boot=n_boot, seed=seed)

        split_rate = (
            compute_evidence_split_rate(dataset.cases, corpus)
            if (corpus is not None and mode == "in_memory" and corpus.doc_chunks)
            else None
        )

        # Per-query-class breakdown
        by_class: dict[str, list[CaseScore]] = {}
        for cs in case_scores:
            by_class.setdefault(cs.query_class, []).append(cs)
        per_class: dict[str, dict[str, float]] = {}
        for qclass, items in sorted(by_class.items()):
            n = len(items)
            per_class[qclass] = {
                "count": float(n),
                "hit_rate": sum(i.budget_hit for i in items) / n,
                "recall": sum(i.budget_recall for i in items) / n,
                "precision": sum(i.budget_precision for i in items) / n,
                "mrr": sum(i.budget_mrr for i in items) / n,
                "ndcg": sum(i.budget_ndcg for i in items) / n,
            }

        return SetupResult(
            setup_id=setup_id,
            chunker=chunker,
            chunk_size=chunk_size,
            overlap=overlap,
            embed_model=embed_model,
            embed_dims=embed_dims,
            mode=mode,
            num_chunks=num_chunks,
            avg_chunk_tokens=avg_chunk_tokens,
            token_budget=self._cfg.token_budget,
            k_values=k_values,
            budget_metrics=budget_metrics,
            k_metrics=k_metrics,
            chunk_metrics=chunk_metrics,
            evidence_split_rate=split_rate,
            per_class=per_class,
            cases=case_scores,
            duration_s=duration_s,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )
