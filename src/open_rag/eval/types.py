"""Phase 2A evaluation domain models (frozen stdlib dataclasses + cached TypeAdapter JSON codec)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import TypeAdapter

from open_rag.core.types import Chunk

__all__ = [
    "CaseScore",
    "CompareReport",
    "EvalCase",
    "EvalCorpus",
    "EvalDataset",
    "EvalReport",
    "EvalRetriever",
    "Evidence",
    "MetricCI",
    "PairedComparison",
    "RetrievedChunk",
    "SetupResult",
    "from_json",
    "to_json",
]

CaseStatus = Literal["draft", "reviewed"]
EvalMode = Literal["in_memory", "live"]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Evidence:
    """One ground-truth evidence reference: relative/basename path + optional verbatim quote."""

    source: str
    quote: str | None = None


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One golden evaluation question with query class, evidence, and review status."""

    id: str
    query: str
    query_class: str
    evidence: list[Evidence]
    status: CaseStatus = "reviewed"
    notes: str | None = None


@dataclass(frozen=True, slots=True)
class EvalDataset:
    """A loaded golden evaluation dataset with its deterministic SHA-256 hash."""

    cases: list[EvalCase]
    dataset_hash: str
    version: str = "1"


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One retrieved passage returned by an ``EvalRetriever``."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    score: float
    token_count: int
    section: str | None = None


@dataclass(frozen=True, slots=True)
class MetricCI:
    """Mean metric value with deterministic 95% bootstrap confidence interval."""

    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True, slots=True)
class CaseScore:
    """Per-question evaluation scores at the token budget and each configured k."""

    case_id: str
    query_class: str
    query: str
    budget_hit: float
    budget_recall: float
    budget_precision: float
    budget_mrr: float
    budget_ndcg: float
    budget_token_recall: float | None
    budget_token_precision: float | None
    budget_token_iou: float | None
    k_scores: dict[int, dict[str, float]] = field(default_factory=dict)
    retrieved_sources: list[str] = field(default_factory=list)
    top_score: float | None = None


@dataclass(frozen=True, slots=True)
class SetupResult:
    """Complete evaluation summary for one pipeline setup (chunker × size × embedder)."""

    setup_id: str
    chunker: str
    chunk_size: int | None
    overlap: int | None
    embed_model: str
    embed_dims: int
    mode: EvalMode
    num_chunks: int
    avg_chunk_tokens: float
    token_budget: int
    k_values: list[int]
    budget_metrics: dict[str, MetricCI]
    k_metrics: dict[int, dict[str, MetricCI]]
    chunk_metrics: dict[str, MetricCI]
    evidence_split_rate: float | None
    per_class: dict[str, dict[str, float]]
    cases: list[CaseScore]
    duration_s: float
    cache_hits: int = 0
    cache_misses: int = 0


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Top-level report emitted by an evaluation sweep."""

    report_id: str
    created_at: str
    dataset_hash: str
    num_cases: int
    setups: list[SetupResult]
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Paired bootstrap comparison of one metric between two setups (B - A)."""

    metric: str
    setup_a: str
    setup_b: str
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool


@dataclass(frozen=True, slots=True)
class CompareReport:
    """Full A/B comparison across two ``SetupResult`` runs."""

    setup_a: str
    setup_b: str
    comparisons: list[PairedComparison]
    per_class_deltas: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvalCorpus:
    """Parsed and chunked corpus context passed to evaluators in in-memory mode."""

    chunks: list[Chunk]
    doc_texts: dict[str, str]
    doc_chunks: dict[str, list[Chunk]]


@runtime_checkable
class EvalRetriever(Protocol):
    """Async retriever abstraction used by ``Evaluator`` (in-memory or live store)."""

    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]: ...


_adapters: dict[type, TypeAdapter[Any]] = {}


def _adapter(t: type[T]) -> TypeAdapter[T]:
    cached = _adapters.get(t)
    if cached is None:
        cached = TypeAdapter(t)
        _adapters[t] = cached
    return cached


def to_json(obj: T, t: type[T]) -> str:
    """Serialize ``obj`` (of type ``t``) to a JSON string."""
    return _adapter(t).dump_json(obj, indent=2).decode("utf-8")


def from_json(t: type[T], data: str) -> T:
    """Deserialize ``data`` into an instance of ``t``."""
    return _adapter(t).validate_json(data)
