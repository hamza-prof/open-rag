"""Phase 2A retrieval and chunking evaluation package."""

from __future__ import annotations

from open_rag.eval.cache import CachedEmbedder, SQLiteEvalCache
from open_rag.eval.config import EvalSweepConfig, load_eval_config
from open_rag.eval.dataset import (
    DatasetError,
    DatasetValidationError,
    ValidationIssue,
    ValidationReport,
    filter_dataset,
    load_dataset,
    normalize_for_match,
    save_dataset,
    validate_dataset,
)
from open_rag.eval.drafter import draft_dataset
from open_rag.eval.evaluator import RetrievalEvaluator
from open_rag.eval.gate import EvalGateError, assert_eval_passes
from open_rag.eval.report import (
    compare_reports,
    format_compare_terminal,
    format_markdown_report,
    format_terminal_report,
    load_report_json,
    save_report_json,
)
from open_rag.eval.retrievers import InMemoryRetriever, LiveStoreRetriever
from open_rag.eval.runner import parse_eval_model_spec, run_eval
from open_rag.eval.types import (
    CaseScore,
    CompareReport,
    EvalCase,
    EvalCorpus,
    EvalDataset,
    EvalReport,
    EvalRetriever,
    Evidence,
    MetricCI,
    PairedComparison,
    RetrievedChunk,
    SetupResult,
)

__all__ = [
    "CachedEmbedder",
    "CaseScore",
    "CompareReport",
    "DatasetError",
    "DatasetValidationError",
    "EvalCase",
    "EvalCorpus",
    "EvalDataset",
    "EvalGateError",
    "EvalReport",
    "EvalRetriever",
    "EvalSweepConfig",
    "Evidence",
    "InMemoryRetriever",
    "LiveStoreRetriever",
    "MetricCI",
    "PairedComparison",
    "RetrievalEvaluator",
    "RetrievedChunk",
    "SQLiteEvalCache",
    "SetupResult",
    "ValidationIssue",
    "ValidationReport",
    "assert_eval_passes",
    "compare_reports",
    "draft_dataset",
    "filter_dataset",
    "format_compare_terminal",
    "format_markdown_report",
    "format_terminal_report",
    "load_dataset",
    "load_eval_config",
    "load_report_json",
    "normalize_for_match",
    "parse_eval_model_spec",
    "run_eval",
    "save_dataset",
    "save_report_json",
    "validate_dataset",
]
