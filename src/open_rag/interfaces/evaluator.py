"""Evaluator interface — score a configured retriever against a golden dataset."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from open_rag.eval.types import EvalCorpus, EvalDataset, EvalMode, EvalRetriever, SetupResult
from open_rag.interfaces._abc import enforce_overrides

__all__ = ["Evaluator", "EvaluatorProtocol"]


class Evaluator(ABC):
    """Internal ABC for evaluators. Built-in evaluators subclass this."""

    @property
    @abstractmethod
    def evaluator_name(self) -> str: ...

    @property
    @abstractmethod
    def evaluator_version(self) -> str: ...

    @abstractmethod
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
    ) -> SetupResult: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, Evaluator, ("evaluator_name", "evaluator_version", "evaluate"))


@runtime_checkable
class EvaluatorProtocol(Protocol):
    """Public structural protocol — third-party evaluators satisfy this without the ABC."""

    @property
    def evaluator_name(self) -> str: ...

    @property
    def evaluator_version(self) -> str: ...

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
    ) -> SetupResult: ...
