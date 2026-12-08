"""Evaluator contract suite (Phase 2A). Every evaluator plugin must pass ``EvaluatorContract``."""

from __future__ import annotations

import pytest

from open_rag.eval.types import EvalCase, EvalDataset, Evidence, RetrievedChunk, SetupResult
from open_rag.interfaces.evaluator import EvaluatorProtocol


class _ContractRetriever:
    async def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="c1",
                doc_id="d1",
                source="doc.md",
                text="OpenRAG uses deterministic chunk IDs.",
                score=0.95,
                token_count=8,
            )
        ][:top_k]


class EvaluatorContract:
    """Shared assertions for any ``Evaluator``. Subclass + override ``evaluator``."""

    @pytest.fixture
    def evaluator(self):  # noqa: ANN202
        raise NotImplementedError

    @pytest.fixture
    def sample_dataset(self) -> EvalDataset:
        return EvalDataset(
            cases=[
                EvalCase(
                    id="q1",
                    query="How are chunk IDs generated?",
                    query_class="factual",
                    evidence=[Evidence(source="doc.md", quote="deterministic chunk IDs")],
                )
            ],
            dataset_hash="hash-1",
        )

    def test_satisfies_protocol(self, evaluator):
        assert isinstance(evaluator, EvaluatorProtocol)

    def test_identity_nonempty(self, evaluator):
        assert evaluator.evaluator_name
        assert evaluator.evaluator_version

    async def test_evaluate_returns_setup_result(self, evaluator, sample_dataset):
        res = await evaluator.evaluate(sample_dataset, _ContractRetriever(), setup_id="contract")
        assert isinstance(res, SetupResult)
        assert res.setup_id == "contract"
        assert len(res.cases) == 1

    async def test_evaluate_empty_dataset_returns_empty_cases(self, evaluator):
        empty = EvalDataset(cases=[], dataset_hash="empty")
        res = await evaluator.evaluate(empty, _ContractRetriever(), setup_id="empty")
        assert isinstance(res, SetupResult)
        assert res.cases == []


@pytest.mark.contract
class TestFakeEvaluatorContract(EvaluatorContract):
    @pytest.fixture
    def evaluator(self):
        from open_rag.config.models import FakeEvaluatorConfig
        from tests.contracts.fakes import FakeEvaluator

        return FakeEvaluator(FakeEvaluatorConfig())


@pytest.mark.contract
class TestRetrievalEvaluatorContract(EvaluatorContract):
    @pytest.fixture
    def evaluator(self):
        from open_rag.config.models import RetrievalEvaluatorConfig
        from open_rag.eval.evaluator import RetrievalEvaluator

        return RetrievalEvaluator(RetrievalEvaluatorConfig(bootstrap_samples=20))
