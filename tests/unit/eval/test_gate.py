"""Unit tests for the pytest regression gate and Phase 2A exit-gate scenario."""

from __future__ import annotations

from pathlib import Path

import pytest

from open_rag.config.models import FakeEmbedderConfig
from open_rag.config.settings import load_settings
from open_rag.core import Vector
from open_rag.eval.config import EvalSweepConfig
from open_rag.eval.dataset import save_dataset
from open_rag.eval.gate import EvalGateError, assert_eval_passes
from open_rag.eval.report import save_report_json
from open_rag.eval.runner import run_eval
from open_rag.eval.types import EvalCase, EvalDataset, Evidence, MetricCI, SetupResult
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeEmbedder, register_fakes


def _setup(
    setup_id: str,
    *,
    hit: float = 0.9,
    mrr: float = 0.85,
    ndcg: float = 0.85,
    recall: float = 0.9,
    split_rate: float | None = 0.0,
    per_class: dict[str, dict[str, float]] | None = None,
) -> SetupResult:
    return SetupResult(
        setup_id=setup_id,
        chunker="recursive",
        chunk_size=256,
        overlap=32,
        embed_model="m:1",
        embed_dims=8,
        mode="in_memory",
        num_chunks=10,
        avg_chunk_tokens=50.0,
        token_budget=2048,
        k_values=[5],
        budget_metrics={
            "hit_rate": MetricCI(hit, hit, hit),
            "recall": MetricCI(recall, recall, recall),
            "precision": MetricCI(0.5, 0.5, 0.5),
            "mrr": MetricCI(mrr, mrr, mrr),
            "ndcg": MetricCI(ndcg, ndcg, ndcg),
        },
        k_metrics={5: {"hit_rate": MetricCI(hit, hit, hit)}},
        chunk_metrics={"token_recall": MetricCI(0.9, 0.9, 0.9)},
        evidence_split_rate=split_rate,
        per_class=per_class or {"factual": {"hit_rate": hit, "mrr": mrr}},
        cases=[],
        duration_s=0.1,
    )


def test_assert_eval_passes_floors_split_rate_per_class_and_baseline(tmp_path: Path) -> None:
    good = _setup("good")
    assert_eval_passes(
        good,
        min_hit_rate=0.8,
        min_mrr=0.8,
        min_ndcg=0.8,
        max_split_rate=0.1,
        per_class_floors={"factual": {"hit_rate": 0.85}},
        baseline=_setup("base", hit=0.91, mrr=0.86, ndcg=0.86),
        max_drop=0.05,
    )

    with pytest.raises(EvalGateError, match="hit_rate"):
        assert_eval_passes(_setup("bad", hit=0.4), min_hit_rate=0.8)

    with pytest.raises(EvalGateError, match="evidence_split_rate"):
        assert_eval_passes(_setup("split", split_rate=0.5), max_split_rate=0.2)

    with pytest.raises(EvalGateError, match="factual"):
        assert_eval_passes(
            _setup("cls_bad", per_class={"factual": {"hit_rate": 0.3}}),
            per_class_floors={"factual": {"hit_rate": 0.7}},
        )

    baseline_file = tmp_path / "base.json"
    from open_rag.eval.types import EvalReport

    save_report_json(
        EvalReport(
            report_id="r1",
            created_at="2026-12-08T00:00:00Z",
            dataset_hash="h",
            num_cases=1,
            setups=[_setup("base", mrr=0.9)],
        ),
        baseline_file,
    )
    with pytest.raises(EvalGateError, match="dropped"):
        assert_eval_passes(_setup("regressed", mrr=0.75), baseline=baseline_file, max_drop=0.05)


class _ExitGateEmbedder(FakeEmbedder):
    """Deterministic keyword-projection embedder simulating two embedding models."""

    _WORDS = ("qdrant", "sqlite", "docling", "chunk", "retry", "manifest", "vector", "table")

    async def embed(self, texts: list[str]) -> list[Vector]:
        weight = 2.0 if "strong" in self.model_version else 1.0
        out: list[Vector] = []
        for t in texts:
            low = t.lower()
            vals = [float(low.count(w)) * weight for w in self._WORDS[: self.dim - 1]]
            while len(vals) < self.dim - 1:
                vals.append(0.0)
            vals.append(0.01)
            out.append(
                Vector(
                    chunk_id="", values=vals, embed_dims=self.dim, embed_model=self.model_version
                )
            )
        return out


async def test_phase_2a_exit_gate_deliberately_worsened_chunker_fails_gate(tmp_path: Path) -> None:
    """Exit gate: >=2 chunkers x >=2 models, worsened tiny chunker fails regression gate,
    and re-running unchanged sweep re-embeds nothing."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "arch.md").write_text(
        "# Storage\n\n"
        "Qdrant stores normalized cosine vectors in collections for fast similarity search.\n\n"
        "# State\n\n"
        "SQLite stores the incremental document manifest and chunk index in WAL mode.\n",
        encoding="utf-8",
    )
    (docs / "ingest.md").write_text(
        "# Parsing\n\n"
        "Docling parses multi-page PDF documents and extracts structured table grids.\n\n"
        "# Reliability\n\n"
        "OpenAI embedder uses tenacity retry with exponential backoff on HTTP 429 responses.\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"pipeline:\n"
        f"  source:\n    type: local\n    path: {docs.as_posix()}\n"
        f"  parser:\n    type: auto\n"
        f"  chunker:\n    type: recursive\n    chunk_size: 128\n    overlap: 16\n"
        f"  embedder:\n    type: fake\n    dim: 9\n    model_version: strong-embed\n"
        f"  store:\n    type: fake\n",
        encoding="utf-8",
    )
    ds_path = tmp_path / "golden.jsonl"
    save_dataset(
        EvalDataset(
            cases=[
                EvalCase(
                    id="c1",
                    query="What does qdrant store for vector search?",
                    query_class="factual",
                    evidence=[
                        Evidence(
                            source="arch.md",
                            quote=(
                                "Qdrant stores normalized cosine vectors in collections "
                                "for fast similarity search."
                            ),
                        )
                    ],
                ),
                EvalCase(
                    id="c2",
                    query="What does sqlite store in the manifest?",
                    query_class="factual",
                    evidence=[
                        Evidence(
                            source="arch.md",
                            quote=(
                                "SQLite stores the incremental document manifest and "
                                "chunk index in WAL mode."
                            ),
                        )
                    ],
                ),
                EvalCase(
                    id="c3",
                    query="How does docling handle table extraction?",
                    query_class="table",
                    evidence=[
                        Evidence(
                            source="ingest.md",
                            quote=(
                                "Docling parses multi-page PDF documents and extracts "
                                "structured table grids."
                            ),
                        )
                    ],
                ),
                EvalCase(
                    id="c4",
                    query="How does retry work on 429?",
                    query_class="reliability",
                    evidence=[
                        Evidence(
                            source="ingest.md",
                            quote=(
                                "OpenAI embedder uses tenacity retry with exponential "
                                "backoff on HTTP 429 responses."
                            ),
                        )
                    ],
                ),
            ],
            dataset_hash="exit",
        ),
        ds_path,
    )

    reg = PluginRegistry()
    for k in (
        "source",
        "parser",
        "metadata",
        "chunker",
        "embedder",
        "store",
        "evaluator",
        "generator",
    ):
        reg.load_plugins(k)
    register_fakes(reg)
    reg.register("embedder", "fake", _ExitGateEmbedder, FakeEmbedderConfig)

    settings = load_settings(cfg)
    cache_db = tmp_path / ".openrag" / "eval_cache.db"

    sweep = EvalSweepConfig(
        dataset=str(ds_path),
        chunkers=["recursive", "section"],
        chunk_sizes=[128],
        models=["strong-embed@9", "base-embed@9"],
        token_budget=512,
        k_values=[2],
        hit_threshold=0.5,
        bootstrap_samples=50,
        cache_path=str(cache_db),
    )
    good_report = await run_eval(settings, reg, sweep=sweep)
    assert len(good_report.setups) == 4
    best = good_report.setups[0]
    assert_eval_passes(best, min_hit_rate=0.9, max_split_rate=0.1)

    # Re-run unchanged sweep -> 0 misses
    repeat = await run_eval(settings, reg, sweep=sweep)
    assert all(s.cache_misses == 0 for s in repeat.setups)

    # Deliberately worsened tiny fixed chunker (5 tokens slices every quote!)
    bad_report = await run_eval(
        settings,
        reg,
        sweep=EvalSweepConfig(
            dataset=str(ds_path),
            chunkers=["fixed"],
            chunk_sizes=[5],
            overlaps=[0],
            models=["strong-embed@9"],
            token_budget=512,
            k_values=[2],
            hit_threshold=0.5,
            bootstrap_samples=50,
            cache_path=str(cache_db),
        ),
    )
    worsened = bad_report.setups[0]
    with pytest.raises(EvalGateError):
        assert_eval_passes(
            worsened,
            max_split_rate=0.25,
            baseline=best,
            max_drop=0.05,
        )
