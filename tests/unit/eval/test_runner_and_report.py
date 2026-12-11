"""Unit tests for eval config, sweep runner, JSON/terminal/markdown reports, and compare."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from open_rag.config.models import FakeEmbedderConfig, FakeStoreConfig
from open_rag.config.settings import load_settings
from open_rag.core import Vector
from open_rag.eval.config import EvalSweepConfig, load_eval_config
from open_rag.eval.dataset import DatasetValidationError, save_dataset
from open_rag.eval.report import (
    compare_reports,
    format_compare_terminal,
    format_markdown_report,
    format_terminal_report,
    load_report_json,
    save_report_json,
)
from open_rag.eval.runner import run_eval
from open_rag.eval.types import EvalCase, EvalDataset, Evidence
from open_rag.indexing.state import SQLiteStateStore
from open_rag.pipeline import Pipeline
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeEmbedder, FakeVectorStore, register_fakes

_VOCAB = ("qdrant", "sqlite", "docling", "ollama", "openrouter", "chunk")


class _SemanticWordEmbedder(FakeEmbedder):
    def __init__(self, cfg: FakeEmbedderConfig) -> None:
        super().__init__(FakeEmbedderConfig(dim=cfg.dim, model_version=cfg.model_version))

    async def embed(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for t in texts:
            low = t.lower()
            vals = [float(low.count(w)) for w in _VOCAB[: self.dim - 1]]
            while len(vals) < self.dim - 1:
                vals.append(0.0)
            vals.append(0.05)
            out.append(
                Vector(
                    chunk_id="", values=vals, embed_dims=self.dim, embed_model=self.model_version
                )
            )
        return out


class _FailingDimEmbedder(_SemanticWordEmbedder):
    async def embed(self, texts: list[str]) -> list[Vector]:
        if self.model_version == "bad-model":
            raise RuntimeError("upstream model error")
        return await super().embed(texts)


def _registry(
    store_cls: type = FakeVectorStore, emb_cls: type = _SemanticWordEmbedder
) -> PluginRegistry:
    reg = PluginRegistry()
    for kind in (
        "source",
        "parser",
        "metadata",
        "chunker",
        "embedder",
        "store",
        "evaluator",
        "generator",
    ):
        reg.load_plugins(kind)
    register_fakes(reg)
    reg.register("embedder", "fake", emb_cls, FakeEmbedderConfig)
    reg.register("store", "fake", store_cls, FakeStoreConfig)
    return reg


def _write_corpus_and_config(tmp_path: Path) -> tuple[Path, Path, Path]:
    docs_dir = tmp_path / "data"
    docs_dir.mkdir()
    (docs_dir / "storage.md").write_text(
        "# Vector Storage\n\n"
        "Qdrant is the default vector database for OpenRAG.\n\n"
        "SQLite manages the incremental indexing state manifest.\n",
        encoding="utf-8",
    )
    (docs_dir / "parsing.md").write_text(
        "# Parsing\n\n"
        "Docling handles PDF extraction with layout and table awareness.\n\n"
        "OpenRouter provides free and paid model routing for text generation.\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"pipeline:\n"
        f"  source:\n    type: local\n    path: {docs_dir.as_posix()}\n"
        f"  parser:\n    type: auto\n"
        f"  chunker:\n    type: recursive\n    chunk_size: 64\n    overlap: 8\n"
        f"  embedder:\n    type: fake\n    dim: 7\n    model_version: word-v1\n"
        f"  store:\n    type: fake\n"
        f"state:\n  path: {(tmp_path / 'state.db').as_posix()}\n",
        encoding="utf-8",
    )
    ds_path = tmp_path / "golden.jsonl"
    ds = EvalDataset(
        cases=[
            EvalCase(
                id="q1",
                query="Which qdrant vector database is default?",
                query_class="factual",
                evidence=[
                    Evidence(
                        source="storage.md",
                        quote="Qdrant is the default vector database for OpenRAG.",
                    )
                ],
                status="reviewed",
            ),
            EvalCase(
                id="q2",
                query="What does sqlite manage?",
                query_class="architecture",
                evidence=[
                    Evidence(
                        source="storage.md",
                        quote="SQLite manages the incremental indexing state manifest.",
                    )
                ],
                status="reviewed",
            ),
            EvalCase(
                id="q3",
                query="What does docling handle?",
                query_class="parsing",
                evidence=[
                    Evidence(
                        source="parsing.md",
                        quote="Docling handles PDF extraction with layout and table awareness.",
                    )
                ],
                status="reviewed",
            ),
            EvalCase(
                id="q_draft",
                query="Draft openrouter question?",
                query_class="factual",
                evidence=[
                    Evidence(
                        source="parsing.md",
                        quote=(
                            "OpenRouter provides free and paid model routing for text generation."
                        ),
                    )
                ],
                status="draft",
            ),
        ],
        dataset_hash="ignored",
    )
    save_dataset(ds, ds_path)
    return cfg_path, ds_path, docs_dir


async def test_sweep_in_memory_cache_reuse_and_reports(tmp_path: Path) -> None:
    cfg_path, ds_path, _ = _write_corpus_and_config(tmp_path)
    settings = load_settings(cfg_path)
    reg = _registry()
    cache_db = tmp_path / ".openrag" / "eval_cache.db"

    sweep = EvalSweepConfig(
        dataset=str(ds_path),
        chunkers=["recursive", "section"],
        chunk_sizes=[64],
        models=["word-v1@7", "word-v2@7"],
        token_budget=128,
        k_values=[1, 2],
        bootstrap_samples=50,
        cache_path=str(cache_db),
    )

    report1 = await run_eval(settings, reg, sweep=sweep)
    assert report1.num_cases == 3  # draft excluded by default
    assert len(report1.setups) == 4  # 2 chunkers x 2 models
    assert not (tmp_path / "state.db").exists()  # ingest state untouched
    assert any(s.cache_misses > 0 for s in report1.setups)

    # Re-run unchanged sweep -> 0 cache misses!
    report2 = await run_eval(settings, reg, sweep=sweep)
    assert all(s.cache_misses == 0 for s in report2.setups)
    assert all(s.cache_hits > 0 for s in report2.setups)

    # JSON round-trip + terminal + markdown + compare
    json_path = tmp_path / "report.json"
    save_report_json(report1, json_path)
    loaded = load_report_json(json_path)
    assert loaded == report1

    term = format_terminal_report(report1)
    assert "recursive" in term and "section" in term
    md = format_markdown_report(report1)
    assert "| Setup |" in md

    cmp = compare_reports(report1, report2, n_boot=50, seed=42)
    assert cmp.comparisons[0].delta == 0.0
    assert "Comparison:" in format_compare_terminal(cmp)


async def test_runner_fail_fast_on_stale_quote_and_skip_invalid(tmp_path: Path) -> None:
    cfg_path, ds_path, _ = _write_corpus_and_config(tmp_path)
    settings = load_settings(cfg_path)
    reg = _registry()

    bad_ds = tmp_path / "bad.jsonl"
    save_dataset(
        EvalDataset(
            cases=[
                EvalCase(
                    id="ok",
                    query="qdrant",
                    query_class="factual",
                    evidence=[
                        Evidence(
                            source="storage.md",
                            quote="Qdrant is the default vector database for OpenRAG.",
                        )
                    ],
                ),
                EvalCase(
                    id="stale",
                    query="old",
                    query_class="factual",
                    evidence=[Evidence(source="storage.md", quote="nonexistent quote")],
                ),
            ],
            dataset_hash="x",
        ),
        bad_ds,
    )

    with pytest.raises(DatasetValidationError):
        await run_eval(
            settings,
            reg,
            sweep=EvalSweepConfig(dataset=str(bad_ds), cache_path=None, bootstrap_samples=20),
        )

    skipped = await run_eval(
        settings,
        reg,
        sweep=EvalSweepConfig(
            dataset=str(bad_ds),
            skip_invalid=True,
            cache_path=None,
            bootstrap_samples=20,
        ),
    )
    assert skipped.num_cases == 1
    assert skipped.errors


async def test_runner_empty_reviewed_dataset_returns_warning_not_zeros(tmp_path: Path) -> None:
    cfg_path, _, _ = _write_corpus_and_config(tmp_path)
    settings = load_settings(cfg_path)
    reg = _registry()
    draft_only = tmp_path / "drafts.jsonl"
    save_dataset(
        EvalDataset(
            cases=[
                EvalCase(
                    id="d1",
                    query="qdrant?",
                    query_class="factual",
                    evidence=[
                        Evidence(
                            source="storage.md",
                            quote="Qdrant is the default vector database for OpenRAG.",
                        )
                    ],
                    status="draft",
                )
            ],
            dataset_hash="d",
        ),
        draft_only,
    )
    report = await run_eval(
        settings,
        reg,
        sweep=EvalSweepConfig(dataset=str(draft_only), cache_path=None),
    )
    assert report.num_cases == 0
    assert report.setups == []
    assert report.errors


async def test_runner_one_failing_setup_does_not_abort_sweep(tmp_path: Path) -> None:
    cfg_path, ds_path, _ = _write_corpus_and_config(tmp_path)
    settings = load_settings(cfg_path)
    reg = _registry(emb_cls=_FailingDimEmbedder)
    report = await run_eval(
        settings,
        reg,
        sweep=EvalSweepConfig(
            dataset=str(ds_path),
            chunkers=["recursive"],
            chunk_sizes=[64],
            models=["bad-model@7", "word-v1@7"],
            cache_path=None,
            bootstrap_samples=20,
        ),
    )
    assert len(report.setups) == 1
    assert report.setups[0].embed_model == "word-v1"
    assert len(report.errors) == 1


async def test_runner_live_mode_evaluates_ingested_store(tmp_path: Path) -> None:
    cfg_path, ds_path, _ = _write_corpus_and_config(tmp_path)
    settings = load_settings(cfg_path)
    shared_points: dict[str, tuple[list[float], dict[str, Any]]] = {}

    class _SharedFakeStore(FakeVectorStore):
        def __init__(self, cfg: FakeStoreConfig) -> None:
            super().__init__(cfg)
            self._points = shared_points

    reg = _registry(store_cls=_SharedFakeStore)
    with SQLiteStateStore(tmp_path / "state.db") as state:
        pipe = Pipeline.from_settings(settings, reg, state)
        await pipe.run()

    report = await run_eval(
        settings,
        reg,
        sweep=EvalSweepConfig(
            dataset=str(ds_path),
            live=True,
            cache_path=None,
            bootstrap_samples=20,
        ),
    )
    assert len(report.setups) == 1
    res = report.setups[0]
    assert res.mode == "live"
    assert res.evidence_split_rate is None
    assert res.budget_metrics["hit_rate"].mean == 1.0


def test_load_eval_config_parses_yaml(tmp_path: Path) -> None:
    yp = tmp_path / "eval.yaml"
    yp.write_text(
        "dataset: my_golden.jsonl\n"
        "chunkers: [recursive, section]\n"
        "chunk_sizes: [256, 512]\n"
        "token_budget: 1024\n"
        "k_values: [3, 5]\n",
        encoding="utf-8",
    )
    cfg = load_eval_config(yp)
    assert cfg.dataset == "my_golden.jsonl"
    assert cfg.chunkers == ["recursive", "section"]
    assert cfg.chunk_sizes == [256, 512]
    assert cfg.token_budget == 1024
    assert cfg.k_values == [3, 5]


async def test_runner_supports_semantic_chunker_sweep(tmp_path: Path) -> None:
    from open_rag.chunkers.semantic import SemanticChunker
    from open_rag.config.models import SemanticChunkerConfig

    class _StubSemanticChunker(SemanticChunker):
        def __init__(self, cfg: SemanticChunkerConfig) -> None:
            super().__init__(cfg, embed_fn=lambda texts: [[1.0, 0.0] for _ in texts])

    cfg_path, ds_path, _ = _write_corpus_and_config(tmp_path)
    settings = load_settings(cfg_path)
    reg = _registry()
    reg.register("chunker", "semantic", _StubSemanticChunker, SemanticChunkerConfig)

    report = await run_eval(
        settings,
        reg,
        sweep=EvalSweepConfig(
            dataset=str(ds_path),
            chunkers=["semantic"],
            chunk_sizes=[64],
            overlaps=[0, 16],  # ignored for semantic — only one setup runs
            cache_path=None,
            bootstrap_samples=20,
        ),
    )
    assert not report.errors
    assert len(report.setups) == 1
    assert report.setups[0].chunker == "semantic"
    assert report.setups[0].chunk_size == 64
    assert report.setups[0].overlap is None
