"""Unit tests for ``openrag eval`` CLI commands (run, validate, draft, compare)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from open_rag import cli
from open_rag.config.models import FakeEmbedderConfig, FakeGeneratorConfig, FakeStoreConfig
from open_rag.core import Vector
from open_rag.eval.dataset import load_dataset, save_dataset
from open_rag.eval.types import EvalCase, EvalDataset, Evidence
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeEmbedder, FakeGenerator, FakeVectorStore, register_fakes

_VOCAB = ("qdrant", "sqlite", "docling", "openrouter")


class _CliWordEmbedder(FakeEmbedder):
    def __init__(self, cfg: FakeEmbedderConfig) -> None:
        super().__init__(FakeEmbedderConfig(dim=5, model_version=cfg.model_version))

    async def embed(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for t in texts:
            low = t.lower()
            vals = [float(low.count(w)) for w in _VOCAB] + [0.05]
            out.append(
                Vector(chunk_id="", values=vals, embed_dims=5, embed_model=self.model_version)
            )
        return out


class _DraftFakeGenerator(FakeGenerator):
    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        return (
            '[{"query": "What is the default vector database?", '
            '"query_class": "factual", '
            '"quote": "Qdrant is the default vector database."}]'
        )


def _reg(
    shared_store: dict[str, tuple[list[float], dict[str, Any]]] | None = None,
) -> PluginRegistry:
    reg = PluginRegistry()
    for kind in (
        "source",
        "parser",
        "metadata",
        "chunker",
        "embedder",
        "store",
        "generator",
        "evaluator",
    ):
        reg.load_plugins(kind)
    register_fakes(reg)
    reg.register("embedder", "fake", _CliWordEmbedder, FakeEmbedderConfig)
    reg.register("generator", "fake", _DraftFakeGenerator, FakeGeneratorConfig)
    if shared_store is not None:

        class _Shared(FakeVectorStore):
            def __init__(self, cfg: FakeStoreConfig) -> None:
                super().__init__(cfg)
                self._points = shared_store

        reg.register("store", "fake", _Shared, FakeStoreConfig)
    return reg


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    docs = tmp_path / "data"
    docs.mkdir()
    (docs / "guide.md").write_text(
        "# Storage\n\nQdrant is the default vector database.\n\n"
        "SQLite manages the state manifest.\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"pipeline:\n"
        f"  source:\n    type: local\n    path: {docs.as_posix()}\n"
        f"  parser:\n    type: auto\n"
        f"  chunker:\n    type: recursive\n    chunk_size: 64\n    overlap: 8\n"
        f"  embedder:\n    type: fake\n    dim: 5\n    model_version: word-v1\n"
        f"  store:\n    type: fake\n"
        f"state:\n  path: {(tmp_path / 'state.db').as_posix()}\n",
        encoding="utf-8",
    )
    ds = tmp_path / "golden.jsonl"
    save_dataset(
        EvalDataset(
            cases=[
                EvalCase(
                    id="q1",
                    query="Which qdrant database is default?",
                    query_class="factual",
                    evidence=[
                        Evidence(source="guide.md", quote="Qdrant is the default vector database.")
                    ],
                    status="reviewed",
                ),
                EvalCase(
                    id="q_draft",
                    query="What manages sqlite manifest?",
                    query_class="factual",
                    evidence=[
                        Evidence(source="guide.md", quote="SQLite manages the state manifest.")
                    ],
                    status="draft",
                ),
            ],
            dataset_hash="h",
        ),
        ds,
    )
    return cfg, ds, docs


def test_cli_eval_validate_draft_run_and_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg, ds, _ = _setup_workspace(tmp_path)
    reg = _reg()

    # 1. validate ok -> exit 0
    rc = cli.main(["--config", str(cfg), "eval", "validate", "--dataset", str(ds)], registry=reg)
    assert rc == 0
    assert "valid" in capsys.readouterr().out.lower()

    # 2. validate broken quote -> exit 1
    bad_ds = tmp_path / "bad.jsonl"
    save_dataset(
        EvalDataset(
            cases=[
                EvalCase(
                    id="bad",
                    query="Q?",
                    query_class="factual",
                    evidence=[Evidence(source="guide.md", quote="missing quote")],
                )
            ],
            dataset_hash="b",
        ),
        bad_ds,
    )
    rc_bad = cli.main(
        ["--config", str(cfg), "eval", "validate", "--dataset", str(bad_ds)], registry=reg
    )
    assert rc_bad == 1
    capsys.readouterr()

    # 3. draft -> writes JSONL with status="draft"
    draft_out = tmp_path / "drafts.jsonl"
    rc_draft = cli.main(
        [
            "--config",
            str(cfg),
            "eval",
            "draft",
            "--provider",
            "fake",
            "--out",
            str(draft_out),
        ],
        registry=reg,
    )
    assert rc_draft == 0
    drafted = load_dataset(draft_out)
    assert len(drafted.cases) == 1
    assert drafted.cases[0].status == "draft"
    capsys.readouterr()

    # 4. run sweep -> writes JSON & Markdown, leaves state.db untouched
    rep_a = tmp_path / "a.json"
    rep_b = tmp_path / "b.json"
    md_out = tmp_path / "report.md"
    cache_db = tmp_path / "eval_cache.db"

    rc_run = cli.main(
        [
            "--config",
            str(cfg),
            "eval",
            "run",
            "--dataset",
            str(ds),
            "--chunker",
            "recursive,section",
            "--chunk-size",
            "64",
            "--cache",
            str(cache_db),
            "--out",
            str(rep_a),
            "--markdown",
            str(md_out),
        ],
        registry=reg,
    )
    assert rc_run == 0
    assert rep_a.is_file()
    assert md_out.is_file()
    assert not (tmp_path / "state.db").exists()
    out = capsys.readouterr().out
    assert "OpenRAG Evaluation Report" in out

    # Run with --include-drafts -> report B
    rc_run_b = cli.main(
        [
            "--config",
            str(cfg),
            "eval",
            "run",
            "--dataset",
            str(ds),
            "--chunker",
            "recursive",
            "--chunk-size",
            "64",
            "--include-drafts",
            "--no-cache",
            "--out",
            str(rep_b),
        ],
        registry=reg,
    )
    assert rc_run_b == 0
    capsys.readouterr()

    # 5. compare A vs B -> exit 0
    rc_cmp = cli.main(["eval", "compare", str(rep_a), str(rep_b)], registry=reg)
    assert rc_cmp == 0
    assert "Comparison:" in capsys.readouterr().out


def test_cli_eval_run_eval_config_live_and_error_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shared: dict[str, tuple[list[float], dict[str, Any]]] = {}
    cfg, ds, _ = _setup_workspace(tmp_path)
    reg = _reg(shared_store=shared)

    # Ingest first, then evaluate --live
    assert cli.main(["--config", str(cfg), "ingest", "--quiet"], registry=reg) == 0
    capsys.readouterr()

    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(
        f"dataset: {ds.as_posix()}\ntoken_budget: 256\nk_values: [1, 2]\nbootstrap_samples: 20\n",
        encoding="utf-8",
    )
    rc_live = cli.main(
        [
            "--config",
            str(cfg),
            "eval",
            "run",
            "--eval-config",
            str(eval_yaml),
            "--live",
            "--no-cache",
        ],
        registry=reg,
    )
    assert rc_live == 0
    assert "live" in capsys.readouterr().out

    # Missing dataset -> exit 2 (usage error)
    rc_missing = cli.main(
        ["--config", str(cfg), "eval", "run", "--dataset", str(tmp_path / "nope.jsonl")],
        registry=reg,
    )
    assert rc_missing == 2
