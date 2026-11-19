"""Live M11 tests — ``Pipeline`` + the CLI's live progress against Qdrant + real Ollama.

Edge 9.3 live: after an ingest, the index answers a query with the right document. And the
user-visible promise of M11: ``openrag ingest`` shows per-document progress, and a re-run of an
unchanged folder shows none and embeds nothing. Skips cleanly without docker or Ollama.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from open_rag import cli
from open_rag.config.settings import load_settings
from open_rag.indexing.state import SQLiteStateStore
from open_rag.pipeline import Pipeline
from open_rag.registry.registry import default_registry
from tests.integration.test_cli_live import _MODEL, _require_models, corpus, live  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.ollama]


async def test_live_pipeline_search_returns_doc(live, tmp_path: Path) -> None:  # noqa: ANN001, F811
    _require_models(_MODEL)
    cfg, _client, _collection = live
    for kind in ("source", "parser", "metadata", "chunker", "embedder", "store"):
        default_registry.load_plugins(kind)
    with SQLiteStateStore(tmp_path / "live-state.db") as state:
        pipeline = Pipeline.from_settings(load_settings(cfg), default_registry, state)
        report = await pipeline.run()
        assert report.ok and report.added == 3
        (q,) = await pipeline.embedder.embed(["How do photovoltaic cells make electricity?"])
        hits = await pipeline.store.query(q.values, 3)
    assert hits and hits[0].payload["path"].endswith("solar.md")


def test_live_cli_ingest_shows_progress_and_rerun_noop(live, capsys) -> None:  # noqa: ANN001, F811
    _require_models(_MODEL)
    cfg, _client, _collection = live
    assert cli.main(["--config", str(cfg), "ingest"]) == 0
    first = capsys.readouterr()
    assert "plan: 3 added" in first.err
    assert first.err.count("✓ added") == 3 and "embed " in first.err
    assert cli.main(["--config", str(cfg), "ingest"]) == 0
    second = capsys.readouterr()
    assert "plan: 3 unchanged" in second.err and "→" not in second.err
    assert "up to date" in second.out
