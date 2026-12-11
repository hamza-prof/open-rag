"""Unit tests for the ``openrag`` CLI (``open_rag.cli``).

Runs the real CLI entry (``main(argv, registry=...)``) against real local files, the real
``auto`` parser, real chunkers and a real SQLite state database. Only the embedder and the
vector store are in-memory test doubles (registered as ``type: fake``), so nothing needs
Ollama or Qdrant. The store keeps its points in a module-level dict so separate CLI
invocations see the same "server", like a real Qdrant would.

Edges covered: re-run no-op, modified file, mixed file types + unsupported files skipped,
missing/invalid config, empty folder wipe refusal + --force, second runner locked out,
one bad document doesn't stop the rest, unreachable store, Ctrl+C, status before/after,
clean backfills, dry-run never touches state or store, dry-run size/overlap combos,
dry-run query ranking, model@dim parsing.
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import math
import os
import signal
import sys
from pathlib import Path
from typing import Any

import pytest

from open_rag import cli
from open_rag.config.models import FakeEmbedderConfig, FakeStoreConfig
from open_rag.core import Vector
from open_rag.indexing.state import SQLiteStateStore
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeEmbedder, FakeVectorStore, register_fakes

# ---------------------------------------------------------------------------
# test doubles
# ---------------------------------------------------------------------------

_SERVER: dict[str, tuple[list[float], dict[str, Any]]] = {}
_EMBEDDED: list[str] = []
_ENSURED: list[tuple[int, str]] = []
_VOCAB = ("alpha", "beta", "gamma", "delta")


class _SharedStore(FakeVectorStore):
    """FakeVectorStore whose points survive across CLI runs (one shared 'server')."""

    def __init__(self, cfg: FakeStoreConfig) -> None:
        super().__init__(cfg)
        self._points = _SERVER

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        _ENSURED.append((dim, model_version))
        await super().ensure_collection(dim, model_version)


class _WordEmbedder(FakeEmbedder):
    """Bag-of-words embedder over a tiny vocabulary: texts about 'gamma' land near 'gamma'.
    Records every text that reaches it. Any text containing 'EXPLODE' fails."""

    def __init__(self, cfg: FakeEmbedderConfig) -> None:
        super().__init__(FakeEmbedderConfig(dim=len(_VOCAB) + 1, model_version=cfg.model_version))

    async def embed(self, texts: list[str]) -> list[Vector]:
        if any("EXPLODE" in t for t in texts):
            raise RuntimeError("embedding service rejected the text")
        _EMBEDDED.extend(texts)
        out = []
        for t in texts:
            low = t.lower()
            vals = [float(low.count(w)) for w in _VOCAB] + [0.01]
            out.append(
                Vector(
                    chunk_id="", values=vals, embed_dims=self.dim, embed_model=self.model_version
                )
            )
        return out


class _ExplodingStore(FakeVectorStore):
    def __init__(self, cfg: FakeStoreConfig) -> None:
        raise AssertionError("dry-run must never build the vector store")


class _UnreachableStore(_SharedStore):
    async def ensure_collection(self, dim: int, model_version: str) -> None:
        raise ConnectionError("connection refused (localhost:6334)")


def _registry(store: type = _SharedStore) -> PluginRegistry:
    reg = PluginRegistry()
    for kind in ("source", "parser", "metadata", "chunker", "embedder", "store"):
        reg.load_plugins(kind)
    register_fakes(reg)
    reg.register("embedder", "fake", _WordEmbedder, FakeEmbedderConfig)
    reg.register("store", "fake", store, FakeStoreConfig)
    return reg


@pytest.fixture(autouse=True)
def _reset() -> None:
    _SERVER.clear()
    _EMBEDDED.clear()
    _ENSURED.clear()


_HAS_HTML = (
    importlib.util.find_spec("trafilatura") is not None
    and importlib.util.find_spec("bs4") is not None
)
_GAMMA_NAME = "gamma.html" if _HAS_HTML else "gamma.markdown"


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "alpha.md").write_text("# Alpha\n\nalpha alpha content.\n\nMore alpha text.\n")
    (d / "beta.txt").write_text("beta beta plain text file.\n")
    if _HAS_HTML:
        (d / _GAMMA_NAME).write_text(
            "<html><body><h1>Gamma</h1><p>gamma gamma page body.</p></body></html>"
        )
    else:
        (d / _GAMMA_NAME).write_text("# Gamma\n\ngamma gamma page body.\n")
    return d


def _write_config(tmp_path: Path, docs: Path, *, state: str | None = None, extra: str = "") -> Path:
    state_path = state or str(tmp_path / "nested" / "dir" / "state.db")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
pipeline:
  source:   {{type: local, path: "{docs}"}}
  parser:   {{type: auto}}
  chunker:  {{type: recursive, chunk_size: 64, overlap: 8}}
  embedder: {{type: fake}}
  store:    {{type: fake}}
state:
  path: "{state_path}"
{extra}""",
        encoding="utf-8",
    )
    return cfg


@pytest.fixture
def config(tmp_path: Path, docs: Path) -> Path:
    return _write_config(tmp_path, docs)


def _run(argv: list[str], registry: PluginRegistry | None = None) -> int:
    return cli.main(argv, registry=registry or _registry())


def _state_path(tmp_path: Path) -> Path:
    return tmp_path / "nested" / "dir" / "state.db"


# ---------------------------------------------------------------------------
# ingest
# ---------------------------------------------------------------------------


def test_ingest_indexes_mixed_file_types(config: Path, tmp_path: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    out = capsys.readouterr().out
    assert "added 3" in out
    with SQLiteStateStore(_state_path(tmp_path)) as state:
        paths = sorted(Path(state.get(d).path).name for d in state.all_doc_ids())  # type: ignore[union-attr]
    assert paths == ["alpha.md", "beta.txt", _GAMMA_NAME]
    assert _SERVER  # vectors written


def test_ingest_creates_state_db_at_configured_path(config: Path, tmp_path: Path) -> None:
    assert not _state_path(tmp_path).exists()
    assert _run(["--config", str(config), "ingest"]) == 0
    assert _state_path(tmp_path).is_file()


def test_ingest_prepares_collection_with_embedder_dim_and_model(config: Path) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    assert [(len(_VOCAB) + 1, "fake-embed:0.1")] == _ENSURED


def test_unsupported_files_are_skipped_not_errors(config: Path, docs: Path, capsys) -> None:
    (docs / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (docs / "Makefile").write_text("all:\n")
    assert _run(["--config", str(config), "ingest"]) == 0
    out = capsys.readouterr().out
    assert "added 3" in out
    assert "logo.png" not in out


def test_second_ingest_is_a_no_op(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    _EMBEDDED.clear()
    before = dict(_SERVER)
    capsys.readouterr()
    assert _run(["--config", str(config), "ingest"]) == 0
    out = capsys.readouterr().out
    assert _EMBEDDED == []
    assert before == _SERVER
    assert "up to date" in out


def test_modified_file_is_reindexed(config: Path, docs: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    (docs / "beta.txt").write_text("beta beta plain text file, now edited.\n")
    _EMBEDDED.clear()
    capsys.readouterr()
    assert _run(["--config", str(config), "ingest"]) == 0
    out = capsys.readouterr().out
    assert "changed 1" in out
    assert _EMBEDDED and all("alpha" not in t for t in _EMBEDDED)


def test_deleted_file_is_removed(config: Path, docs: Path, capsys) -> None:
    (docs / "delta.md").write_text("# Delta\n\ndelta text.\n")
    assert _run(["--config", str(config), "ingest"]) == 0
    (docs / "delta.md").unlink()
    capsys.readouterr()
    assert _run(["--config", str(config), "ingest"]) == 0
    assert "deleted 1" in capsys.readouterr().out
    assert all("delta" not in p["text"] for _, p in _SERVER.values())


def test_one_bad_document_does_not_stop_the_rest(config: Path, docs: Path, capsys) -> None:
    (docs / "bad.md").write_text("# Bad\n\nEXPLODE here.\n")
    assert _run(["--config", str(config), "ingest"]) == 1
    captured = capsys.readouterr()
    assert "added 3" in captured.out
    assert "bad.md" in captured.err
    assert "1 document failed" in captured.err


def test_ingest_prints_progress_to_stderr(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    captured = capsys.readouterr()
    assert "plan: 3 added" in captured.err
    assert "→ [1/3]" in captured.err and "→ [3/3]" in captured.err
    assert captured.err.count("✓ added") == 3
    assert "parse " in captured.err and "embed " in captured.err
    assert "added 3" in captured.out  # the summary stays on stdout
    assert "→" not in captured.out


def test_ingest_rerun_prints_only_plan_line(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    capsys.readouterr()
    assert _run(["--config", str(config), "ingest"]) == 0
    err = capsys.readouterr().err
    assert "plan: 3 unchanged" in err
    assert "→" not in err and "✓" not in err


def test_ingest_quiet_prints_no_progress(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest", "--quiet"]) == 0
    captured = capsys.readouterr()
    assert "plan:" not in captured.err and "→" not in captured.err
    assert "added 3" in captured.out


def test_ingest_failed_doc_line_and_exit_1(config: Path, docs: Path, capsys) -> None:
    (docs / "bad.md").write_text("# Bad\n\nEXPLODE here.\n")
    assert _run(["--config", str(config), "ingest"]) == 1
    err = capsys.readouterr().err
    assert "✗ failed at embed: embedding service rejected the text" in err
    assert "1 document failed" in err


def test_progress_printer_one_line_per_event_unicode_and_newlines() -> None:
    from open_rag.indexing.events import DocFailed, DocStarted

    buf = io.StringIO()
    printer = cli.ProgressPrinter(buf)
    printer(DocStarted("docs/résumé ñ.md", 1, 1, "added"))
    printer(DocFailed("docs/résumé ñ.md", "parse", "line one\nline two"))
    lines = buf.getvalue().splitlines()
    assert lines == ["→ [1/1] docs/résumé ñ.md", "  ✗ failed at parse: line one line two"]


def test_progress_printer_formats() -> None:
    from open_rag.indexing.events import (
        DocDeleted,
        DocFinished,
        JanitorFinished,
        PlanReady,
        StageFinished,
    )

    buf = io.StringIO()
    printer = cli.ProgressPrinter(buf)
    printer(PlanReady(added=3, modified=1, moved=0, deleted=1, unchanged=9, retried=0))
    printer(PlanReady(0, 0, 0, 0, 0, 0))
    printer(StageFinished("a.pdf", "parse", 2.12, 5))
    printer(StageFinished("a.pdf", "chunk", 0.05, 14))
    printer(StageFinished("a.pdf", "embed", 1.8, 14))
    printer(DocFinished("a.pdf", "added", 4.3))
    printer(DocDeleted("stale.md", 5))
    printer(JanitorFinished(orphans_deleted=2, backfilled=0, stale_repaired=1))
    assert buf.getvalue().splitlines() == [
        "plan: 3 added · 1 modified · 9 unchanged · 1 deleted",
        "plan: nothing to do",
        "  ✓ added     parse 2.1s · chunk 0.1s (14) · embed 1.8s (14)   4.3s",
        "  ✗ deleted   stale.md (5 vectors)",
        "janitor: 2 orphans deleted · 1 stale repaired",
    ]


class _BrokenStream(io.StringIO):
    def write(self, s: str) -> int:
        raise BrokenPipeError("stderr closed")


def test_progress_printer_broken_pipe_does_not_fail_ingest(
    config: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(sys, "stderr", _BrokenStream())
    assert _run(["--config", str(config), "ingest"]) == 0
    with SQLiteStateStore(_state_path(tmp_path)) as state:
        assert len(state.all_doc_ids()) == 3


def test_empty_folder_refuses_to_wipe_index(config: Path, docs: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    for f in docs.iterdir():
        f.unlink()
    n_before = len(_SERVER)
    assert _run(["--config", str(config), "ingest"]) == 1
    err = capsys.readouterr().err
    assert "--force" in err
    assert len(_SERVER) == n_before


def test_force_allows_wipe(config: Path, docs: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    for f in docs.iterdir():
        f.unlink()
    capsys.readouterr()
    assert _run(["--config", str(config), "ingest", "--force"]) == 0
    assert "deleted 3" in capsys.readouterr().out
    assert _SERVER == {}


def test_second_runner_is_locked_out(config: Path, tmp_path: Path, capsys) -> None:
    _state_path(tmp_path).parent.mkdir(parents=True)
    with SQLiteStateStore(_state_path(tmp_path)) as state:
        state.acquire_collection_lock("default", "someone-else")
        assert _run(["--config", str(config), "ingest"]) == 1
    assert "another ingest is already running" in capsys.readouterr().err
    assert _SERVER == {}


def test_missing_config_file(tmp_path: Path, capsys) -> None:
    assert _run(["--config", str(tmp_path / "nope.yaml"), "ingest"]) == 2
    err = capsys.readouterr().err
    assert "nope.yaml" in err
    assert "Traceback" not in err


def test_invalid_config(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "config.yaml"
    bad.write_text("pipeline:\n  source: {type: nowhere}\n")
    assert _run(["--config", str(bad), "ingest"]) == 2
    assert "invalid config" in capsys.readouterr().err


def test_unregistered_plugin_in_config(tmp_path: Path, docs: Path, capsys) -> None:
    cfg = _write_config(tmp_path, docs)
    cfg.write_text(
        cfg.read_text().replace("{type: auto}", "{type: auto, by_extension: {md: nope}}")
    )
    assert _run(["--config", str(cfg), "ingest"]) == 2
    assert "nope" in capsys.readouterr().err


def test_unreachable_store_is_a_clean_error(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"], _registry(_UnreachableStore)) == 1
    err = capsys.readouterr().err
    assert "connection refused" in err
    assert "Traceback" not in err


def test_ctrl_c_exits_130_with_hint(config: Path, monkeypatch, capsys) -> None:
    async def _interrupted(*_a: Any, **_k: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_ingest", _interrupted)
    assert _run(["--config", str(config), "ingest"]) == 130
    assert "re-run" in capsys.readouterr().err


class _SigintOnceEmbedder(_WordEmbedder):
    """A real Ctrl-C mid-embed: SIGINT makes ``asyncio.run`` cancel the main task (the
    waiter), not the job task — the job must still release its locks before state closes."""

    fired = False

    async def embed(self, texts: list[str]) -> list[Vector]:
        if not _SigintOnceEmbedder.fired:
            _SigintOnceEmbedder.fired = True
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(5)  # the cancel lands here
        return await super().embed(texts)


def test_real_sigint_mid_job_exits_130_and_next_ingest_finishes(config: Path, capsys) -> None:
    reg = _registry()
    reg.register("embedder", "fake", _SigintOnceEmbedder, FakeEmbedderConfig)
    assert _run(["--config", str(config), "ingest", "--quiet"], reg) == 130
    assert "re-run" in capsys.readouterr().err
    assert _run(["--config", str(config), "ingest", "--quiet"], reg) == 0  # locks were released
    assert "added 3" in capsys.readouterr().out


def test_no_command_prints_help(capsys) -> None:
    assert _run([]) == 2
    assert "ingest" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def test_status_before_any_ingest_does_not_create_state(
    config: Path, tmp_path: Path, capsys
) -> None:
    assert _run(["--config", str(config), "status"]) == 0
    assert "nothing indexed yet" in capsys.readouterr().out
    assert not _state_path(tmp_path).exists()


def test_status_after_ingest(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    capsys.readouterr()
    assert _run(["--config", str(config), "status"]) == 0
    out = capsys.readouterr().out
    assert "documents: 3" in out
    assert f"chunks: {len(_SERVER)}" in out
    assert "in progress: 0" in out


# ---------------------------------------------------------------------------
# clean
# ---------------------------------------------------------------------------


def test_clean_restores_missing_vectors_and_removes_orphans(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "ingest"]) == 0
    full = dict(_SERVER)
    lost = next(iter(_SERVER))
    del _SERVER[lost]
    _SERVER["orphan"] = ([0.0] * (len(_VOCAB) + 1), {"chunk_id": "orphan"})
    capsys.readouterr()
    assert _run(["--config", str(config), "clean"]) == 0
    out = capsys.readouterr().out
    assert "removed 1 orphan" in out
    assert "rebuilt 1 document" in out
    assert set(_SERVER) == set(full)


def test_clean_with_nothing_indexed(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "clean"]) == 0
    assert "nothing indexed yet" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# dry-run
# ---------------------------------------------------------------------------


def test_dry_run_never_touches_state_or_store(config: Path, tmp_path: Path, capsys) -> None:
    assert _run(["--config", str(config), "dry-run"], _registry(_ExplodingStore)) == 0
    assert not _state_path(tmp_path).exists()
    assert _EMBEDDED == []  # no --query -> nothing embedded
    assert "recursive" in capsys.readouterr().out


def test_dry_run_compares_every_chunker_and_size(config: Path, capsys) -> None:
    argv = ["--config", str(config), "dry-run", "--chunker", "recursive,fixed,section",
            "--chunk-size", "16,64"]  # fmt: skip
    assert _run(argv) == 0
    out = capsys.readouterr().out
    for name in ("recursive", "fixed", "section"):
        for size in ("16", "64"):
            assert f"{name} size={size}" in out
    assert "3 documents" in out


def test_dry_run_smaller_chunks_means_more_chunks(config: Path, docs: Path) -> None:
    (docs / "long.md").write_text("# Long\n\n" + " ".join(f"word{i}" for i in range(400)) + "\n")
    small = cli.chunk_stats(*_parsed_and_chunker(config, "recursive", 16))
    large = cli.chunk_stats(*_parsed_and_chunker(config, "recursive", 256))
    assert small.chunks > large.chunks
    assert small.max_tokens <= 16 < large.max_tokens


def _parsed_and_chunker(config: Path, name: str, size: int) -> tuple[list[Any], Any]:
    import asyncio

    from open_rag.config.settings import load_settings

    reg = _registry()
    settings = load_settings(config)
    parsed, _errors = asyncio.run(cli.parse_all(settings, reg, None))
    chunker = reg.build("chunker", name, cli.chunker_config(name, size, None))
    return parsed, chunker


def test_dry_run_skips_an_invalid_overlap_combo(config: Path, capsys) -> None:
    argv = ["--config", str(config), "dry-run", "--chunk-size", "8,64", "--overlap", "16"]
    assert _run(argv) == 0
    out = capsys.readouterr().out
    assert "recursive size=8" in out and "skipped" in out
    assert "recursive size=64" in out


def test_dry_run_unknown_chunker_is_a_usage_error(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "dry-run", "--chunker", "magic"]) == 2
    assert "magic" in capsys.readouterr().err


def test_dry_run_bad_size_is_a_usage_error(config: Path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        _run(["--config", str(config), "dry-run", "--chunk-size", "big"])
    assert exc.value.code == 2


def test_dry_run_path_overrides_configured_folder(config: Path, tmp_path: Path, capsys) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "one.md").write_text("# One\n\ndelta.\n")
    assert _run(["--config", str(config), "dry-run", "--path", str(other)]) == 0
    assert "1 document" in capsys.readouterr().out


def test_dry_run_reports_parse_failures_and_continues(config: Path, docs: Path, capsys) -> None:
    (docs / "broken.docx").write_bytes(b"not really a docx")
    assert _run(["--config", str(config), "dry-run"]) == 0
    captured = capsys.readouterr()
    assert "3 documents" in captured.out
    assert "broken.docx" in captured.err


def test_dry_run_empty_folder(tmp_path: Path, capsys) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    cfg = _write_config(tmp_path, empty)
    assert _run(["--config", str(cfg), "dry-run"]) == 1
    assert "no documents" in capsys.readouterr().err


def test_dry_run_query_ranks_the_matching_document_first(config: Path, capsys) -> None:
    argv = ["--config", str(config), "dry-run", "--query", "gamma", "--top-k", "1"]
    assert _run(argv) == 0
    out = capsys.readouterr().out
    hits = [line for line in out.splitlines() if line.strip().startswith("1.")]
    assert hits and _GAMMA_NAME in hits[0]


def test_dry_run_query_embeds_but_writes_nothing(config: Path, tmp_path: Path) -> None:
    argv = ["--config", str(config), "dry-run", "--query", "beta"]
    assert _run(argv, _registry(_ExplodingStore)) == 0
    assert _EMBEDDED  # the chunks + query were embedded in memory
    assert not _state_path(tmp_path).exists()


class _FailsFirstCallEmbedder(_WordEmbedder):
    """Real-world bug (bge-m3 via Ollama: 'unsupported value: NaN', HTTP 500): the provider
    fails on one batch. Here: the first embed call fails, later ones succeed."""

    calls = 0

    async def embed(self, texts: list[str]) -> list[Vector]:
        type(self).calls += 1
        if type(self).calls == 1:
            raise RuntimeError("failed to encode response: json: unsupported value: NaN")
        return await super().embed(texts)


def test_dry_run_one_failing_setup_does_not_end_the_comparison(config: Path, capsys) -> None:
    _FailsFirstCallEmbedder.calls = 0
    reg = _registry()
    reg.register("embedder", "fake", _FailsFirstCallEmbedder, FakeEmbedderConfig)
    argv = ["--config", str(config), "dry-run", "--chunk-size", "16,64", "--query", "gamma"]
    assert _run(argv, reg) == 1  # something failed -> non-zero, but the rest still ran
    captured = capsys.readouterr()
    assert "NaN" in captured.err and "recursive size=16" in captured.err
    assert "recursive size=64 (" in captured.out  # the second setup was still ranked


def test_dry_run_show_prints_sample_chunks(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "dry-run", "--show", "1"]) == 0
    assert "alpha" in capsys.readouterr().out.lower()


def test_dry_run_model_without_query_warns(config: Path, capsys) -> None:
    assert _run(["--config", str(config), "dry-run", "--model", "x"]) == 0
    assert "--query" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# small pure helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("nomic-embed-text", ("nomic-embed-text", None)),
        ("nomic-embed-text:latest", ("nomic-embed-text:latest", None)),
        ("mxbai-embed-large@1024", ("mxbai-embed-large", 1024)),
    ],
)
def test_parse_model_spec(spec: str, expected: tuple[str, int | None]) -> None:
    assert cli.parse_model_spec(spec) == expected


@pytest.mark.parametrize("spec", ["x@abc", "x@0", "@768", ""])
def test_parse_model_spec_rejects_bad_input(spec: str) -> None:
    with pytest.raises(ValueError):
        cli.parse_model_spec(spec)


def test_cosine() -> None:
    assert cli.cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cli.cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cli.cosine([0.0, 0.0], [1.0, 0.0]) == 0.0  # zero vector never divides by zero
    assert math.isfinite(cli.cosine([1e-300, 0.0], [1e-300, 0.0]))


def test_chunker_config_shapes() -> None:
    assert cli.chunker_config("section", 512, None) == {"type": "section", "max_chunk_size": 512}
    assert cli.chunker_config("semantic", 512, 64) == {"type": "semantic", "max_chunk_size": 512}
    assert cli.chunker_config("recursive", 512, None) == {
        "type": "recursive", "chunk_size": 512, "overlap": 64,
    }  # fmt: skip
    assert cli.chunker_config("fixed", 512, 10) == {
        "type": "fixed",
        "chunk_size": 512,
        "overlap": 10,
    }


def test_chunker_config_semantic_inherits_embedder_settings(tmp_path: Path) -> None:
    from open_rag.config.settings import load_settings

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "pipeline:\n"
        "  source: {type: local, path: ./data}\n"
        "  parser: {type: auto}\n"
        "  chunker: {type: recursive, chunk_size: 256, overlap: 32}\n"
        "  embedder: {type: ollama, host: http://localhost:11434, model: nomic-embed-text}\n"
        "  store: {type: fake}\n"
    )
    settings = load_settings(cfg)
    out = cli.chunker_config("semantic", 512, None, settings=settings)
    assert out == {
        "type": "semantic",
        "max_chunk_size": 512,
        "provider": "ollama",
        "embed_model": "nomic-embed-text",
        "base_url": "http://localhost:11434",
    }
