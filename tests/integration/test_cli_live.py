"""Live CLI tests — the real ``openrag`` commands against a Qdrant container + real Ollama.

Proves the whole chain a user runs: config.yaml → auto parser on a mixed folder (md / txt /
html) → real embeddings → real vectors in Qdrant → a re-run that changes nothing → status →
dry-run comparing two real embedding models without writing anything. Skips cleanly without
docker or Ollama (the CI norm).
"""

from __future__ import annotations

import uuid
from pathlib import Path

import httpx
import pytest

from open_rag import cli

pytestmark = [pytest.mark.integration, pytest.mark.ollama]

_MODEL = "nomic-embed-text"  # 768 dims
# 1024 dims. Not "bge-m3": on GPU, Ollama 0.24 returns NaN for batches after a cold load.
_OTHER = "bge-m3-cpu"


def _require_models(*names: str) -> None:
    try:
        tags = httpx.get("http://localhost:11434/api/tags", timeout=5).json()["models"]
    except Exception as exc:  # pragma: no cover — no daemon is the CI norm
        pytest.skip(f"Ollama unavailable: {exc}")
    have = {m["name"].split(":")[0] for m in tags}
    missing = [n for n in names if n not in have]
    if missing:  # pragma: no cover
        pytest.skip(f"Ollama models not pulled: {missing}")


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    d = tmp_path / "docs"
    d.mkdir()
    (d / "solar.md").write_text(
        "# Solar panels\n\nSolar panels turn sunlight into electricity using photovoltaic cells.\n"
    )
    (d / "bread.txt").write_text("To bake bread, mix flour, water, yeast and salt, then knead.\n")
    (d / "rivers.html").write_text(
        "<html><body><h1>Rivers</h1><p>The Nile is one of the longest rivers on Earth.</p>"
        "</body></html>"
    )
    (d / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n")  # must be skipped, not an error
    return d


@pytest.fixture
def live(tmp_path: Path, corpus: Path, qdrant_container) -> tuple[Path, object, str]:  # noqa: ANN001
    collection = f"cli-{uuid.uuid4().hex[:12]}"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
pipeline:
  source:   {{type: local, path: "{corpus}"}}
  parser:   {{type: auto}}
  chunker:  {{type: recursive, chunk_size: 64, overlap: 8}}
  embedder: {{type: ollama, model: {_MODEL}}}
  store:
    type: qdrant
    host: {qdrant_container.get_container_host_ip()}
    grpc_port: {qdrant_container.get_exposed_port(6334)}
    collection: {collection}
state:
  path: "{tmp_path / "state" / "state.db"}"
""",
        encoding="utf-8",
    )
    client = qdrant_container.get_client()
    yield cfg, client, collection
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.close()


def _count(client: object, collection: str) -> int:
    return int(client.count(collection, exact=True).count)  # type: ignore[attr-defined]


def test_ingest_rerun_status_live(live, tmp_path: Path, capsys) -> None:  # noqa: ANN001
    _require_models(_MODEL)
    cfg, client, collection = live

    assert cli.main(["--config", str(cfg), "ingest"]) == 0
    out = capsys.readouterr().out
    assert "added 3" in out
    first = _count(client, collection)
    assert first > 0
    assert (tmp_path / "state" / "state.db").is_file()

    assert cli.main(["--config", str(cfg), "ingest"]) == 0
    assert "up to date" in capsys.readouterr().out
    assert _count(client, collection) == first  # re-run wrote nothing

    assert cli.main(["--config", str(cfg), "status"]) == 0
    status = capsys.readouterr().out
    assert "documents: 3" in status
    assert f"chunks: {first}" in status


def test_dry_run_compares_two_real_models_and_writes_nothing(live, tmp_path: Path, capsys) -> None:  # noqa: ANN001
    _require_models(_MODEL, _OTHER)
    cfg, client, collection = live
    argv = [
        "--config", str(cfg), "dry-run",
        "--chunker", "recursive,section", "--chunk-size", "32,128",
        "--query", "how do solar panels make power?",
        "--model", f"{_MODEL},{_OTHER}@1024", "--top-k", "1",
    ]  # fmt: skip
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert f"ollama:{_MODEL}" in out and f"ollama:{_OTHER}" in out
    top_hits = [line for line in out.splitlines() if line.strip().startswith("1.")]
    assert len(top_hits) == 2 * 4  # 2 models x 4 setups
    assert all("solar.md" in line for line in top_hits)  # every setup finds the right passage
    assert not (tmp_path / "state").exists()
    assert not client.collection_exists(collection)  # type: ignore[attr-defined]


def test_dry_run_wrong_dim_gives_a_hint(live, capsys) -> None:  # noqa: ANN001
    _require_models(_OTHER)
    cfg, _client, _collection = live
    argv = ["--config", str(cfg), "dry-run", "--query", "rivers", "--model", _OTHER]
    assert cli.main(argv) == 1  # the model could not be compared -> non-zero
    assert "NAME@DIM" in capsys.readouterr().err
