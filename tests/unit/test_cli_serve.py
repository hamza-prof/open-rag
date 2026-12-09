"""Unit tests for the ``openrag serve`` CLI shortcut (M12)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from open_rag.cli import main

_FAKE_CFG = """
pipeline:
  source:   {type: fake, docs: []}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
"""


def test_cli_serve_defaults(tmp_path: Path, monkeypatch: Any) -> None:
    import uvicorn

    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_CFG, encoding="utf-8")

    calls: list[tuple[Any, str, int, bool]] = []

    def fake_run(app: Any, *, host: str, port: int, reload: bool = False) -> None:
        calls.append((app, host, port, reload))

    monkeypatch.setattr(uvicorn, "run", fake_run)
    rc = main(["--config", str(cfg), "serve"])
    assert rc == 0
    assert len(calls) == 1
    app_arg, host, port, reload = calls[0]
    assert host == "127.0.0.1"
    assert port == 8000
    assert reload is False
    assert getattr(app_arg, "title", None) == "OpenRAG API"


def test_cli_serve_custom_host_port_and_reload(tmp_path: Path, monkeypatch: Any) -> None:
    import uvicorn

    cfg = tmp_path / "custom.yaml"
    cfg.write_text(_FAKE_CFG, encoding="utf-8")

    calls: list[tuple[Any, str, int, bool]] = []

    def fake_run(app: Any, *, host: str, port: int, reload: bool = False) -> None:
        calls.append((app, host, port, reload))

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.delenv("OPENRAG_CONFIG_PATH", raising=False)
    rc = main(["--config", str(cfg), "serve", "--host", "0.0.0.0", "--port", "9090", "--reload"])
    assert rc == 0
    assert calls == [("open_rag.api.main:app", "0.0.0.0", 9090, True)]
    assert os.environ.get("OPENRAG_CONFIG_PATH") == str(cfg)


def test_cli_serve_invalid_port_exits_2(tmp_path: Path, capsys: Any) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_CFG, encoding="utf-8")

    assert main(["--config", str(cfg), "serve", "--port", "0"]) == 2
    assert main(["--config", str(cfg), "serve", "--port", "70000"]) == 2
    assert "port" in capsys.readouterr().err
