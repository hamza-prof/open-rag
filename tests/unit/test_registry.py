"""Unit tests for the plugin registry (M3) — cross-ref edge-cases.md §8.

Covers: happy-path register+build (Fake*), entry-point isolation (edge 8.4), duplicate last-wins
warning, unknown-name lookup (edge 8.6 get), and fail-fast at startup (edge 8.6 validate_pipeline).
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from open_rag.registry.registry import PluginRegistry

# ---------------------------------------------------------------------------
# Synthetic plugin fixtures (no real providers in M3)
# ---------------------------------------------------------------------------


class _SyntheticConfig(BaseModel):
    type: str = "synthetic"
    label: str = "default"


class _SyntheticPlugin:
    __config_model__ = _SyntheticConfig

    def __init__(self, cfg: _SyntheticConfig) -> None:
        self.label = cfg.label


# ---------------------------------------------------------------------------
# Happy path — register + build a Fake* (edge-cases §8 happy path)
# ---------------------------------------------------------------------------


def test_registry_registers_and_builds_fake() -> None:
    from tests.contracts.fakes import FakeSource, register_fakes

    reg = PluginRegistry()
    register_fakes(reg)
    assert "fake" in reg.names("source")
    instance = reg.build("source", "fake", {"type": "fake", "docs": []})
    assert isinstance(instance, FakeSource)


def test_registry_build_passes_config_to_plugin() -> None:
    reg = PluginRegistry()
    reg.register("parser", "synthetic", _SyntheticPlugin, _SyntheticConfig)
    instance = reg.build("parser", "synthetic", {"type": "synthetic", "label": "hello"})
    assert isinstance(instance, _SyntheticPlugin)
    assert instance.label == "hello"


# ---------------------------------------------------------------------------
# Edge 8.4 — a broken entry point is isolated; good entry points still load
# ---------------------------------------------------------------------------


class _FakeEP:
    """Minimal stand-in for importlib.metadata.EntryPoint."""

    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


class _FakeEPs:
    """Minimal stand-in for EntryPoints (supports .select)."""

    def __init__(self, eps: list[_FakeEP]) -> None:
        self._eps = eps

    def select(self, group: str | None = None) -> list[_FakeEP]:
        return self._eps


def test_registry_bad_plugin_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    import open_rag.registry.registry as reg_mod

    good = _SyntheticPlugin  # has __config_model__

    def boom() -> Any:
        raise ImportError("simulated broken import")

    eps = _FakeEPs(
        [
            _FakeEP("bad", boom),
            _FakeEP("good", lambda: good),
        ]
    )
    monkeypatch.setattr(reg_mod, "entry_points", lambda: eps)

    reg = PluginRegistry()
    reg.load_plugins("parser")  # must NOT raise
    assert "good" in reg.names("parser")
    assert "bad" not in reg.names("parser")


def test_registry_plugin_missing_config_model_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    import open_rag.registry.registry as reg_mod

    class _NoConfig:
        pass

    eps = _FakeEPs([_FakeEP("noconfig", lambda: _NoConfig)])
    monkeypatch.setattr(reg_mod, "entry_points", lambda: eps)

    reg = PluginRegistry()
    reg.load_plugins("parser")
    assert "noconfig" not in reg.names("parser")


# ---------------------------------------------------------------------------
# Duplicate registration — last wins, with a warning
# ---------------------------------------------------------------------------


def test_registry_duplicate_last_wins_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    reg = PluginRegistry()

    class _A:
        __config_model__ = _SyntheticConfig

    class _B:
        __config_model__ = _SyntheticConfig

    reg.register("parser", "dup", _A, _SyntheticConfig)
    with caplog.at_level("WARNING", logger="open_rag.registry"):
        reg.register("parser", "dup", _B, _SyntheticConfig)
    assert reg.get("parser", "dup").cls is _B
    assert any("duplicate" in r.message.lower() for r in caplog.records)


def test_registry_same_class_reregistered_is_silent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Loading a built-in's entry point imports its module, whose ``@register`` already
    registered it on the default registry; registering the identical spec again is not a
    duplicate and must not warn (the CLI printed 15 such warnings per command)."""
    reg = PluginRegistry()

    class _A:
        __config_model__ = _SyntheticConfig

    reg.register("parser", "same", _A, _SyntheticConfig)
    with caplog.at_level("WARNING", logger="open_rag.registry"):
        reg.register("parser", "same", _A, _SyntheticConfig)
    assert reg.get("parser", "same").cls is _A
    assert not caplog.records


def test_default_registry_load_plugins_is_quiet(caplog: pytest.LogCaptureFixture) -> None:
    from open_rag.registry.registry import default_registry

    with caplog.at_level("WARNING", logger="open_rag.registry"):
        for kind in ("source", "parser", "metadata", "chunker", "embedder", "store"):
            default_registry._loaded_kinds.discard(kind)  # force a fresh discovery pass
            default_registry.load_plugins(kind)
    assert not [r for r in caplog.records if "duplicate" in r.message.lower()]


# ---------------------------------------------------------------------------
# Edge 8.6 — unknown name (get) + fail-fast at startup (validate_pipeline)
# ---------------------------------------------------------------------------


def test_registry_unknown_raises_with_available() -> None:
    reg = PluginRegistry()
    reg.register("embedder", "fake", _SyntheticPlugin, _SyntheticConfig)
    with pytest.raises(KeyError) as excinfo:
        reg.get("embedder", "ollama")
    msg = str(excinfo.value)
    assert "ollama" in msg
    assert "fake" in msg  # lists available names so the user can self-correct


def test_registry_fail_fast_at_startup(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A config whose `type` is a valid union member (ollama) but whose plugin isn't registered
    yet must fail at `validate_pipeline` (startup), not at first use (edge 8.6)."""
    from open_rag.config.settings import load_settings
    from tests.contracts.fakes import register_fakes

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
pipeline:
  source:   {type: fake, docs: []}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: ollama}
  store:    {type: fake}
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    reg = PluginRegistry()
    register_fakes(reg)  # only `fake` is registered; `ollama` is not
    with pytest.raises(KeyError) as excinfo:
        reg.validate_pipeline(settings)
    assert "ollama" in str(excinfo.value)


def test_registry_validate_pipeline_passes_for_all_fake(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from open_rag.config.settings import load_settings
    from tests.contracts.fakes import register_fakes

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
pipeline:
  source:   {type: fake, docs: []}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    reg = PluginRegistry()
    register_fakes(reg)
    reg.validate_pipeline(settings)  # must not raise
