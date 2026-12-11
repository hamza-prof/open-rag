"""Unit and contract tests for ``OpenRouterEmbedder`` and ``resolve_api_key``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from open_rag.config.models import OpenRouterEmbedderConfig
from open_rag.embedders.base import resolve_api_key
from open_rag.embedders.openai import OpenRouterEmbedder
from open_rag.registry.registry import PluginRegistry
from tests.contracts.test_embedder_contract import EmbedderContract
from tests.unit.embedders._fakes import deterministic_values, mk_openai_client


@pytest.mark.contract
class TestOpenRouterEmbedderContract(EmbedderContract):
    @pytest.fixture
    def embedder(self) -> OpenRouterEmbedder:
        calls: list[dict[str, Any]] = []
        cfg = OpenRouterEmbedderConfig(dim=16)
        return OpenRouterEmbedder(cfg, client=mk_openai_client(calls, dim=16))


async def test_openrouter_defaults_headers_and_model_version() -> None:
    calls: list[dict[str, Any]] = []
    cfg = OpenRouterEmbedderConfig(site_url="https://example.org", app_name="OpenRAG-Test")
    assert cfg.model == "nvidia/nemotron-3.5-embed-1b:free"
    assert cfg.dim == 2048

    emb = OpenRouterEmbedder(cfg, client=mk_openai_client(calls, dim=2048))
    assert emb.model_version == "openrouter:nvidia/nemotron-3.5-embed-1b:free"
    out = await emb.embed(["hello", "world"])
    assert len(out) == 2
    assert out[0].values == deterministic_values("hello", 2048)
    assert calls[0]["model"] == "nvidia/nemotron-3.5-embed-1b:free"


def test_openrouter_client_builds_headers_and_resolves_dotenv_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    dotenv = tmp_path / ".env"
    dotenv.write_text('# comment\nOPENROUTER_API_KEY="sk-or-from-dotenv"\n', encoding="utf-8")

    assert resolve_api_key(None, "OPENROUTER_API_KEY", dotenv_path=dotenv) == "sk-or-from-dotenv"

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-from-env")
    assert resolve_api_key(None, "OPENROUTER_API_KEY", dotenv_path=dotenv) == "sk-or-from-env"

    cfg = OpenRouterEmbedderConfig(site_url="https://openrag.local", app_name="OpenRAG")
    emb = OpenRouterEmbedder(cfg)
    client = emb._get_client()
    assert client.api_key == "sk-or-from-env"
    assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
    assert client.default_headers.get("X-Title") == "OpenRAG"
    assert client.default_headers.get("HTTP-Referer") == "https://openrag.local"


def test_openrouter_entry_point_registered() -> None:
    reg = PluginRegistry()
    reg.load_plugins("embedder")
    assert "openrouter" in reg.names("embedder")
    built = reg.build("embedder", "openrouter", {"type": "openrouter"})
    assert isinstance(built, OpenRouterEmbedder)
