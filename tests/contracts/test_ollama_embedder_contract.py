"""``OllamaEmbedder`` against the shared ``EmbedderContract`` (M8)."""

from __future__ import annotations

from typing import Any

import pytest

from open_rag.config.models import OllamaEmbedderConfig
from open_rag.embedders.ollama import OllamaEmbedder
from tests.contracts.test_embedder_contract import EmbedderContract
from tests.unit.embedders._fakes import mk_ollama_client


@pytest.mark.contract
class TestOllamaEmbedderContract(EmbedderContract):
    @pytest.fixture
    def embedder(self):
        calls: list[dict[str, Any]] = []
        cfg = OllamaEmbedderConfig(max_inputs_per_request=2)  # exercises batching in-suite
        return OllamaEmbedder(cfg, client=mk_ollama_client(calls, dim=cfg.dim))
