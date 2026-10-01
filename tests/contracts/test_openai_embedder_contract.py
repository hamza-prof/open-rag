"""``OpenAIEmbedder`` against the shared ``EmbedderContract`` (M8)."""

from __future__ import annotations

from typing import Any

import pytest

from open_rag.config.models import OpenAIEmbedderConfig
from open_rag.embedders.openai import OpenAIEmbedder
from tests.contracts.test_embedder_contract import EmbedderContract
from tests.unit.embedders._fakes import mk_openai_client


@pytest.mark.contract
class TestOpenAIEmbedderContract(EmbedderContract):
    @pytest.fixture
    def embedder(self):
        calls: list[dict[str, Any]] = []
        cfg = OpenAIEmbedderConfig(max_inputs_per_request=2)  # exercises batching in-suite
        return OpenAIEmbedder(cfg, client=mk_openai_client(calls, dim=cfg.dim))
