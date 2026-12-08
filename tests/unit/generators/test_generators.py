"""Unit tests for Generator plugins, Evaluator config validation, and OpenRouter support."""

from __future__ import annotations

import json
from typing import Any

import httpx
import openai
import pytest
from pydantic import SecretStr, ValidationError

from open_rag.config.models import (
    OllamaGeneratorConfig,
    OpenAIEmbedderConfig,
    OpenAIGeneratorConfig,
    OpenRouterGeneratorConfig,
    RetrievalEvaluatorConfig,
)
from open_rag.embedders.openai import OpenAIEmbedder
from open_rag.generators.ollama import OllamaGenerator
from open_rag.generators.openai import OpenAIGenerator, OpenRouterGenerator
from open_rag.interfaces.generator import ChatMessage, Generator, GeneratorProtocol
from open_rag.registry.registry import PluginRegistry


def test_generator_init_subclass_rejects_missing_override() -> None:
    with pytest.raises(TypeError):

        class _BadGenerator(Generator):
            @property
            def model_version(self) -> str:
                return "x"

            async def generate(
                self,
                prompt: str,
                *,
                system: str | None = None,
                temperature: float = 0.0,
                max_tokens: int | None = None,
            ) -> str:
                return prompt

            # `chat` missing -> TypeError at class definition


def test_retrieval_evaluator_config_validation_edges() -> None:
    with pytest.raises(ValidationError):
        RetrievalEvaluatorConfig(token_budget=0)
    with pytest.raises(ValidationError):
        RetrievalEvaluatorConfig(k_values=[])
    with pytest.raises(ValidationError):
        RetrievalEvaluatorConfig(k_values=[5, 0])
    with pytest.raises(ValidationError):
        RetrievalEvaluatorConfig(hit_threshold=0.0)
    with pytest.raises(ValidationError):
        RetrievalEvaluatorConfig(hit_threshold=1.5)

    cfg = RetrievalEvaluatorConfig()
    assert cfg.token_budget == 2048
    assert cfg.k_values == [5]
    assert cfg.hit_threshold == 0.5


def test_secret_str_never_leaks_on_generator_or_embedder_configs() -> None:
    secret = "sk-secret-do-not-leak"
    g1 = OpenAIGeneratorConfig(api_key=SecretStr(secret))
    g2 = OpenRouterGeneratorConfig(api_key=SecretStr(secret))
    e1 = OpenAIEmbedderConfig(api_key=SecretStr(secret), base_url="https://openrouter.ai/api/v1")

    for obj in (g1, g2, e1):
        assert secret not in repr(obj)
        assert secret not in str(obj)
        assert secret not in obj.model_dump_json()


async def test_ollama_generator_passes_system_and_seed() -> None:
    captured: list[dict[str, Any]] = []

    class _Client:
        async def chat(self, **kwargs: Any) -> Any:
            captured.append(kwargs)
            return type("_R", (), {"message": type("_M", (), {"content": "answer"})()})()

    gen = OllamaGenerator(OllamaGeneratorConfig(model="llama3.2"), client=_Client())
    assert isinstance(gen, GeneratorProtocol)
    assert gen.model_version == "ollama:llama3.2"

    res = await gen.generate("hi", system="be brief", temperature=0.2, max_tokens=50)
    assert res == "answer"
    assert captured[0]["model"] == "llama3.2"
    assert captured[0]["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"},
    ]
    assert captured[0]["options"]["temperature"] == 0.2
    assert captured[0]["options"]["num_predict"] == 50


async def test_openai_and_openrouter_retry_429_and_fail_fast_on_400() -> None:
    calls: list[dict[str, Any]] = []
    attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        calls.append(json.loads(request.content.decode("utf-8")))
        if attempts == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "0"},
                json={"error": {"message": "rate limited", "type": "rate_limit"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 1,
                "model": "openrouter/free",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    client = openai.AsyncOpenAI(
        api_key="sk-or-test",
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
    )
    gen = OpenRouterGenerator(OpenRouterGeneratorConfig(model="openrouter/free"), client=client)
    assert gen.model_version == "openrouter:openrouter/free"
    out = await gen.chat([ChatMessage(role="user", content="test")])
    assert out == "ok"
    assert len(calls) == 2

    # 400 Bad Request must NOT retry
    bad_calls = 0

    def _bad_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_calls
        bad_calls += 1
        return httpx.Response(400, json={"error": {"message": "bad input"}})

    bad_client = openai.AsyncOpenAI(
        api_key="sk-test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_bad_handler)),
    )
    oa_gen = OpenAIGenerator(OpenAIGeneratorConfig(), client=bad_client)
    with pytest.raises(openai.BadRequestError):
        await oa_gen.generate("bad")
    assert bad_calls == 1


def test_openrouter_generator_and_embedder_use_openrouter_api_key_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-from-env")

    gen = OpenRouterGenerator(OpenRouterGeneratorConfig())
    client = gen._get_client()
    assert str(client.base_url).startswith("https://openrouter.ai/api/v1")
    assert client.api_key == "sk-or-from-env"

    emb = OpenAIEmbedder(
        OpenAIEmbedderConfig(
            model="openai/text-embedding-3-small",
            base_url="https://openrouter.ai/api/v1",
        )
    )
    emb_client = emb._get_client()
    assert str(emb_client.base_url).startswith("https://openrouter.ai/api/v1")
    assert emb_client.api_key == "sk-or-from-env"


def test_builtin_generators_register_via_entry_points() -> None:
    reg = PluginRegistry()
    reg.load_plugins("generator")
    assert set(reg.names("generator")) >= {"ollama", "openai", "openrouter"}
