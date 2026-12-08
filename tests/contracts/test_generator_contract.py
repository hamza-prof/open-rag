"""Generator contract suite (Phase 2A). Every generator plugin must pass ``GeneratorContract``."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from open_rag.interfaces.generator import ChatMessage, GeneratorProtocol


class GeneratorContract:
    """Shared assertions for any ``Generator``. Subclass + override ``generator``."""

    @pytest.fixture
    def generator(self):  # noqa: ANN202
        raise NotImplementedError

    def test_satisfies_protocol(self, generator):
        assert isinstance(generator, GeneratorProtocol)

    def test_model_version_nonempty(self, generator):
        assert isinstance(generator.model_version, str)
        assert generator.model_version.strip() != ""

    async def test_generate_returns_nonempty_string(self, generator):
        out = await generator.generate("Say hello in one word.")
        assert isinstance(out, str)
        assert out != ""

    async def test_chat_returns_nonempty_string(self, generator):
        out = await generator.chat([ChatMessage(role="user", content="Ping")])
        assert isinstance(out, str)
        assert out != ""

    async def test_chat_empty_messages_raises_value_error(self, generator):
        with pytest.raises(ValueError):
            await generator.chat([])


@pytest.mark.contract
class TestFakeGeneratorContract(GeneratorContract):
    @pytest.fixture
    def generator(self):
        from open_rag.config.models import FakeGeneratorConfig
        from tests.contracts.fakes import FakeGenerator

        return FakeGenerator(FakeGeneratorConfig())


@pytest.mark.contract
class TestOllamaGeneratorContract(GeneratorContract):
    @pytest.fixture
    def generator(self):
        from open_rag.config.models import OllamaGeneratorConfig
        from open_rag.generators.ollama import OllamaGenerator

        class _FakeOllamaClient:
            async def chat(self, **kwargs: Any) -> Any:
                return type(
                    "_Resp",
                    (),
                    {"message": type("_Msg", (), {"content": "hello from ollama"})()},
                )()

        return OllamaGenerator(OllamaGeneratorConfig(), client=_FakeOllamaClient())


@pytest.mark.contract
class TestOpenAIGeneratorContract(GeneratorContract):
    @pytest.fixture
    def generator(self):
        import openai

        from open_rag.config.models import OpenAIGeneratorConfig
        from open_rag.generators.openai import OpenAIGenerator

        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hello from openai"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        client = openai.AsyncOpenAI(
            api_key="sk-test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        return OpenAIGenerator(OpenAIGeneratorConfig(), client=client)


@pytest.mark.contract
class TestOpenRouterGeneratorContract(GeneratorContract):
    @pytest.fixture
    def generator(self):
        import openai

        from open_rag.config.models import OpenRouterGeneratorConfig
        from open_rag.generators.openai import OpenRouterGenerator

        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-or-test",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "openrouter/free",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hello from openrouter"},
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
        return OpenRouterGenerator(OpenRouterGeneratorConfig(), client=client)
