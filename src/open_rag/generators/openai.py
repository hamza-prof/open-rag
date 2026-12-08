"""``OpenAIGenerator`` and ``OpenRouterGenerator`` — OpenAI-compatible chat completions."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt

from open_rag.config.models import OpenAIGeneratorConfig, OpenRouterGeneratorConfig
from open_rag.embedders.openai import _is_retryable, _WaitRetryAfter
from open_rag.interfaces.generator import ChatMessage, Generator
from open_rag.registry.registry import register

if TYPE_CHECKING:
    import openai

__all__ = ["OpenAIGenerator", "OpenRouterGenerator"]

_MAX_ATTEMPTS = 3
_WAIT_BASE = 0.25


class _OpenAICompatGenerator(Generator):
    """Shared OpenAI-compatible chat completion implementation with tenacity retry."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str | None,
        base_url: str | None,
        default_temperature: float,
        default_max_tokens: int | None,
        extra_headers: dict[str, str] | None = None,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self._provider = provider
        self._model = model
        self._api_key = api_key
        self._base_url = base_url
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._extra_headers = extra_headers or {}
        self._client = client

    @property
    def model_version(self) -> str:
        return f"{self._provider}:{self._model}"

    def _get_client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            import openai

            kwargs: dict[str, Any] = {
                "api_key": self._api_key,
                "base_url": self._base_url,
                "max_retries": 0,
            }
            if self._extra_headers:
                kwargs["default_headers"] = dict(self._extra_headers)
            self._client = openai.AsyncOpenAI(**kwargs)
        return self._client

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage(role="system", content=system))
        messages.append(ChatMessage(role="user", content=prompt))
        return await self.chat(messages, temperature=temperature, max_tokens=max_tokens)

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        if not messages:
            raise ValueError("messages must not be empty")
        client = self._get_client()
        temp = temperature if temperature != 0.0 else self._default_temperature
        limit = max_tokens if max_tokens is not None else self._default_max_tokens
        payload = [{"role": m.role, "content": m.content} for m in messages]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": payload,
            "temperature": temp,
        }
        if limit is not None:
            kwargs["max_tokens"] = limit

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(_MAX_ATTEMPTS),
            retry=retry_if_exception(_is_retryable),
            wait=_WaitRetryAfter(_WAIT_BASE),
            reraise=True,
        ):
            with attempt:
                resp = await client.chat.completions.create(**kwargs)
                if not resp.choices:
                    return ""
                return str(resp.choices[0].message.content or "")
        raise AssertionError("unreachable")


@register("generator", "openai", config_model=OpenAIGeneratorConfig)
class OpenAIGenerator(_OpenAICompatGenerator):
    """OpenAI chat-completions generator plugin."""

    __config_model__: type[BaseModel] = OpenAIGeneratorConfig

    def __init__(
        self,
        cfg: OpenAIGeneratorConfig,
        *,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        api_key = cfg.api_key.get_secret_value() if cfg.api_key is not None else None
        super().__init__(
            provider="openai",
            model=cfg.model,
            api_key=api_key,
            base_url=cfg.base_url,
            default_temperature=cfg.temperature,
            default_max_tokens=cfg.max_tokens,
            client=client,
        )


@register("generator", "openrouter", config_model=OpenRouterGeneratorConfig)
class OpenRouterGenerator(_OpenAICompatGenerator):
    """OpenRouter chat-completions generator plugin (reads ``OPENROUTER_API_KEY`` by default)."""

    __config_model__: type[BaseModel] = OpenRouterGeneratorConfig

    def __init__(
        self,
        cfg: OpenRouterGeneratorConfig,
        *,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        api_key = (
            cfg.api_key.get_secret_value()
            if cfg.api_key is not None
            else os.environ.get("OPENROUTER_API_KEY")
        )
        headers: dict[str, str] = {"X-Title": cfg.app_name}
        if cfg.site_url:
            headers["HTTP-Referer"] = cfg.site_url
        super().__init__(
            provider="openrouter",
            model=cfg.model,
            api_key=api_key,
            base_url=cfg.base_url,
            default_temperature=cfg.temperature,
            default_max_tokens=cfg.max_tokens,
            extra_headers=headers,
            client=client,
        )
