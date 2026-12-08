"""``OllamaGenerator`` — local/hosted Ollama ``/api/chat`` generator plugin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from open_rag.config.models import OllamaGeneratorConfig
from open_rag.interfaces.generator import ChatMessage, Generator
from open_rag.registry.registry import register

if TYPE_CHECKING:
    import ollama

__all__ = ["OllamaGenerator"]

_SEED = 42


@register("generator", "ollama", config_model=OllamaGeneratorConfig)
class OllamaGenerator(Generator):
    """Ollama chat/completion generator with lazy SDK import and deterministic default seed."""

    __config_model__: type[BaseModel] = OllamaGeneratorConfig

    def __init__(
        self,
        cfg: OllamaGeneratorConfig,
        *,
        client: ollama.AsyncClient | None = None,
    ) -> None:
        self._cfg = cfg
        self._client = client

    @property
    def model_version(self) -> str:
        return f"ollama:{self._cfg.model}"

    def _get_client(self) -> ollama.AsyncClient:
        if self._client is None:
            import ollama

            self._client = ollama.AsyncClient(host=self._cfg.host)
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
        temp = temperature if temperature != 0.0 else self._cfg.temperature
        limit = max_tokens if max_tokens is not None else self._cfg.max_tokens
        options: dict[str, Any] = {"seed": _SEED, "temperature": temp}
        if limit is not None:
            options["num_predict"] = limit
        payload = [{"role": m.role, "content": m.content} for m in messages]
        resp = await client.chat(model=self._cfg.model, messages=payload, options=options)
        content = getattr(getattr(resp, "message", None), "content", None)
        return str(content or "")
