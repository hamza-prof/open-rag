"""Generator interface — produce text completions from prompts or chat messages.

Used in Phase 2A for golden-dataset question drafting (human-reviewed) and reused in Phase 2B
for the retrieval playground and LLM-as-judge evaluation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from open_rag.interfaces._abc import enforce_overrides

__all__ = ["ChatMessage", "Generator", "GeneratorProtocol"]

ChatRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """One turn in a chat prompt."""

    role: ChatRole
    content: str


class Generator(ABC):
    """Internal ABC for LLM generators. Built-in generators subclass this."""

    @property
    @abstractmethod
    def model_version(self) -> str: ...

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...

    @abstractmethod
    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        enforce_overrides(cls, Generator, ("model_version", "generate", "chat"))


@runtime_checkable
class GeneratorProtocol(Protocol):
    """Public structural protocol — third-party generators satisfy this without the ABC."""

    @property
    def model_version(self) -> str: ...

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str: ...
