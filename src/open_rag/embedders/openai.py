"""``OpenAIEmbedder`` (M8) — the OpenAI embeddings API as the interface proof.

Provider-specific bits on top of the shared ``_embed`` machinery: client-side
truncation via ``_truncate_openai`` (edge 5.3, tiktoken ceiling in ``base.py``), tenacity
retry honoring the provider's ``Retry-After`` (edge 5.5: 429 and >=500; connection errors
always), and batch cap from config (``max_inputs_per_request=512``). The SDK client is
self-built with ``max_retries=0`` — tenacity is the only retry layer (double retry would
multiply attempts and billing). ``model_version`` is ``openai:{model}`` (Decision C:
hosted APIs are not deterministic — cosine-with-tolerance is the M9 store's job). The
embedding cache hook is a constructor kwarg — the SQLite ``StateStore`` backing lands in
M10.

Self-registers as ``embedder: openai``; entry point ``openrag.embedders.openai``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from pydantic import BaseModel
from tenacity import retry_if_exception

from open_rag.config.models import OpenAIEmbedderConfig
from open_rag.core import Vector
from open_rag.embedders.base import EmbeddingCache, _truncate_openai
from open_rag.registry.registry import register

if TYPE_CHECKING:
    import openai
    from tenacity import RetryCallState

__all__ = ["OpenAIEmbedder"]

_STRATEGY_VERSION_FMT = "openai:{model}"

_MAX_ATTEMPTS = 3
_WAIT_BASE = 0.25  # seconds; exp backoff base when no/invalid Retry-After


def _is_retryable(exc: BaseException) -> bool:
    """OpenAI retry policy: connection errors always; HTTP 429 and >=500; nothing else.

    The SDK's own retry layer is disabled (``max_retries=0``) so this is authoritative."""
    import openai

    if isinstance(exc, openai.APIConnectionError):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


class _WaitRetryAfter:
    """tenacity wait: sleep the ``Retry-After`` seconds when sent; otherwise exp backoff.

    The HTTP-date form of ``Retry-After`` (a wall-clock date header) is not computed —
    float-parse failure falls through to exponential backoff rather than hang or crash."""

    def __init__(self, wait_base: float) -> None:
        self._wait_base = wait_base

    def __call__(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        response = getattr(exc, "response", None)
        raw = response.headers.get("retry-after") if response is not None else None
        if raw is not None:
            try:
                return max(float(raw), 0.0)
            except ValueError:
                pass  # HTTP-date / malformed header → exp backoff below
        attempt = retry_state.attempt_number or 1  # stubs type it int | None
        return float(self._wait_base * 2 ** (attempt - 1))


@register("embedder", "openai", config_model=OpenAIEmbedderConfig)
class OpenAIEmbedder:
    """Hosted-API embedder proving the interface: same ``EmbedderContract``, zero core edits.

    ``client`` is a test DI seam (a pre-built ``openai.AsyncOpenAI`` with a MockTransport);
    production paths build their own lazily on first use — the SDK import stays inside the
    method so the module imports in the skeleton install.
    """

    __config_model__: type[BaseModel] = OpenAIEmbedderConfig

    def __init__(
        self,
        cfg: OpenAIEmbedderConfig,
        *,
        cache: EmbeddingCache | None = None,
        client: openai.AsyncOpenAI | None = None,
    ) -> None:
        self._cfg = cfg
        self._cache = cache
        self._client = client

    @property
    def model_version(self) -> str:
        return _STRATEGY_VERSION_FMT.format(model=self._cfg.model)

    @property
    def dim(self) -> int:
        return self._cfg.dim

    def _get_client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            import openai

            api_key = (
                self._cfg.api_key.get_secret_value() if self._cfg.api_key is not None else None
            )
            if (
                api_key is None
                and self._cfg.base_url
                and "openrouter.ai" in self._cfg.base_url.lower()
            ):
                api_key = os.environ.get("OPENROUTER_API_KEY")
            self._client = openai.AsyncOpenAI(
                api_key=api_key,
                base_url=self._cfg.base_url,
                max_retries=0,
            )
        return self._client

    async def _send_batch(self, batch: list[str]) -> list[list[float]]:
        from tenacity import AsyncRetrying, stop_after_attempt

        client = self._get_client()
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(_MAX_ATTEMPTS),
            retry=retry_if_exception(_is_retryable),
            wait=_WaitRetryAfter(_WAIT_BASE),
            reraise=True,
        ):
            with attempt:
                resp = await client.embeddings.create(model=self._cfg.model, input=batch)
                return [
                    list(d.embedding) for d in sorted(resp.data, key=lambda item: item.index)
                ]  # success exits the retry loop; a recorded 429/5xx falls to the next attempt
        raise AssertionError("unreachable")  # reraise=True: exhaustion raises, never arrives

    async def embed(self, texts: list[str]) -> list[Vector]:
        from open_rag.embedders.base import _embed

        return await _embed(
            texts,
            send_batch=self._send_batch,
            model_version=self.model_version,
            dim=self.dim,
            batch_size=self._cfg.max_inputs_per_request,
            cache=self._cache,
            truncate=_truncate_openai,  # edge 5.3: client-side truncation (D3)
        )
