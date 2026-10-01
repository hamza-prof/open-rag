"""``OllamaEmbedder`` (M8, primary) — the Ollama API ``/api/embed``.

Deterministic given fixed weights/device: the request pins ``options={"seed": 42, "num_ctx":
2048}`` (impl-plan §9.5) and the model id is stamped into ``model_version`` as
``ollama:{model}``` (Decision C: local Ollama is byte-deterministic; hosted APIs are not —
cosine-with-tolerance is the M9 store's job). Oversize policy (edge 5.3) is server-side
``truncate=True``. ``dim`` comes from config (edge 5.6 validated per vector by the shared
embed machinery, never probed). The embedding cache hook is a constructor kwarg — the SQLite
``StateStore`` backing lands in M10.

Self-registers as ``embedder: ollama``; entry point ``openrag.embedders.ollama``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from open_rag.config.models import OllamaEmbedderConfig
from open_rag.core import Vector
from open_rag.embedders.base import EmbeddingCache
from open_rag.registry.registry import register

if TYPE_CHECKING:
    import ollama

__all__ = ["OllamaEmbedder"]

_STRATEGY_VERSION_FMT = "ollama:{model}"

_SEED = 42
_NUM_CTX = 2048


@register("embedder", "ollama", config_model=OllamaEmbedderConfig)
class OllamaEmbedder:
    """Primary embedder: deterministic local/provider Ollama embeddings via ``/api/embed``.

    ``client`` is a test DI seam (a pre-built ``ollama.AsyncClient``); production paths
    build their own lazily on first use — the SDK import stays inside the method so the
    module imports in the skeleton install.
    """

    __config_model__: type[BaseModel] = OllamaEmbedderConfig

    def __init__(
        self,
        cfg: OllamaEmbedderConfig,
        *,
        cache: EmbeddingCache | None = None,
        client: ollama.AsyncClient | None = None,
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

    def _get_client(self) -> ollama.AsyncClient:
        if self._client is None:
            import ollama

            self._client = ollama.AsyncClient(host=self._cfg.host)
        return self._client

    async def _send_batch(self, batch: list[str]) -> list[list[float]]:
        client = self._get_client()
        resp = await client.embed(
            model=self._cfg.model,
            input=batch,
            truncate=True,  # edge 5.3: server-side truncation (D3)
            options={"seed": _SEED, "num_ctx": _NUM_CTX},
        )
        return [list(values) for values in resp.embeddings]

    async def embed(self, texts: list[str]) -> list[Vector]:
        from open_rag.embedders.base import _embed

        return await _embed(
            texts,
            send_batch=self._send_batch,
            model_version=self.model_version,
            dim=self.dim,
            batch_size=self._cfg.max_inputs_per_request,
            cache=self._cache,
            truncate=None,  # Ollama truncates server-side
        )
