"""Shared offline test helpers for embedder unit/contract tests (M8).

Mirrors ``tests/unit/chunkers/_builders.py``: pure test infrastructure, no production logic.
``deterministic_values`` uses the same sha256 recipe as ``tests/contracts/fakes.py::FakeEmbedder``
so mock responses and fake-plugin vectors are mentally interchangeable.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import httpx

_OLLAMA_EMBED_PATH = "/api/embed"


def ollama_transport(
    calls: list[dict[str, Any]],
    *,
    dim: int = 768,
    respond: Any | None = None,
) -> httpx.MockTransport:
    """Mock Ollama ``/api/embed``: records request bodies, echoes deterministic vectors.

    ``respond(request_count, body)`` overrides the response fully (edge injection:
    dim mismatches, 5xx, ...); by default each input text gets ``deterministic_values``.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == _OLLAMA_EMBED_PATH
        body = json.loads(request.content)
        calls.append(body)
        if respond is not None:
            return respond(len(calls), body)
        texts = body["input"]
        assert isinstance(texts, list)
        return httpx.Response(
            200,
            json={"embeddings": [deterministic_values(t, dim) for t in texts]},
        )

    return httpx.MockTransport(handler)


def mk_ollama_client(
    calls: list[dict[str, Any]],
    *,
    dim: int = 768,
    respond: Any | None = None,
) -> Any:
    import ollama

    return ollama.AsyncClient(
        host="http://test", transport=ollama_transport(calls, dim=dim, respond=respond)
    )


__all__ = ["FakeCache", "deterministic_values", "mk_ollama_client", "ollama_transport"]


def deterministic_values(text: str, dim: int) -> list[float]:
    """Same recipe as ``FakeEmbedder``: sha256-of-text → floats in [-1, 1], zero-padded."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    vals = [(b / 127.5) - 1.0 for b in digest[:dim]]
    return vals + [0.0] * (dim - len(vals))


class FakeCache:
    """In-memory ``EmbeddingCache`` test double with hit/miss counters."""

    def __init__(self) -> None:
        self._store: dict[str, list[float]] = {}
        self.hits = 0
        self.misses = 0
        self.puts: list[tuple[str, str, list[float]]] = []

    def seed(self, model_version: str, content_hash: str, values: list[float]) -> None:
        self._store[f"{model_version}|{content_hash}"] = values

    async def get(self, model_version: str, content_hash: str) -> list[float] | None:
        values = self._store.get(f"{model_version}|{content_hash}")
        if values is None:
            self.misses += 1
        else:
            self.hits += 1
        return None if values is None else list(values)

    async def put(self, model_version: str, content_hash: str, values: list[float]) -> None:
        self._store[f"{model_version}|{content_hash}"] = list(values)
        self.puts.append((model_version, content_hash, values))

    def __contains__(self, key: object) -> bool:  # test convenience
        assert isinstance(key, str)
        return any(k.endswith(key) for k in self._store)

    def dump(self) -> dict[str, Any]:
        return dict(self._store)
