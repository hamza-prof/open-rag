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


__all__ = [
    "FakeCache",
    "deterministic_values",
    "mk_ollama_client",
    "mk_openai_client",
    "ollama_transport",
    "openai_transport",
]


def openai_response(
    body: dict[str, Any], *, dim: int = 1536, order: list[int] | None = None
) -> httpx.Response:
    """A 200 ``/v1/embeddings`` response for the request ``body``; ``order`` scrambles the
    ``data`` list to prove the embedder re-sorts by ``index``."""
    texts = body["input"]
    data = [{"index": i, "embedding": deterministic_values(t, dim)} for i, t in enumerate(texts)]
    if order is not None:
        data = [data[i] for i in order]
    return httpx.Response(
        200,
        json={
            "data": data,
            "model": "text-embedding-3-small",
            "object": "list",
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        },
    )


def openai_error(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        headers=headers or {},
        json={"error": {"message": "boom", "type": "server_error", "code": None}},
    )


def openai_transport(
    calls: list[dict[str, Any]],
    *,
    script: list[Any] | None = None,
    dim: int = 1536,
    order: list[int] | None = None,
) -> httpx.MockTransport:
    """Mock OpenAI ``/v1/embeddings``: records request bodies; ``script`` entries (one per
    call, in order) are either ``httpx.Response``-like callables taking the parsed body or
    plain ``httpx.Response``; entries are consumed in order, past-the-end falls back to a
    200 deterministic response."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/embeddings")
        body = json.loads(request.content)
        calls.append(body)
        step: Any = None
        if script:
            step = script.pop(0)
        if step is None:
            return openai_response(body, dim=dim, order=order)
        return step(body) if callable(step) else step

    return httpx.MockTransport(handler)


def mk_openai_client(
    calls: list[dict[str, Any]],
    *,
    script: list[Any] | None = None,
    dim: int = 1536,
    order: list[int] | None = None,
    api_key: str = "test-key",
) -> Any:
    import openai

    transport = openai_transport(calls, script=script, dim=dim, order=order)
    http = httpx.AsyncClient(transport=transport)
    return openai.AsyncOpenAI(api_key=api_key, max_retries=0, http_client=http)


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
