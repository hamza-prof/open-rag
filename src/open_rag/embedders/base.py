"""Shared embed machinery for the built-in embedders (M8): batching, the dim gate, the cache hook.

One free async helper (``_embed``) owns the provider-agnostic flow: truncation seam → cache
consult (key = ``core.ids.content_hash`` of the exact text sent, matching ``Chunk.content_hash``
so the M10 indexer's ``embeddings(model_version TEXT, content_hash TEXT, vector BLOB,
PRIMARY KEY(model_version, content_hash))`` table rounds-trips) → batched sends on the
provider-supplied ``send_batch`` → per-item fallback on a failed batch (edge 5.4: successes
banked, nothing re-billed) → dim validation of every vector, fresh or cached alike (edge 5.6)
→ ``Vector`` stamping. Provider retry (OpenAI/tenacity) lives inside ``send_batch``.

No base class: both providers share exactly this one function (chunkers' ``_ChunkerBase`` paid
for itself with nine shared methods; embedders share one). SDK imports stay in the plugins.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import SecretStr

from open_rag.core import Vector, ids
from open_rag.embedders._errors import EmbeddingDimensionError

__all__ = ["EmbeddingCache", "_embed", "_truncate_openai", "resolve_api_key"]

_OPENAI_MAX_INPUT_TOKENS = 8191


def resolve_api_key(
    explicit: SecretStr | None,
    env_var: str,
    dotenv_path: Path | None = None,
) -> str | None:
    """Resolve an API key from explicit config, environment variables, or a local ``.env`` file."""
    if explicit is not None:
        return explicit.get_secret_value()
    env_val = os.environ.get(env_var)
    if env_val:
        return env_val
    path = dotenv_path if dotenv_path is not None else Path(".env")
    if not path.is_file():
        return None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        if key.strip() != env_var:
            continue
        cleaned = val.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ('"', "'"):
            cleaned = cleaned[1:-1]
        return cleaned or None
    return None


@runtime_checkable
class EmbeddingCache(Protocol):
    """Cache hook for embeddings (edge 5.8). Default ``None`` = no cache; M10 backs it with the
    SQLite ``embeddings`` table in the ``StateStore``. Key is ``model_version + content_hash``."""

    async def get(self, model_version: str, content_hash: str) -> list[float] | None: ...

    async def put(self, model_version: str, content_hash: str, values: list[float]) -> None: ...


# ponytail: cache key omits dim — safe while each model id maps to one dim; a cache entry from
# another dim is the EmbeddingDimensionError case. Bake dim into the M10 row if that ever bites.
def _make_vector(values: list[float], model_version: str, dim: int) -> Vector:
    """The single Vector factory + dim gate (edge 5.6) — fresh and cached values pass here."""
    if len(values) != dim:
        raise EmbeddingDimensionError(f"{model_version}: expected dim {dim}, got {len(values)}")
    return Vector(chunk_id="", values=values, embed_dims=dim, embed_model=model_version)


def _truncate_openai(text: str, limit: int = _OPENAI_MAX_INPUT_TOKENS) -> str:
    """D3 truncation policy for OpenAI (client-side, tiktoken cl100k_base is exact for
    text-embedding-3). Short input is returned untouched; long input is cut at ``limit`` tokens."""
    if len(text) <= limit:  # chars is a ceiling on tokens (each token consumes ≥1 char)
        return text
    import tiktoken

    tokens = tiktoken.get_encoding("cl100k_base").encode(text)
    if len(tokens) <= limit:
        return text
    return tiktoken.get_encoding("cl100k_base").decode(tokens[:limit])


async def _embed(
    texts: list[str],
    *,
    send_batch: Callable[[list[str]], Awaitable[list[list[float]]]],
    model_version: str,
    dim: int,
    batch_size: int,
    cache: EmbeddingCache | None = None,
    truncate: Callable[[str], str] | None = None,
) -> list[Vector]:
    """Embed ``texts`` in token-bounded batches (edge 5.1/5.4/5.5/5.6/5.8 flow documented above);
    ``assert len(out) == len(texts)`` is the helper's own contract with its callers."""
    if not texts:
        return []

    sent = [truncate(t) if truncate is not None else t for t in texts]

    # Dedupe by cache key: identical texts send once, populate every position (review focus 5).
    keys = [ids.content_hash(text) for text in sent]
    key_texts: dict[str, str] = {}  # identical hash => identical text
    key_positions: dict[str, list[int]] = {}
    for position, (text, key) in enumerate(zip(sent, keys, strict=True)):
        key_texts.setdefault(key, text)
        key_positions.setdefault(key, []).append(position)

    out: list[Vector | None] = [None] * len(texts)
    missing: list[str] = []
    for key in dict.fromkeys(keys):
        if cache is not None:
            cached = await cache.get(model_version, key)
        else:
            cached = None
        if cached is not None:
            vector = _make_vector(cached, model_version, dim)
            for position in key_positions[key]:
                out[position] = vector
        else:
            missing.append(key)

    resolved: dict[str, list[float]] = {}

    async def bank(key: str, values: list[float]) -> None:
        """Dim-gate + stamp + cache-put one resolved vector (edge 5.6 before 5.8, never after)."""
        resolved[key] = _make_vector(values, model_version, dim).values
        if cache is not None:
            await cache.put(model_version, key, resolved[key])

    for start in range(0, len(missing), batch_size):
        batch_keys = missing[start : start + batch_size]
        batch = [key_texts[key] for key in batch_keys]
        try:
            values_list = await send_batch(batch)
        except Exception:
            # edge 5.4: a batch that fails (retries exhausted / non-retryable) falls back to
            # per-item sends. Each success is banked the moment it is paid for — a later
            # item's failure never costs an already-billed embedding. The failing item's
            # error propagates; the other batches banked already.
            for key in batch_keys:
                (item_values,) = await send_batch([key_texts[key]])  # wrong count fails loudly
                await bank(key, item_values)
            continue  # values banked above; skip the shared loop's second put
        for key, values in zip(batch_keys, values_list, strict=True):
            # strict: a provider returning the wrong vector count fails loudly, never truncates
            await bank(key, values)

    for key in resolved:
        vector = _make_vector(resolved[key], model_version, dim)
        for position in key_positions[key]:
            out[position] = vector
    assert len(out) == len(texts)
    return [vector for vector in out if vector is not None]
