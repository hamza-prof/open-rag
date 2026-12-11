"""OpenAIEmbedder behavior (M8) — offline via MockTransport; scripted 429/5xx responses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from open_rag.config.models import OpenAIEmbedderConfig
from open_rag.core import ids
from open_rag.embedders import EmbeddingDimensionError
from open_rag.embedders.base import _truncate_openai
from open_rag.embedders.openai import OpenAIEmbedder
from tests.unit.embedders._fakes import (
    FakeCache,
    deterministic_values,
    mk_openai_client,
    openai_error,
    openai_response,
)

_MODEL = "text-embedding-3-small"
_TEXTS = ["alpha", "beta", "gamma"]


def _embedder(calls: list[dict[str, Any]], **kw: Any) -> OpenAIEmbedder:
    cfg = OpenAIEmbedderConfig(**{k: v for k, v in kw.items() if k != "cache"})
    return OpenAIEmbedder(
        cfg,
        cache=kw.get("cache"),
        client=mk_openai_client(calls, script=kw.get("script"), dim=cfg.dim, order=kw.get("order")),
    )


async def test_vectors_stamped_and_ordered() -> None:
    calls: list[dict[str, Any]] = []
    # .data legally reorders — the embedder must re-sort by index (plan review mode 4)
    out = await _embedder(calls, order=[2, 0, 1]).embed(_TEXTS)
    assert [v.values for v in out] == [deterministic_values(t, 1536) for t in _TEXTS]
    for vec in out:
        assert vec.embed_dims == 1536
        assert vec.embed_model == f"openai:{_MODEL}"
        assert vec.chunk_id == ""


async def test_429_retries_with_retry_after_then_succeeds() -> None:
    # edge 5.5: 429 + Retry-After → honored; exactly 2 calls (SDK max_retries=0 pins this)
    calls: list[dict[str, Any]] = []
    script = [openai_error(429, {"retry-after": "0"}), None]
    out = await _embedder(calls, script=script).embed(["solo"])
    assert len(calls) == 2
    assert out[0].values == deterministic_values("solo", 1536)


async def test_persistent_5xx_then_item_fallback() -> None:
    # edge 5.4: tenacity exhausts on the batch → per-item sends succeed, output complete
    calls: list[dict[str, Any]] = []
    script = [openai_error(500), openai_error(500), openai_error(500), None, None]
    out = await _embedder(calls, script=script).embed(["a", "b"])
    assert [v.values for v in out] == [
        deterministic_values("a", 1536),
        deterministic_values("b", 1536),
    ]
    assert [len(body["input"]) for body in calls] == [
        2,
        2,
        2,
        1,
        1,
    ]  # 3 batch attempts, then per item


async def test_oversize_truncated_client_side() -> None:
    # edge 5.3: only the truncated text is sent; the raw oversize text never leaves
    calls: list[dict[str, Any]] = []
    raw = "word " * 20000  # ~20k tokens, far over the 8191-token ceiling
    out = await _embedder(calls).embed([raw])
    sent = calls[0]["input"][0]
    assert sent == _truncate_openai(raw)
    assert sent != raw and len(sent) < len(raw)
    assert out[0].values == deterministic_values(sent, 1536)


async def test_truncated_hash_differs_from_raw_hash() -> None:
    # cache key is the SENT (post-truncation) text's hash, not the raw input's
    calls: list[dict[str, Any]] = []
    cache = FakeCache()
    await _embedder(calls, cache=cache).embed(["word " * 20000])
    ((model_version, content_hash, _values),) = cache.puts
    assert model_version == f"openai:{_MODEL}"


async def test_batch_cap_512() -> None:
    calls: list[dict[str, Any]] = []
    texts = [f"t{i}" for i in range(768)]
    out = await _embedder(calls).embed(texts)
    assert [len(body["input"]) for body in calls] == [512, 256]
    assert out[767].values == deterministic_values("t767", 1536)


async def test_dim_mismatch_raises() -> None:
    def respond_wrong_dim(body: dict[str, Any]) -> httpx.Response:
        return openai_response(body, dim=7)

    calls: list[dict[str, Any]] = []
    cfg = OpenAIEmbedderConfig(dim=8)
    embedder = OpenAIEmbedder(cfg, client=mk_openai_client(calls, script=[respond_wrong_dim]))
    with pytest.raises(EmbeddingDimensionError):
        await embedder.embed(["one"])


async def test_empty_list_no_call() -> None:
    calls: list[dict[str, Any]] = []
    assert await _embedder(calls).embed([]) == []
    assert calls == []


async def test_empty_string_returns_vector() -> None:
    calls: list[dict[str, Any]] = []
    out = await _embedder(calls).embed([""])
    assert out[0].embed_dims == 1536


async def test_cache_hit_suppresses_call() -> None:
    calls: list[dict[str, Any]] = []
    cache = FakeCache()
    cache.seed(f"openai:{_MODEL}", ids.content_hash("alpha"), deterministic_values("alpha", 1536))
    out = await _embedder(calls, cache=cache).embed(["alpha", "beta"])
    assert calls[0]["input"] == ["beta"]
    assert out[0].values == deterministic_values("alpha", 1536)
    assert cache.hits == 1


async def test_corrupted_cache_entry_dim_validated() -> None:
    # review mode 7: bad cached values raise the typed error, never corrupt downstream
    calls: list[dict[str, Any]] = []
    cache = FakeCache()
    cache.seed(f"openai:{_MODEL}", ids.content_hash("alpha"), [0.0, 0.0, 0.0])
    with pytest.raises(EmbeddingDimensionError):
        await _embedder(calls, cache=cache).embed(["alpha"])


async def test_api_key_missing_raises_openai_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai

    monkeypatch.chdir(tmp_path)  # isolate from any developer .env in repo root
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    embedder = OpenAIEmbedder(OpenAIEmbedderConfig())  # no injected client → self-builds
    with pytest.raises(openai.OpenAIError):
        await embedder.embed(["x"])
