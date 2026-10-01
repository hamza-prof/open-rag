"""Shared ``_embed`` machinery (M8) — batching, dim gate, cache hook, truncation.

Edges exercised: 5.1 ([]→[]), 5.4 (mid-batch fallback), 5.6 (dim mismatch), 5.8 (cache hit).
"""

from __future__ import annotations

import pytest

from open_rag.core import ids
from open_rag.embedders import EmbeddingDimensionError
from open_rag.embedders.base import _embed, _truncate_openai
from tests.unit.embedders._fakes import FakeCache, deterministic_values

_DIM = 8
_MODEL = "fake:0.1"


class BatchRecorder:
    """Async ``send_batch`` double: echoes deterministic values, records batch sizes,
    raises (once) on a scripted call number."""

    def __init__(self, dim: int = _DIM, fail_call: int | None = None) -> None:
        self.calls: list[list[str]] = []
        self._dim = dim
        self._fail_call = fail_call

    async def __call__(self, batch: list[str]) -> list[list[float]]:
        self.calls.append(list(batch))
        if self._fail_call is not None and len(self.calls) == self._fail_call:
            self._fail_call = None  # fail once, then behave
            raise ConnectionError("simulated batch failure")
        return [deterministic_values(t, self._dim) for t in batch]


async def test_empty_input_no_send() -> None:
    rec = BatchRecorder()
    out = await _embed(
        [], send_batch=rec, model_version=_MODEL, dim=_DIM, batch_size=3, cache=None, truncate=None
    )
    assert out == []
    assert rec.calls == []  # edge 5.1: no API call


async def test_order_preserved_and_lens_match() -> None:
    texts = ["a", "b", "c", "d", "e"]
    out = await _embed(
        texts,
        send_batch=BatchRecorder(),
        model_version=_MODEL,
        dim=_DIM,
        batch_size=3,
        cache=None,
        truncate=None,
    )
    assert len(out) == len(texts)
    for text, vec in zip(texts, out, strict=True):
        assert vec.values == deterministic_values(text, _DIM)


async def test_stamps_and_dims() -> None:
    out = await _embed(
        ["a"],
        send_batch=BatchRecorder(),
        model_version=_MODEL,
        dim=_DIM,
        batch_size=3,
        cache=None,
        truncate=None,
    )
    assert out[0].embed_dims == _DIM
    assert out[0].embed_model == _MODEL
    assert out[0].chunk_id == ""


async def test_batching_partitions() -> None:
    texts = ["a", "b", "c", "d", "e"]
    rec = BatchRecorder()
    await _embed(
        texts,
        send_batch=rec,
        model_version=_MODEL,
        dim=_DIM,
        batch_size=2,
        cache=None,
        truncate=None,
    )
    assert [len(c) for c in rec.calls] == [2, 2, 1]


async def test_dim_mismatch_raises() -> None:
    async def bad_batch(batch: list[str]) -> list[list[float]]:
        return [deterministic_values(t, 7) for t in batch]

    try:
        await _embed(
            ["a"],
            send_batch=bad_batch,
            model_version=_MODEL,
            dim=_DIM,
            batch_size=3,
            cache=None,
            truncate=None,
        )
    except EmbeddingDimensionError as ex:
        assert _MODEL in str(ex)
        assert "7" in str(ex) and "8" in str(ex)
    else:
        raise AssertionError("EmbeddingDimensionError not raised")


async def test_mid_batch_failure_falls_back_to_items() -> None:
    texts = ["a", "b", "c", "d"]
    rec = BatchRecorder(fail_call=2)  # first batch OK, second batch raises once
    out = await _embed(
        texts,
        send_batch=rec,
        model_version=_MODEL,
        dim=_DIM,
        batch_size=2,
        cache=None,
        truncate=None,
    )
    # complete, ordered output despite the mid-batch failure (edge 5.4)
    assert len(out) == 4
    for text, vec in zip(texts, out, strict=True):
        assert vec.values == deterministic_values(text, _DIM)
    # surviving batch not re-sent; failed batch falls back to per-item sends
    assert [len(c) for c in rec.calls] == [2, 2, 1, 1]
    assert rec.calls[1] == ["c", "d"]
    assert rec.calls[2:] == [["c"], ["d"]]


async def test_fallback_banks_successes_before_a_later_item_fails() -> None:
    """Edge 5.4 / plan I1: in the per-item fallback, an item's embedding is banked into the
    cache the moment it is paid for — a later item's failure never costs an already-billed
    embedding. The failing item's error still propagates."""

    class FailBatchAndY:
        """Batch requests always fail; item 'x' succeeds; item 'y' always fails."""

        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        async def __call__(self, batch: list[str]) -> list[list[float]]:
            self.calls.append(list(batch))
            if len(batch) >= 2 or batch == ["y"]:
                raise ConnectionError("simulated failure")
            return [deterministic_values(t, _DIM) for t in batch]

    cache = FakeCache()
    double = FailBatchAndY()
    with pytest.raises(ConnectionError):
        await _embed(
            ["x", "y"],
            send_batch=double,
            model_version=_MODEL,
            dim=_DIM,
            batch_size=2,
            cache=cache,
            truncate=None,
        )
    assert cache.dump()[f"{_MODEL}|{ids.content_hash('x')}"] == deterministic_values("x", _DIM)
    assert set(cache.dump()) == {f"{_MODEL}|{ids.content_hash('x')}"}  # 'y' never banked


async def test_cache_hit_skips_send() -> None:
    cache = FakeCache()
    seeded = deterministic_values("a", _DIM)
    cache.seed(_MODEL, ids.content_hash("a"), seeded)
    rec = BatchRecorder()
    out = await _embed(
        ["a", "b"],
        send_batch=rec,
        model_version=_MODEL,
        dim=_DIM,
        batch_size=3,
        cache=cache,
        truncate=None,
    )
    assert rec.calls == [["b"]]  # only the miss is sent (edge 5.8)
    assert out[0].values == seeded
    assert out[1].values == deterministic_values("b", _DIM)


async def test_cache_put_happens() -> None:
    cache = FakeCache()
    await _embed(
        ["a", "b"],
        send_batch=BatchRecorder(),
        model_version=_MODEL,
        dim=_DIM,
        batch_size=3,
        cache=cache,
        truncate=None,
    )
    for text in ("a", "b"):
        assert f"{_MODEL}|{ids.content_hash(text)}" in cache.dump()


def test_truncate_openai_token_ceiling() -> None:
    long_text = "word " * 20000  # way over 8191 tokens
    truncated = _truncate_openai(long_text)
    assert truncated
    assert truncated != long_text
    short = "a short sentence."
    assert _truncate_openai(short) == short  # identity under the ceiling
