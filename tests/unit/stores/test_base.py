"""Unit tests for shared store helpers (``open_rag.stores._base``)."""

from __future__ import annotations

import uuid

import pytest

from open_rag.core import Vector
from open_rag.core.ids import OPENRAG_NAMESPACE
from open_rag.stores import _base
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError


def _vec(cid: str, dim: int = 4, model: str = "m:1") -> Vector:
    return Vector(chunk_id=cid, values=[0.1] * dim, embed_dims=dim, embed_model=model)


def test_point_id_is_deterministic_uuid5():
    assert _base.point_id("c1") == str(uuid.uuid5(OPENRAG_NAMESPACE, "c1"))
    assert _base.point_id("c1") == _base.point_id("c1")
    assert _base.point_id("c1") != _base.point_id("c2")


def test_validate_filter_empty_returns_none():
    assert _base.validate_filter(None) is None
    assert _base.validate_filter({}) is None
    assert _base.validate_filter({"must": [], "must_not": [], "should": []}) is None


def test_validate_filter_valid_returns_normalized_dict():
    raw = {
        "must": [{"field": "doc_id", "match": "d1"}],
        "must_not": [{"field": "status", "match": ["deleted", "failed"]}],
        "should": [{"field": "page", "range": {"gte": 1, "lte": 5}}],
    }
    out = _base.validate_filter(raw)
    assert out == raw


@pytest.mark.parametrize(
    "bad",
    [
        {"unknown": []},
        {"must": "not-a-list"},
        {"must": ["not-a-dict"]},
        {"must": [{"match": "x"}]},
        {"must": [{"field": "", "match": "x"}]},
        {"must": [{"field": "doc_id", "contains": "x"}]},
        {"must": [{"field": "page", "range": {}}]},
        {"must": [{"field": "page", "range": {"eq": 1}}]},
    ],
)
def test_validate_filter_rejects_invalid_shapes(bad):
    with pytest.raises(ValueError):
        _base.validate_filter(bad)


def test_validate_field_name():
    assert _base.validate_field_name("doc_id") == "doc_id"
    assert _base.validate_field_name("_private_1") == "_private_1"
    for bad in ("", "1bad", "a; DROP TABLE x", "a.b", "a-b", "field'"):
        with pytest.raises(ValueError):
            _base.validate_field_name(bad)


def test_validate_upsert_batch_gates():
    assert _base.validate_upsert_batch([], [], (4, "m:1")) is False
    assert _base.validate_upsert_batch([_vec("c1")], [{"chunk_id": "c1"}], (4, "m:1")) is True

    with pytest.raises(ValueError, match="payloads"):
        _base.validate_upsert_batch([_vec("c1")], [], (4, "m:1"))

    with pytest.raises(StoreDimensionError):
        _base.validate_upsert_batch([_vec("c1", dim=4), _vec("c2", dim=8)], [{}, {}], None)

    with pytest.raises(StoreMetadataError):
        _base.validate_upsert_batch([_vec("c1", model="a"), _vec("c2", model="b")], [{}, {}], None)

    with pytest.raises(StoreDimensionError):
        _base.validate_upsert_batch([_vec("c1", dim=8)], [{}], (4, "m:1"))

    with pytest.raises(StoreMetadataError):
        _base.validate_upsert_batch([_vec("c1", model="other")], [{}], (4, "m:1"))


def test_score_normalizers_clamp_unit_range():
    assert _base.normalize_cosine_similarity(-1.0) == 0.0
    assert _base.normalize_cosine_similarity(0.0) == 0.5
    assert _base.normalize_cosine_similarity(1.0) == 1.0
    assert _base.normalize_cosine_similarity(1.0002) == 1.0
    assert _base.normalize_cosine_similarity(-1.0002) == 0.0

    assert _base.normalize_cosine_distance(0.0) == 1.0
    assert _base.normalize_cosine_distance(1.0) == 0.5
    assert _base.normalize_cosine_distance(2.0) == 0.0
    assert _base.normalize_cosine_distance(-0.001) == 1.0
    assert _base.normalize_cosine_distance(2.001) == 0.0


async def test_run_with_retry_retries_transient_and_fails_fast_on_permanent():
    attempts = 0

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise TimeoutError("transient")
        return "ok"

    assert await _base.run_with_retry(flaky, wait_base=0.001) == "ok"
    assert attempts == 2

    bad_attempts = 0

    async def permanent() -> str:
        nonlocal bad_attempts
        bad_attempts += 1
        raise ValueError("bad input")

    with pytest.raises(ValueError, match="bad input"):
        await _base.run_with_retry(permanent, wait_base=0.001)
    assert bad_attempts == 1


def test_require_sdk():
    mod = _base.require_sdk("json", "dev")
    assert hasattr(mod, "dumps")
    with pytest.raises(ImportError, match=r'pip install "open-rag\[chroma\]"'):
        _base.require_sdk("nonexistent_vector_sdk_xyz", "chroma")


def test_primitive_payload_roundtrip():
    raw = {
        "chunk_id": "c1",
        "page": 3,
        "score": 0.9,
        "moved": True,
        "tags": ["a", "b"],
        "nested": {"k": 1},
        "empty": None,
    }
    encoded = _base.encode_primitive_payload(raw)
    assert encoded["chunk_id"] == "c1"
    assert encoded["page"] == 3
    assert encoded["moved"] is True
    assert "empty" not in encoded
    assert isinstance(encoded["tags"], str)

    decoded = _base.decode_primitive_payload(encoded)
    assert decoded["chunk_id"] == "c1"
    assert decoded["page"] == 3
    assert decoded["moved"] is True
    assert decoded["tags"] == ["a", "b"]
    assert decoded["nested"] == {"k": 1}


def test_matches_filter_canonical_dsl():
    p = {"doc_id": "d1", "status": "committed", "page": 5, "section": "intro"}
    assert _base.matches_filter(None, p) is True
    assert _base.matches_filter({"must": [{"field": "doc_id", "match": "d1"}]}, p) is True
    assert _base.matches_filter({"must": [{"field": "doc_id", "match": "d2"}]}, p) is False
    assert (
        _base.matches_filter({"must_not": [{"field": "status", "match": ["deleted", "failed"]}]}, p)
        is True
    )
    assert (
        _base.matches_filter(
            {
                "should": [
                    {"field": "page", "range": {"gte": 10}},
                    {"field": "section", "match": "intro"},
                ]
            },
            p,
        )
        is True
    )
    assert (
        _base.matches_filter({"must": [{"field": "page", "range": {"gt": 1, "lte": 5}}]}, p) is True
    )
