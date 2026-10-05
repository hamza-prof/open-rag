"""Unit tests for the offline qdrant helpers (M9): point ids + canonical-filter transpiler."""

import uuid

import pytest
from qdrant_client import models

from open_rag.stores import _qdrant_internal as qi


def test_point_id_deterministic():
    assert qi.point_id("doc1|c1") == qi.point_id("doc1|c1")


def test_point_id_distinct_per_chunk_id():
    ids = {qi.point_id(f"c{i}") for i in range(100)}
    assert len(ids) == 100


def test_point_id_is_uuid5_of_openrag_namespace():
    assert qi.point_id("doc1|c1") == str(uuid.uuid5(qi.OPENRAG_NAMESPACE, "doc1|c1"))


def test_transpile_none_is_none():
    assert qi.transpile_filter(None) is None


def test_transpile_empty_shapes_are_none():
    assert qi.transpile_filter({}) is None
    assert qi.transpile_filter({"must": []}) is None


def test_transpile_must_match_scalar():
    f = qi.transpile_filter({"must": [{"field": "doc_id", "match": "a1"}]})
    assert f is not None
    assert len(f.must) == 1
    assert f.must[0].key == "doc_id"
    assert f.must[0].match.model_dump() == {"value": "a1"}


def test_transpile_match_list_is_match_any():
    f = qi.transpile_filter({"must_not": [{"field": "status", "match": ["a", "b"]}]})
    assert f is not None
    assert f.must is None
    assert f.must_not[0].match.any == ["a", "b"]


def test_transpile_numeric_range_is_range():
    f = qi.transpile_filter({"must": [{"field": "page", "range": {"gte": 2, "lte": 10}}]})
    assert f is not None
    assert f.must[0].range.gte == 2
    assert f.must[0].range.lte == 10


def test_transpile_iso_string_range_is_datetime_range():
    f = qi.transpile_filter(
        {"should": [{"field": "created_at", "range": {"gte": "2025-01-01T00:00:00Z"}}]}
    )
    assert f is not None
    assert isinstance(f.should[0].range, models.DatetimeRange)


def test_transpile_must_not_and_should():
    f = qi.transpile_filter(
        {
            "must": [{"field": "doc_id", "match": "d"}],
            "must_not": [{"field": "status", "match": "deleted"}],
            "should": [{"field": "section", "match": "intro"}],
        }
    )
    assert f is not None
    assert [c.key for c in f.must] == ["doc_id"]
    assert f.must_not[0].match.value == "deleted"
    assert f.should[0].match.value == "intro"


def test_transpile_condition_without_match_or_range_raises():
    with pytest.raises(ValueError, match="match"):
        qi.transpile_filter({"must": [{"field": "doc_id", "contains": "x"}]})


def test_transpile_unknown_top_key_raises():
    with pytest.raises(ValueError, match="contains"):
        qi.transpile_filter({"contains": "x"})


def test_upsert_batch_constant():
    assert qi._UPSERT_BATCH == 256


def test_payload_indexes_fields():
    assert dict(qi._PAYLOAD_INDEXES) == {
        "doc_id": "keyword",
        "source": "keyword",
        "content_hash": "keyword",
        "chunk_id": "keyword",
        "section": "keyword",
        "status": "keyword",
        "page": "integer",
        "created_at": "datetime",
    }
