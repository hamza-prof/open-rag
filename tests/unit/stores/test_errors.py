"""Unit tests for the store-level typed errors (M9, edges 6.2 + 6.10 owners)."""

from open_rag.stores import StoreDimensionError, StoreMetadataError
from open_rag.stores._errors import StoreDimensionError as _PrivDim
from open_rag.stores._errors import StoreMetadataError as _PrivMeta


def test_dimension_error_importable_and_identical():
    assert isinstance(StoreDimensionError("col: expected dim 4, got 8"), Exception)
    assert StoreDimensionError is _PrivDim


def test_metadata_error_importable_and_identical():
    assert isinstance(StoreMetadataError("col: model a != b"), Exception)
    assert StoreMetadataError is _PrivMeta


def test_dimension_error_message_carries_collection_and_values():
    msg = ""
    try:
        raise StoreDimensionError("docs: expected dim 4, got 8")
    except StoreDimensionError as exc:
        msg = str(exc)
    assert "docs" in msg and "4" in msg and "8" in msg


def test_metadata_error_message_carries_collection_and_models():
    msg = ""
    try:
        raise StoreMetadataError("docs: recorded model ollama:a != b")
    except StoreMetadataError as exc:
        msg = str(exc)
    assert "docs" in msg and "ollama:a" in msg and "b" in msg
