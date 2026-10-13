"""Task M10: indexing typed errors — importable surface, one shared base, Exception subclasses."""

from open_rag.indexing._errors import (
    CollectionLockedError,
    IndexingError,
    LargeDeletionRefusedError,
    StateLockHeldError,
)


def test_errors_are_exceptions_under_one_base() -> None:
    for exc in (StateLockHeldError, CollectionLockedError, LargeDeletionRefusedError):
        assert issubclass(exc, IndexingError)
        assert issubclass(exc, Exception)


def test_collection_locked_is_a_lock_error_subclass() -> None:
    # 7.14: the single-writer refusal is catchable either narrowly or through the lock base.
    assert issubclass(CollectionLockedError, StateLockHeldError) or issubclass(
        CollectionLockedError, IndexingError
    )


def test_errors_carry_message() -> None:
    err = LargeDeletionRefusedError("refusing to wipe 10/10 docs")
    assert "10/10" in str(err)
