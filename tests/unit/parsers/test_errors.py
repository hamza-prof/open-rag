"""Tests for open_rag.parsers.errors — typed parser errors introduced at M5b.

Edge cases owned: 2.2 (corrupt -> CorruptDocumentError), 2.6 (password-protected ->
PasswordProtectedError), empty-PDF -> EmptyDocumentError. The module must import without
docling/torch installed (it is part of the docling-free skeleton).
"""

import pytest


def test_parse_error_is_exception_subclass():
    from open_rag.parsers.errors import ParseError

    assert issubclass(ParseError, Exception)


@pytest.mark.parametrize(
    "cls_name",
    ["CorruptDocumentError", "PasswordProtectedError", "EmptyDocumentError"],
)
def test_typed_errors_subclass_parse_error(cls_name: str):
    from open_rag.parsers import errors

    cls = getattr(errors, cls_name)
    assert issubclass(cls, errors.ParseError), f"{cls_name} must subclass ParseError"


def test_errors_carry_message_and_chain():
    from open_rag.parsers.errors import CorruptDocumentError, ParseError

    cause = ValueError("boom")
    err = ParseError("doc.pdf: parse failed")
    assert str(err) == "doc.pdf: parse failed"

    try:
        raise CorruptDocumentError("doc.pdf: not a PDF") from cause
    except CorruptDocumentError as caught:
        assert caught.__cause__ is cause
