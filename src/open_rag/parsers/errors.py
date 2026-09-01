"""Typed parser errors (introduced at M5b).

The `Parser` interface (M3) deliberately defers format-specific errors to M5; this
module is where they live. Parsers raise a subclass of `ParseError` instead of
returning partial/empty output silently — a failed parse must be distinguishable from
a legitimately empty document.

Edge-case ownership (docs/phase-1/edge-cases.md §2):

- 2.2 corrupt input          -> `CorruptDocumentError` (no partial silent output)
- 2.6 password-protected PDF -> `PasswordProtectedError` (never hang/crash)
- empty PDF (pages but zero extractable content) -> `EmptyDocumentError`

Note the asymmetry with markdown (2.1): an empty *markdown* file parses to a valid
empty `ParsedDocument` because markdown is permissive. For PDF, pages-but-no-content
is ambiguous with a parser bug, so it raises instead.

Deferred: pikepdf-based repair-and-retry for corrupt PDFs (impl-plan §9.2). Not a
dependency today; raising `CorruptDocumentError` with the original exception chained
is the M5b contract. This module has no heavy imports — it must work in the
docling-free skeleton install (`.[dev]` without the `[parsers]` extra).
"""

__all__ = [
    "CorruptDocumentError",
    "EmptyDocumentError",
    "ParseError",
    "PasswordProtectedError",
]


class ParseError(Exception):
    """A document could not be parsed into a complete `ParsedDocument`.

    Raised by concrete parsers when the input cannot be turned into trustworthy
    output; catch this (not bare `Exception`) to handle all parser failures.
    The original library exception is preserved via `raise ... from` chaining.
    """


class CorruptDocumentError(ParseError):
    """The input bytes are not a readable document of the expected format (edge 2.2)."""


class PasswordProtectedError(ParseError):
    """The document is encrypted and cannot be opened without credentials (edge 2.6)."""


class EmptyDocumentError(ParseError):
    """The document parsed successfully but contains zero extractable content.

    Distinct from corrupt input: the file is structurally valid, yet yields no text,
    tables, or images worth indexing. Callers should treat this as skip-worthy rather
    than an error in the parser itself.
    """
