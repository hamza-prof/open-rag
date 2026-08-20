"""DocumentSource plugins: local folder, upload.

Re-exports ``SourceError`` so callers (indexer in M10/M11, tests) can catch the typed
enumeration-failure surface without reaching into a private module.
"""

from open_rag.sources._errors import SourceError

__all__ = ["SourceError"]
