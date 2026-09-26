"""``DefaultMetadataExtractor`` — standard document metadata from a ``ParsedDocument`` (M6).

Derives a per-document ``dict``: ``doc_id``/``source``/``filename`` (always present),
``num_pages``, ``sections``, ``headings`` (from elements, in document order), ``tags``
(config tags merged with parser-provided tags, de-duplicated), plus every non-reserved
``parsed.metadata`` key passed through verbatim (title/author/date/sitename/... — parser-
declared *timestamps* surface this way).

Rules the contract relies on:
- **Never raises on well-formed input.** ``isinstance`` guards against a hostile/buggy
  parser's ``pages``/``metadata`` shapes; missing derivations are omitted, never ``None``.
- **Reserved keys win.** A parser-metadata key colliding with a reserved standard key is
  dropped deterministically (``tags`` is the exception — it merges). Corpus-level duplicate
  ``doc_id`` detection is the M10 manifest's refcounting job, not extraction.
- **Idempotent**: a pure function of ``ParsedDocument`` + frozen config.

Filesystem ``mtime``/``ctime`` live on ``DocumentRef`` (not visible through
``extract(parsed)``) and belong to the M10 manifest, not metadata extraction (user decision
2026-09-26). Self-registers as ``metadata: default``; entry point ``openrag.metadata.default``.
Zero third-party imports — the module loads in the skeleton ``.[dev]`` install.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from open_rag.config.models import DefaultMetadataConfig
from open_rag.core import ParsedDocument
from open_rag.interfaces.metadata import MetadataExtractor
from open_rag.registry.registry import register

__all__ = ["DefaultMetadataExtractor"]

# Stable extractor version — part of the provenance contract. Config-independent:
# tags are pass-through values, not algorithm parameters.
_EXTRACTOR_VERSION = "default-meta:0.1"

# Standard keys derived from the ParsedDocument; a parser-metadata key with one of
# these names never overrides the derived value (tags merges instead — see extract).
_RESERVED: frozenset[str] = frozenset(
    {"doc_id", "source", "filename", "num_pages", "sections", "headings", "tags"}
)


def _derive_tags(cfg_tags: list[str], parser_meta: dict[str, Any]) -> list[str]:
    """De-duplicated merge: config tags first, then parser tags, first-seen order.

    Non-string items are skipped (a hostile parser's ``None``/ints never crash us).
    """
    parser_tags = parser_meta.get("tags")
    candidates = list(cfg_tags)
    if isinstance(parser_tags, list):
        candidates.extend(t for t in parser_tags if isinstance(t, str))
    return list(dict.fromkeys(candidates))


@register("metadata", "default", config_model=DefaultMetadataConfig)
class DefaultMetadataExtractor(MetadataExtractor):
    """Derive standard per-document metadata from a ``ParsedDocument``."""

    __config_model__: type[BaseModel] = DefaultMetadataConfig

    def __init__(self, cfg: DefaultMetadataConfig) -> None:
        self._cfg = cfg

    @property
    def extractor_version(self) -> str:
        return _EXTRACTOR_VERSION

    def extract(self, parsed: ParsedDocument) -> dict[str, Any]:
        out: dict[str, Any] = {
            "doc_id": parsed.doc_id,
            "source": parsed.source,
            "filename": parsed.source.rsplit("/", 1)[-1],
        }

        pages = parsed.pages if isinstance(parsed.pages, dict) else None
        if pages is not None:
            out["num_pages"] = len(pages)
        else:
            page_numbers = [
                e.metadata.page_number
                for e in parsed.elements
                if e.metadata.page_number is not None
            ]
            if page_numbers:
                out["num_pages"] = max(page_numbers)

        sections: list[str] = []
        headings: list[dict[str, Any]] = []
        for element in parsed.elements:
            section = element.metadata.section
            if isinstance(section, str) and section and section not in sections:
                sections.append(section)
            if element.kind == "heading" and element.text:
                headings.append(
                    {
                        "level": element.level or element.metadata.heading_level,
                        "text": element.text,
                    }
                )
        if sections:
            out["sections"] = sections
        if headings:
            out["headings"] = headings

        parser_meta = parsed.metadata if isinstance(parsed.metadata, dict) else {}
        for key, value in parser_meta.items():
            if key not in _RESERVED and value is not None:
                out[key] = value

        tags = _derive_tags(self._cfg.tags, parser_meta)
        if tags:
            out["tags"] = tags
        return out
