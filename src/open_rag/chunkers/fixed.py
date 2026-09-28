"""``FixedChunker`` (M7) — token-windowed, element-aware packing.

``chunk_size`` is in **tokens** (tiktoken ``cl100k_base``): element texts are
accumulated until the joined buffer would exceed the budget, then flushed.
Headings are hard boundaries (their text opens the new section's first chunk);
tables/code are atomic units, split only at line boundaries when oversize.
Self-registers as ``chunker: fixed``; entry point ``openrag.chunkers.fixed``.
"""

from __future__ import annotations

from pydantic import BaseModel

from open_rag.chunkers.base import _JOINER, _ChunkerBase
from open_rag.config.models import FixedChunkerConfig
from open_rag.core import Chunk, ParsedDocument
from open_rag.registry.registry import register

__all__ = ["FixedChunker"]

_STRATEGY_VERSION = "fixed:0.1"

_ATOMIC: frozenset[str] = frozenset({"table", "code"})


@register("chunker", "fixed", config_model=FixedChunkerConfig)
class FixedChunker(_ChunkerBase):
    """Pack element texts into ``chunk_size``-token windows; never split an
    element unless it alone is oversize, and never mix an atomic unit (table or
    code) with surrounding text."""

    __config_model__: type[BaseModel] = FixedChunkerConfig

    def __init__(self, cfg: FixedChunkerConfig) -> None:
        self._cfg = cfg

    @property
    def strategy(self) -> str:
        return "fixed"

    @property
    def strategy_version(self) -> str:
        return _STRATEGY_VERSION

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        budget = self._cfg.chunk_size
        chunks: list[Chunk] = []
        section: str | None = None
        heading_path: list[str] = []
        page: int | None = None
        content_type: str | None = None
        buf: list[str] = []

        def flush() -> None:
            """Emit the packed buffer; provenance is the first contributing element's."""
            nonlocal buf, content_type, page
            if not buf:
                return
            chunks.append(
                self._make_chunk(
                    parsed,
                    section=section,
                    heading_path=heading_path,
                    content_type=content_type,
                    page=page,
                    text=_JOINER.join(buf),
                    chunk_index=len(chunks),
                )
            )
            buf = []
            content_type = None
            page = None

        for element in parsed.elements:
            text = element.text
            if not text.strip():  # edge 4.5: no empty chunks, ever
                continue
            kind = element.kind
            if kind in _ATOMIC:  # edges 4.9/4.10 — emitted alone
                flush()
                pieces = [text] if self._count_tokens(text) <= budget else self._split_lines(text, budget)
                for piece in pieces:
                    chunks.append(
                        self._make_chunk(
                            parsed,
                            section=section,
                            heading_path=heading_path,
                            content_type=kind,
                            page=element.metadata.page_number,
                            text=piece,
                            chunk_index=len(chunks),
                        )
                    )
                continue
            if kind == "heading":  # hard boundary (edge 4.8) — never packs across it
                flush()
                section = text
                heading_path = list(element.metadata.heading_path)
                # fall through: the heading's own text opens its section's first chunk

            # packable: text/list, and the heading's own text
            candidate = _JOINER.join([*buf, text])
            if buf and self._count_tokens(candidate) > budget:
                flush()
                candidate = text
            if self._count_tokens(candidate) > budget:  # single oversize element
                for piece in self._split_oversize(text, budget, self._cfg.overlap):
                    chunks.append(
                        self._make_chunk(
                            parsed,
                            section=section,
                            heading_path=heading_path,
                            content_type=kind,
                            page=element.metadata.page_number,
                            text=piece,
                            chunk_index=len(chunks),
                        )
                    )
                continue
            if not buf:  # first contributing element carries the provenance
                content_type = kind
                page = element.metadata.page_number
            buf.append(text)

        flush()
        return chunks