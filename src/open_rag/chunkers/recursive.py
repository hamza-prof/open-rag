"""``RecursiveChunker`` (M7, the default strategy) — element-aware packing.

Packs element texts into ``chunk_size``-token windows like ``FixedChunker``;
when a run (buffer + next element) overflows, splits the *whole* run down the
separator hierarchy (element boundary → sentence → word → char last-resort,
``_split_run``) and keeps the tail piece buffered so the run continues with
``overlap`` tokens carried between consecutive pieces *within* an element's
split — never across the element boundary itself. Headings are hard boundaries
(their text opens the new section's first chunk); tables/code are atomic units,
split only at line boundaries when oversize.

Self-registers as ``chunker: recursive``; entry point ``openrag.chunkers.recursive``.
"""

from __future__ import annotations

from pydantic import BaseModel

from open_rag.chunkers.base import _ATOMIC, _JOINER, _ChunkerBase
from open_rag.config.models import RecursiveChunkerConfig
from open_rag.core import Chunk, ParsedDocument
from open_rag.registry.registry import register

__all__ = ["RecursiveChunker"]

_STRATEGY_VERSION = "recursive:0.1"


@register("chunker", "recursive", config_model=RecursiveChunkerConfig)
class RecursiveChunker(_ChunkerBase):
    """Pack element texts into ``chunk_size``-token windows; an overflowing run
    is split down the separator hierarchy with the last piece kept buffered, so
    packing continues after the split. Never mixes an atomic unit (table or
    code) with surrounding text."""

    __config_model__: type[BaseModel] = RecursiveChunkerConfig

    def __init__(self, cfg: RecursiveChunkerConfig) -> None:
        self._cfg = cfg

    @property
    def strategy(self) -> str:
        return "recursive"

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
            if self._count_tokens(candidate) > budget:  # split the run, keep its tail
                if not buf:  # this element starts the run — its provenance leads
                    content_type = kind
                    page = element.metadata.page_number
                pieces = self._split_run(candidate, budget, self._cfg.overlap)
                for piece in pieces[:-1]:
                    chunks.append(
                        self._make_chunk(
                            parsed,
                            section=section,
                            heading_path=heading_path,
                            content_type=content_type,
                            page=page,
                            text=piece,
                            chunk_index=len(chunks),
                        )
                    )
                buf = [pieces[-1]]
                continue
            if not buf:  # first contributing element carries the provenance
                content_type = kind
                page = element.metadata.page_number
            buf.append(text)

        flush()
        return chunks