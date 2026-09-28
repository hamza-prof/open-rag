"""``SectionChunker`` (M7) — one chunk per heading-delimited section.

Element texts are packed (``"\n\n"`` join) up to ``max_chunk_size`` tokens;
an oversized section is split down the separator hierarchy (element boundary →
sentence → word → char last-resort, ``_split_run``) with **no** overlap —
section chunks are disjoint. Headings are hard boundaries that set the
``section``/``heading_path`` context; the heading's own text is not chunked
(it names the section, it does not join it). Tables/code are atomic units,
split only at line boundaries when oversize.

Self-registers as ``chunker: section``; entry point ``openrag.chunkers.section``.
"""

from __future__ import annotations

from pydantic import BaseModel

from open_rag.chunkers.base import _ATOMIC, _JOINER, _ChunkerBase
from open_rag.config.models import SectionChunkerConfig
from open_rag.core import Chunk, ParsedDocument
from open_rag.registry.registry import register

__all__ = ["SectionChunker"]

_STRATEGY_VERSION = "section:0.1"


@register("chunker", "section", config_model=SectionChunkerConfig)
class SectionChunker(_ChunkerBase):
    """One chunk per heading-delimited section, packed up to ``max_chunk_size``
    tokens; never crosses a heading (edge 4.8), never mixes an atomic unit
    (table or code) with surrounding text (edges 4.9/4.10)."""

    __config_model__: type[BaseModel] = SectionChunkerConfig

    def __init__(self, cfg: SectionChunkerConfig) -> None:
        self._cfg = cfg

    @property
    def strategy(self) -> str:
        return "section"

    @property
    def strategy_version(self) -> str:
        return _STRATEGY_VERSION

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        budget = self._cfg.max_chunk_size
        chunks: list[Chunk] = []
        section: str | None = None
        heading_path: list[str] = []
        page: int | None = None
        content_type: str | None = None
        buf: list[str] = []

        def flush() -> None:
            """Emit the packed section buffer; provenance is the first contributing element's."""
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
            if kind == "heading":  # hard boundary (edge 4.8) — context only
                flush()
                section = text
                heading_path = list(element.metadata.heading_path)
                continue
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
            # packable: text/list
            candidate = _JOINER.join([*buf, text])
            if self._count_tokens(candidate) > budget:  # split within the section
                if not buf:  # this element starts the section — its provenance
                    content_type = kind
                    page = element.metadata.page_number
                pieces = self._split_run(candidate, budget, 0)  # no overlap (plan §Section)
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