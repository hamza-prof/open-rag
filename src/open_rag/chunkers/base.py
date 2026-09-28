"""Shared concrete machinery for the built-in chunkers (M7).

Token counting (lazy tiktoken — the module must import in the skeleton install;
the encoding file downloads once on first use, network on first run, CI has it),
the single ``Chunk`` factory (``_make_chunk`` — stamping mirrors ``FakeChunker``:
text is stored un-normalized, ``content_hash`` is the normalized-text hash), and
the oversize/line splitters. Shared normalize/hash/id utilities live in
``open_rag.core.ids`` and are only *called* here.

Not registered — concrete chunkers subclass ``_ChunkerBase`` (mirrors the
``parsers/_encoding.py`` private-helper precedent). Members the ``BaseChunker``
ABC declares abstract are stubbed ``NotImplementedError`` here (the sanctioned
pattern for intermediate subclasses, ``interfaces/_abc.py`` module docstring).
"""

from __future__ import annotations

from typing import Any

from open_rag.core import Chunk, ParsedDocument
from open_rag.core import ids
from open_rag.interfaces.chunker import BaseChunker

__all__ = ["_ChunkerBase", "_count_tokens"]

_JOINER = "\n\n"  # between packed elements inside one chunk

_encodings: dict[str, Any] = {}


def _count_tokens(text: str, tokenizer: str = "cl100k_base") -> int:
    """Token count under ``tokenizer``; tiktoken imports lazily, encoding is cached."""
    import tiktoken

    enc = _encodings.get(tokenizer)
    if enc is None:
        enc = _encodings[tokenizer] = tiktoken.get_encoding(tokenizer)
    return len(enc.encode(text))


def _join_words(words: list[str]) -> str:
    return " ".join(words)


class _ChunkerBase(BaseChunker):
    """Shared concrete machinery: token counting, the Chunk factory, the splitters.

    Concrete-but-unregistered: ABC members are stubbed so ``enforce_overrides``
    passes — every concrete chunker overrides them again with real values.
    """

    strategy: str = ""  # concrete chunkers shadow these with their literal
    strategy_version: str = ""

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        raise NotImplementedError("_ChunkerBase.chunk is a stub; subclasses implement the walk")

    def _count_tokens(self, text: str) -> int:
        return _count_tokens(text)

    def _make_chunk(
        self,
        parsed: ParsedDocument,
        *,
        section: str | None,
        heading_path: list[str],
        content_type: str | None,
        page: int | None,
        text: str,
        chunk_index: int,
    ) -> Chunk:
        """The single Chunk factory: ids/pos keys from ``core.ids`` + provenance."""
        content_hash = ids.content_hash(text)
        return Chunk(
            chunk_id=ids.chunk_id(self.strategy_version, parsed.doc_id, section, content_hash),
            doc_id=parsed.doc_id,
            pos_key=ids.pos_key(parsed.doc_id, section, chunk_index),
            text=text,
            content_hash=content_hash,
            strategy=self.strategy,
            strategy_version=self.strategy_version,
            chunk_index=chunk_index,
            section=section,
            token_count=self._count_tokens(text),
            heading_path=heading_path,
            content_type=content_type,
            page=page,
            source=parsed.source,
            parser_version=parsed.parser_version,
            chunker_version=self.strategy_version,
        )

    def _split_oversize(self, text: str, budget: int, overlap: int) -> list[str]:
        """Greedy whitespace-word packing measured in tokens.

        Cuts are string slices at word boundaries — never mid-codepoint (edge 4.7).
        ``overlap`` tokens' worth of tail words is carried between consecutive
        pieces of the same run. A single word longer than the budget is
        hard-split at char positions (last resort; its pieces carry no overlap).
        """

        def emit() -> None:
            """Close the current piece; seed the next with ~``overlap`` tokens of tail."""
            nonlocal cur, cur_tokens
            pieces.append(_join_words(cur))
            carry: list[str] = []
            carry_tokens = 0
            while cur and carry_tokens < overlap:
                carry.insert(0, cur.pop())
                carry_tokens += self._count_tokens(carry[0])
            cur = carry
            cur_tokens = carry_tokens

        pieces: list[str] = []
        cur: list[str] = []
        cur_tokens = 0
        for word in text.split():
            word_tokens = self._count_tokens(word)
            if word_tokens > budget:
                # last resort: one word longer than the whole budget
                if cur:
                    emit()
                pieces.extend(self._hard_split_word(word, budget))
                continue
            if cur and cur_tokens + word_tokens > budget:
                emit()
                if cur_tokens + word_tokens > budget:
                    # carried tail leaves no room for even one word — drop it
                    cur, cur_tokens = [], 0
            cur.append(word)
            cur_tokens += word_tokens
        if cur:
            pieces.append(_join_words(cur))
        return pieces

    def _hard_split_word(self, word: str, budget: int) -> list[str]:
        """Last resort: a single word longer than the budget, cut at char positions
        (string slices — never mid-codepoint). Pieces carry no overlap."""
        pieces: list[str] = []
        start = 0
        while start < len(word):
            lo, hi = start + 1, len(word)
            best = start + 1  # always progresses, even if one char exceeds the budget
            while lo <= hi:
                mid = (lo + hi) // 2
                if self._count_tokens(word[start:mid]) <= budget:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            pieces.append(word[start:best])
            start = best
        return pieces

    def _split_lines(self, text: str, budget: int) -> list[str]:
        """Split at line boundaries (tables by row, code by line); a single line over
        budget falls through to ``_split_oversize`` (no overlap on these pieces)."""
        pieces: list[str] = []
        cur: list[str] = []
        for line in text.splitlines():
            candidate = "\n".join([*cur, line]) if cur else line
            if cur and self._count_tokens(candidate) > budget:
                pieces.append("\n".join(cur))
                cur, candidate = [], line
            if self._count_tokens(candidate) > budget:
                pieces.extend(self._split_oversize(candidate, budget, 0))
            else:
                cur.append(line)
        if cur:
            pieces.append("\n".join(cur))
        return pieces