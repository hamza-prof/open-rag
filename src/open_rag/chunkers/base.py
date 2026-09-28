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

import re
from collections.abc import Callable
from functools import partial

from typing import Any

from open_rag.core import Chunk, ParsedDocument
from open_rag.core import ids
from open_rag.interfaces.chunker import BaseChunker

__all__ = ["_ChunkerBase", "_count_tokens"]

_JOINER = "\n\n"  # between packed elements inside one chunk

# Atomic element kinds: emitted alone, split only at line boundaries when oversize
_ATOMIC: frozenset[str] = frozenset({"table", "code"})

_encodings: dict[str, Any] = {}


def _count_tokens(text: str, tokenizer: str = "cl100k_base") -> int:
    """Token count under ``tokenizer``; tiktoken imports lazily, encoding is cached."""
    import tiktoken

    enc = _encodings.get(tokenizer)
    if enc is None:
        enc = _encodings[tokenizer] = tiktoken.get_encoding(tokenizer)
    return len(enc.encode(text))


def _split_element_sep(text: str) -> list[str]:
    return text.split("\n\n")


def _split_sentences(text: str) -> list[str]:
    """Sentence units — the period stays with the left part (lookbehind split)."""
    return re.split(r"(?<=\.) ", text)


# Separator hierarchy for oversize runs (plan §Recursive): element boundary →
# sentence → word; the char cut is the last resort (``_hard_split_word``).
_SEPS: tuple[tuple[str, Callable[[str], list[str]], str], ...] = (
    ("\n\n", _split_element_sep, "\n\n"),
    (". ", _split_sentences, " "),
    (" ", lambda text: text.split(" "), " "),
)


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

    def _split_run(
        self, text: str, budget: int, overlap: int, _level: int = 0
    ) -> list[str]:
        """Split an oversize run down the separator hierarchy (element → sentence →
        word → char last-resort); ``overlap``-token tail carries between consecutive
        pieces of the same run.

        ponytail: a unit that is *itself* oversize falls straight to the word level
        (skipping intermediate separators) — upgrade to per-level recursion if a
        fixture ever wants sentence cuts inside an over-budget element.
        """
        if self._count_tokens(text) <= budget:
            return [text]
        for _i in range(_level, len(_SEPS)):
            _sep, split_fn, joiner = _SEPS[_i]
            units = [u for u in split_fn(text) if u and not u.isspace()]
            if len(units) > 1:
                descend = (
                    partial(self._split_run, budget=budget, overlap=overlap, _level=_i + 1)
                    if _i + 1 < len(_SEPS)
                    else partial(self._hard_split_word, budget=budget)
                )
                # overlap carries only within an element's split — never across
                # the element boundary itself (level 0 packs with overlap 0)
                return self._pack(units, joiner, budget, overlap if _i else 0, descend)
        return self._hard_split_word(text, budget)

    def _pack(
        self,
        units: list[str],
        joiner: str,
        budget: int,
        overlap: int,
        descend: Callable[[str], list[str]],
    ) -> list[str]:
        """Greedy unit packing, recount-exact on the joined candidate (so no piece
        can measure over budget regardless of BPE merge effects); ``overlap``-token
        tail carries between consecutive pieces. An over-budget unit is handed to
        ``descend`` (its pieces carry no overlap across the level change)."""
        pieces: list[str] = []
        cur: list[str] = []

        def emit() -> None:
            """Close the current piece; seed the next with its ~``overlap`` tail."""
            nonlocal cur
            pieces.append(joiner.join(cur))
            carry: list[str] = []
            carry_tokens = 0
            while cur and carry_tokens < overlap and carry_tokens < budget - 1:
                would = joiner.join([cur[-1], *carry]) if carry else cur[-1]
                if self._count_tokens(would) >= budget:
                    break  # taking this tail unit leaves no room — stop here
                carry.insert(0, cur.pop())
                carry_tokens = self._count_tokens(joiner.join(carry))
            cur = carry

        for unit in units:
            if self._count_tokens(unit) > budget:
                if cur:
                    emit()
                pieces.extend(descend(unit))
                continue
            if cur:
                candidate = joiner.join([*cur, unit])
                if self._count_tokens(candidate) > budget:
                    emit()
                    if cur and self._count_tokens(joiner.join([*cur, unit])) > budget:
                        # carried tail leaves no room for even one unit — drop it
                        cur = []
            cur.append(unit)
        if cur:
            pieces.append(joiner.join(cur))
        return pieces

    def _split_oversize(self, text: str, budget: int, overlap: int) -> list[str]:
        """Greedy whitespace-word packing (the finest split level). Cuts are string
        slices at word boundaries — never mid-codepoint (edge 4.7). A single word
        longer than the budget is hard-split at char positions (last resort; its
        pieces carry no overlap)."""
        return self._pack(
            text.split(), " ", budget, overlap, partial(self._hard_split_word, budget=budget)
        )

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
        budget falls through to the word level (no overlap on these pieces)."""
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