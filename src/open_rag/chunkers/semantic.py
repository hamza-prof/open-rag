"""``SemanticChunker`` — embedding-similarity chunker with element-aware boundaries.

Splits section text on sentence boundaries and starts a new chunk whenever cosine
similarity between adjacent sentence embeddings drops below ``similarity_threshold``
or adding the next sentence would exceed ``max_chunk_size`` tokens.

Headings stay hard boundaries (context-only, never chunked) and tables/code remain
atomic units (line-split only when oversize), preserving all Phase 1 chunker invariants.
Self-registers as ``chunker: semantic``; entry point ``openrag.chunkers.semantic``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from pydantic import BaseModel

from open_rag.chunkers.base import _ATOMIC, _JOINER, _ChunkerBase, _count_tokens
from open_rag.config.models import SemanticChunkerConfig
from open_rag.core import Chunk, ParsedDocument
from open_rag.embedders.base import resolve_api_key
from open_rag.registry.registry import register

__all__ = ["SemanticChunker"]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _split_to_sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip())]
    return [part for part in parts if part]


@register("chunker", "semantic", config_model=SemanticChunkerConfig)
class SemanticChunker(_ChunkerBase):
    """Splits text where topic similarity between consecutive sentences drops."""

    __config_model__: type[BaseModel] = SemanticChunkerConfig

    def __init__(
        self,
        cfg: SemanticChunkerConfig,
        *,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self._cfg = cfg
        self._embed_fn = embed_fn
        self.strategy_version = cfg.strategy_version

    strategy = "semantic"
    strategy_version = "semantic:0.1"

    def _count_tokens(self, text: str) -> int:
        return _count_tokens(text, self._cfg.tokenizer)

    def _embed_sentences(self, sentences: list[str]) -> list[list[float]]:
        if self._embed_fn is not None:
            return self._embed_fn(sentences)

        if self._cfg.provider == "ollama":
            import ollama

            client = ollama.Client(host=self._cfg.base_url or "http://localhost:11434")
            resp = client.embed(
                model=self._cfg.embed_model,
                input=sentences,
                truncate=True,
                options={"seed": 42, "num_ctx": 2048},
            )
            return [list(vec) for vec in resp.embeddings]

        import openai

        is_openrouter = self._cfg.provider == "openrouter"
        env_var = "OPENROUTER_API_KEY" if is_openrouter else "OPENAI_API_KEY"
        base_url = self._cfg.base_url or ("https://openrouter.ai/api/v1" if is_openrouter else None)
        headers: dict[str, str] | None = {"X-Title": "OpenRAG"} if is_openrouter else None
        oa_client = openai.OpenAI(
            api_key=resolve_api_key(self._cfg.api_key, env_var),
            base_url=base_url,
            default_headers=headers,
        )
        oa_resp = oa_client.embeddings.create(model=self._cfg.embed_model, input=sentences)
        return [list(item.embedding) for item in sorted(oa_resp.data, key=lambda d: d.index)]

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        budget = self._cfg.max_chunk_size
        threshold = self._cfg.similarity_threshold
        chunks: list[Chunk] = []
        section: str | None = None
        heading_path: list[str] = []
        page: int | None = None
        content_type: str | None = None
        buf: list[str] = []

        def emit_text(text: str, c_type: str | None, c_page: int | None) -> None:
            chunks.append(
                self._make_chunk(
                    parsed,
                    section=section,
                    heading_path=heading_path,
                    content_type=c_type,
                    page=c_page,
                    text=text,
                    chunk_index=len(chunks),
                )
            )

        def flush() -> None:
            nonlocal buf, content_type, page
            if not buf:
                return
            joined = _JOINER.join(buf)
            sentences = _split_to_sentences(joined)
            buf = []
            c_type = content_type
            c_page = page
            content_type = None
            page = None
            if not sentences:
                return

            if len(sentences) == 1:
                only = sentences[0]
                if self._count_tokens(only) <= budget:
                    emit_text(only, c_type, c_page)
                else:
                    for piece in self._split_run(only, budget, 0):
                        emit_text(piece, c_type, c_page)
                return

            vectors = self._embed_sentences(sentences)
            if len(vectors) != len(sentences):
                raise ValueError(
                    f"semantic chunker expected {len(sentences)} embeddings, got {len(vectors)}"
                )

            group: list[str] = []
            for idx, sentence in enumerate(sentences):
                if self._count_tokens(sentence) > budget:
                    if group:
                        emit_text(" ".join(group), c_type, c_page)
                        group = []
                    for piece in self._split_run(sentence, budget, 0):
                        emit_text(piece, c_type, c_page)
                    continue

                if not group:
                    group.append(sentence)
                    continue

                candidate = " ".join([*group, sentence])
                sim = _cosine(vectors[idx - 1], vectors[idx])
                if sim < threshold or self._count_tokens(candidate) > budget:
                    emit_text(" ".join(group), c_type, c_page)
                    group = [sentence]
                else:
                    group.append(sentence)

            if group:
                emit_text(" ".join(group), c_type, c_page)

        for element in parsed.elements:
            text = element.text
            if not text.strip():  # edge 4.5: no empty chunks
                continue
            kind = element.kind
            if kind == "heading":  # hard boundary (edge 4.8) — context only
                flush()
                section = text
                heading_path = list(element.metadata.heading_path)
                continue
            if kind in _ATOMIC:  # edges 4.9/4.10 — emitted alone
                flush()
                fits = self._count_tokens(text) <= budget
                pieces = [text] if fits else self._split_lines(text, budget)
                for piece in pieces:
                    emit_text(piece, kind, element.metadata.page_number)
                continue
            if not buf:
                content_type = kind
                page = element.metadata.page_number
            buf.append(text)

        flush()
        return chunks
