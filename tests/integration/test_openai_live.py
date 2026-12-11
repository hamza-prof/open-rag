"""Opt-in live OpenAI integration tests (Stage 3.2 — uses real API credits, costs < $0.05).

Validates ``OpenAIEmbedder`` (embeddings, dim gate, >8191-token client truncation, SQLite cache
hit = 0 API calls), ``OpenAIGenerator`` (generate/chat + ``openrag eval draft`` verbatim quotes),
and ``SemanticChunker(provider="openai")`` against OpenAI's real API.

Run explicitly:
    pytest tests/integration/test_openai_live.py -m openai
"""

from __future__ import annotations

from pathlib import Path

import pytest

from open_rag.chunkers.semantic import SemanticChunker
from open_rag.config.models import (
    MarkdownParserConfig,
    OpenAIEmbedderConfig,
    OpenAIGeneratorConfig,
    SemanticChunkerConfig,
)
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument
from open_rag.embedders.base import resolve_api_key
from open_rag.embedders.openai import OpenAIEmbedder
from open_rag.eval import draft_dataset, validate_dataset
from open_rag.eval.matching import corpus_doc_text
from open_rag.generators.openai import OpenAIGenerator
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.generator import ChatMessage
from open_rag.parsers.markdown import MarkdownParser

pytestmark = [pytest.mark.openai, pytest.mark.integration]


def _require_openai_key() -> str:
    key = resolve_api_key(None, "OPENAI_API_KEY")
    if not key:
        pytest.skip("OPENAI_API_KEY not configured in environment or .env")
    return key


async def test_openai_embedder_live_cache_and_oversize_truncation(tmp_path: Path) -> None:
    _require_openai_key()
    with SQLiteStateStore(tmp_path / "state.db") as state:
        emb = OpenAIEmbedder(
            OpenAIEmbedderConfig(model="text-embedding-3-small", dim=1536),
            cache=state.embedding_cache(),
        )
        vecs = await emb.embed(
            [
                "Solar panels turn sunlight into electricity using photovoltaic cells.",
                "SQLite WAL stores the OpenRAG incremental indexing manifest.",
            ]
        )
        assert len(vecs) == 2
        assert all(v.embed_dims == 1536 and len(v.values) == 1536 for v in vecs)
        assert all(v.embed_model == "openai:text-embedding-3-small" for v in vecs)

        # Second call with identical text must be served from cache (0 API calls)
        emb._client = None  # ensure no hidden state; swap send_batch to fail if called

        async def _boom(_batch: list[str]) -> list[list[float]]:
            raise AssertionError("cache hit must not call OpenAI API")

        emb._send_batch = _boom  # type: ignore[method-assign]
        cached = await emb.embed(
            ["Solar panels turn sunlight into electricity using photovoltaic cells."]
        )
        assert cached[0].values == pytest.approx(vecs[0].values, rel=1e-5)

        # Oversize (>8191 tokens) must truncate client-side and succeed without HTTP 400
        fresh_emb = OpenAIEmbedder(OpenAIEmbedderConfig(model="text-embedding-3-small", dim=1536))
        oversize = "photovoltaic solar energy " * 4000  # ~12k tokens
        (ov_vec,) = await fresh_emb.embed([oversize])
        assert ov_vec.embed_dims == 1536


async def test_openai_generator_live_and_eval_draft_verbatim_quotes() -> None:
    _require_openai_key()
    gen = OpenAIGenerator(OpenAIGeneratorConfig(model="gpt-4o-mini", temperature=0.0))

    reply = await gen.generate("Reply with exactly the word: PONG", max_tokens=16)
    assert "PONG" in reply.upper()

    chat_reply = await gen.chat(
        [ChatMessage(role="user", content="What is 2 + 2? Reply with just the digit.")],
        max_tokens=16,
    )
    assert "4" in chat_reply

    md = (
        "# Incremental Indexing\n\n"
        "OpenRAG tracks every ingested file in a SQLite WAL manifest so re-running ingest on an "
        "unchanged folder performs zero embedding calls and zero vector writes.\n\n"
        "When a document is renamed without editing its bytes, OpenRAG patches the stored path "
        "metadata in place without re-embedding any chunks.\n"
    )
    raw = md.encode("utf-8")
    ref = DocumentRef(
        doc_id="doc-inc",
        path="incremental.md",
        size=len(raw),
        mtime=0.0,
        ctime=0.0,
        content_hash="abc123",
    )
    parsed = MarkdownParser(MarkdownParserConfig()).parse(ref, raw)
    ds = await draft_dataset([parsed], gen, num_questions_per_doc=2)
    assert len(ds.cases) >= 1
    report = validate_dataset(ds, {parsed.source: corpus_doc_text(parsed)})
    assert report.ok, f"Drafted dataset failed verbatim validation: {report.issues}"


def test_openai_semantic_chunker_live_splits_topics() -> None:
    _require_openai_key()
    doc = ParsedDocument(
        doc_id="doc-sem",
        source="mixed.md",
        parser_version="test:0.1",
        content_hash="h1",
        elements=[
            Element(
                element_id="e1",
                kind="text",
                text=(
                    "Photovoltaic solar panels convert sunlight directly into direct current "
                    "electricity using silicon wafers. Solar arrays on rooftops reduce household "
                    "grid demand during sunny afternoons. "
                    "Sourdough bread fermentation relies on wild lactobacilli and natural yeast "
                    "cultures fed with flour and water. Bakers score the risen dough with a razor "
                    "blade before baking in a steam-filled Dutch oven."
                ),
                metadata=ElementMetadata(source="mixed.md"),
            )
        ],
        is_complete=True,
    )
    chunker = SemanticChunker(
        SemanticChunkerConfig(
            provider="openai",
            embed_model="text-embedding-3-small",
            max_chunk_size=512,
            similarity_threshold=0.5,
        )
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 2
    assert "solar" in chunks[0].text.lower()
    assert any("sourdough" in c.text.lower() for c in chunks[1:])
