"""Unit and contract tests for ``SemanticChunker``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from open_rag.chunkers.semantic import SemanticChunker
from open_rag.config.models import SemanticChunkerConfig
from open_rag.registry.registry import PluginRegistry
from tests.contracts.test_chunker_contract import ChunkerContract
from tests.unit.chunkers._builders import el, make_parsed


def _deterministic_embed(sentences: list[str]) -> list[list[float]]:
    """Deterministic unit-ish vectors keyed on topic keyword or text hash."""
    vecs: list[list[float]] = []
    for s in sentences:
        low = s.lower()
        if "topic_a" in low:
            vecs.append([1.0, 0.0, 0.0])
        elif "topic_b" in low:
            vecs.append([0.0, 1.0, 0.0])
        else:
            vecs.append([0.0, 0.0, 1.0])
    return vecs


def _make_chunker(**overrides: object) -> SemanticChunker:
    defaults: dict[str, object] = {
        "embed_model": "nvidia/nemotron-3.5-embed-1b:free",
        "max_chunk_size": 64,
        "similarity_threshold": 0.5,
    }
    defaults.update(overrides)
    cfg = SemanticChunkerConfig(**defaults)  # type: ignore[arg-type]
    return SemanticChunker(cfg, embed_fn=_deterministic_embed)


@pytest.mark.contract
class TestSemanticChunkerContract(ChunkerContract):
    @pytest.fixture
    def chunker(self) -> SemanticChunker:
        return _make_chunker()


def test_semantic_splits_on_topic_shift_and_merges_similar() -> None:
    text = (
        "First topic_a sentence. Second topic_a sentence. "
        "First topic_b sentence. Second topic_b sentence."
    )
    parsed = make_parsed(el(text))
    chunks = _make_chunker(max_chunk_size=128).chunk(parsed)
    assert len(chunks) == 2
    assert "First topic_a" in chunks[0].text and "Second topic_a" in chunks[0].text
    assert "First topic_b" in chunks[1].text and "Second topic_b" in chunks[1].text


def test_semantic_respects_max_chunk_size_even_when_vectors_identical() -> None:
    same_topic = " ".join(
        f"Repeated topic_a sentence number {i} with plenty of filler words." for i in range(12)
    )
    parsed = make_parsed(el(same_topic))
    chunks = _make_chunker(max_chunk_size=32).chunk(parsed)
    assert len(chunks) > 1
    for c in chunks:
        assert c.token_count is not None and c.token_count <= 32


def test_semantic_single_sentence_makes_zero_embed_calls() -> None:
    calls = 0

    def _boom(sentences: list[str]) -> list[list[float]]:
        nonlocal calls
        calls += 1
        return [[1.0, 0.0]] * len(sentences)

    chunker = SemanticChunker(SemanticChunkerConfig(), embed_fn=_boom)
    chunks = chunker.chunk(make_parsed(el("Just one single sentence.")))
    assert len(chunks) == 1
    assert calls == 0


def test_semantic_headings_hard_boundaries_and_atomic_elements() -> None:
    h1 = el("Alpha", kind="heading", heading_path=["Alpha"], heading_level=1)
    h2 = el("Beta", kind="heading", heading_path=["Beta"], heading_level=1)
    code = el("x = 1\ny = 2\n", kind="code")
    parsed = make_parsed(h1, el("topic_a sentence."), code, h2, el("topic_a other."))
    chunks = _make_chunker().chunk(parsed)
    assert len(chunks) == 3
    assert chunks[0].section == "Alpha"
    assert chunks[1].content_type == "code" and chunks[1].text == "x = 1\ny = 2\n"
    assert chunks[2].section == "Beta"


def test_semantic_config_validation_and_entry_point() -> None:
    with pytest.raises(ValidationError):
        SemanticChunkerConfig(similarity_threshold=1.5)
    with pytest.raises(ValidationError):
        SemanticChunkerConfig(similarity_threshold=-0.1)
    with pytest.raises(ValidationError):
        SemanticChunkerConfig(max_chunk_size=0)

    reg = PluginRegistry()
    reg.load_plugins("chunker")
    assert "semantic" in reg.names("chunker")
    built = reg.build("chunker", "semantic", {"type": "semantic"})
    assert isinstance(built, SemanticChunker)
