"""Unit tests for InMemoryRetriever, LiveStoreRetriever, and RetrievalEvaluator."""

from __future__ import annotations

from open_rag.config.models import FakeStoreConfig, RetrievalEvaluatorConfig
from open_rag.core import Chunk, Vector
from open_rag.eval.evaluator import RetrievalEvaluator
from open_rag.eval.retrievers import InMemoryRetriever, LiveStoreRetriever
from open_rag.eval.types import EvalCase, EvalCorpus, EvalDataset, Evidence
from open_rag.interfaces.embedder import Embedder
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeVectorStore


class _VocabEmbedder(Embedder):
    def __init__(self) -> None:
        self._vocab = ("qdrant", "chunk", "sqlite")

    @property
    def model_version(self) -> str:
        return "vocab:1"

    @property
    def dim(self) -> int:
        return 4

    async def embed(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for t in texts:
            low = t.lower()
            vals = [float(low.count(w)) for w in self._vocab] + [0.01]
            out.append(
                Vector(chunk_id="", values=vals, embed_dims=4, embed_model=self.model_version)
            )
        return out


def _mk_chunk(cid: str, source: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=f"doc-{cid}",
        pos_key=f"pos-{cid}",
        text=text,
        content_hash=f"h-{cid}",
        strategy="recursive",
        strategy_version="recursive:0.1",
        chunk_index=0,
        token_count=len(text.split()),
        source=source,
    )


async def test_in_memory_retriever_ranks_relevant_first() -> None:
    embedder = _VocabEmbedder()
    chunks = [
        _mk_chunk("c_sql", "/docs/sql.md", "SQLite stores incremental manifest rows."),
        _mk_chunk("c_qd", "/docs/qd.md", "Qdrant stores dense vectors for search."),
    ]
    vecs = await embedder.embed([c.text for c in chunks])
    retriever = InMemoryRetriever(chunks=chunks, chunk_vectors=vecs, embedder=embedder)

    hits = await retriever.retrieve("Where does Qdrant store vectors?", top_k=2)
    assert [h.chunk_id for h in hits] == ["c_qd", "c_sql"]
    assert hits[0].score >= hits[1].score

    empty_ret = InMemoryRetriever(chunks=[], chunk_vectors=[], embedder=embedder)
    assert await empty_ret.retrieve("anything", top_k=5) == []


async def test_live_store_retriever_queries_store_and_handles_empty() -> None:
    embedder = _VocabEmbedder()
    store = FakeVectorStore(FakeStoreConfig())
    await store.ensure_collection(embedder.dim, embedder.model_version)

    # Empty collection returns []
    live = LiveStoreRetriever(store=store, embedder=embedder)
    assert await live.retrieve("qdrant", top_k=5) == []

    # Upsert two chunks and retrieve
    vecs = await embedder.embed(["SQLite manifest", "Qdrant vector store"])
    await store.upsert(
        vecs,
        [
            {"chunk_id": "c1", "doc_id": "d1", "path": "/docs/sql.md", "text": "SQLite manifest"},
            {
                "chunk_id": "c2",
                "doc_id": "d2",
                "path": "/docs/qd.md",
                "text": "Qdrant vector store",
            },
        ],
    )
    hits = await live.retrieve("qdrant", top_k=2)
    assert hits[0].chunk_id == "c2"
    assert hits[0].source == "/docs/qd.md"


async def test_retrieval_evaluator_computes_budget_k_chunk_and_per_class_metrics() -> None:
    embedder = _VocabEmbedder()
    c1 = _mk_chunk("c1", "/docs/qd.md", "Qdrant is the default vector database.")
    c2 = _mk_chunk("c2", "/docs/sql.md", "SQLite holds the incremental manifest.")
    vecs = await embedder.embed([c1.text, c2.text])
    retriever = InMemoryRetriever(chunks=[c1, c2], chunk_vectors=vecs, embedder=embedder)

    corpus = EvalCorpus(
        chunks=[c1, c2],
        doc_texts={"/docs/qd.md": c1.text, "/docs/sql.md": c2.text},
        doc_chunks={"/docs/qd.md": [c1], "/docs/sql.md": [c2]},
    )
    ds = EvalDataset(
        cases=[
            EvalCase(
                id="q1",
                query="Which vector database is default in Qdrant setup?",
                query_class="factual",
                evidence=[Evidence(source="qd.md", quote="Qdrant is the default vector database.")],
            ),
            EvalCase(
                id="q2",
                query="What holds the sqlite manifest?",
                query_class="architecture",
                evidence=[
                    Evidence(source="sql.md", quote="SQLite holds the incremental manifest.")
                ],
            ),
        ],
        dataset_hash="dh",
    )

    ev = RetrievalEvaluator(
        RetrievalEvaluatorConfig(token_budget=100, k_values=[1, 2], bootstrap_samples=50, seed=42)
    )
    res = await ev.evaluate(
        ds,
        retriever,
        corpus=corpus,
        setup_id="rec-1024",
        chunker="recursive",
        chunk_size=1024,
        overlap=128,
        embed_model=embedder.model_version,
        embed_dims=embedder.dim,
        mode="in_memory",
        num_chunks=2,
        avg_chunk_tokens=6.5,
    )
    assert res.budget_metrics["hit_rate"].mean == 1.0
    assert res.budget_metrics["mrr"].mean == 1.0
    assert res.k_metrics[1]["hit_rate"].mean == 1.0
    assert res.evidence_split_rate == 0.0
    assert set(res.per_class) == {"factual", "architecture"}
    assert res.chunk_metrics["token_recall"].mean == 1.0


def test_retrieval_evaluator_registers_via_entry_points() -> None:
    reg = PluginRegistry()
    reg.load_plugins("evaluator")
    assert "retrieval" in reg.names("evaluator")
