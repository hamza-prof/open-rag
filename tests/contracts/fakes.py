"""Shared ``Fake*`` implementations of all six interfaces (M3).

These are the reference plugins that every contract suite runs against in M3 (no real
providers exist yet). Each ``Fake*`` subclasses its ABC, accepts its config model in
``__init__`` (the registry always calls ``spec.cls(cfg)``), and sets ``__config_model__`` so
entry-point-style discovery could find it too. ``register_fakes(registry)`` wires all six
into a registry under the name ``"fake"``.

Determinism contract: ``FakeChunker``/``FakeEmbedder`` are pure functions of their inputs
(no I/O, no randomness) so the contract suites can assert stable ids/vectors across runs.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import AsyncGenerator
from typing import Any

from open_rag.config.models import (
    FakeChunkerConfig,
    FakeEmbedderConfig,
    FakeEvaluatorConfig,
    FakeGeneratorConfig,
    FakeMetadataConfig,
    FakeParserConfig,
    FakeSourceConfig,
    FakeStoreConfig,
)
from open_rag.core import (
    Chunk,
    DocumentRef,
    Element,
    ElementMetadata,
    ParsedDocument,
    ScoredDoc,
    Vector,
    chunk_id,
    content_hash,
    pos_key,
)
from open_rag.eval.types import (
    CaseScore,
    EvalCorpus,
    EvalDataset,
    EvalMode,
    EvalRetriever,
    MetricCI,
    SetupResult,
)
from open_rag.interfaces.chunker import BaseChunker
from open_rag.interfaces.embedder import Embedder
from open_rag.interfaces.evaluator import Evaluator
from open_rag.interfaces.generator import ChatMessage, Generator
from open_rag.interfaces.metadata import MetadataExtractor
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.source import DocumentSource
from open_rag.interfaces.store import VectorStore
from open_rag.registry.registry import PluginRegistry

__all__ = [
    "FakeSource",
    "FakeParser",
    "FakeMetadataExtractor",
    "FakeChunker",
    "FakeEmbedder",
    "FakeVectorStore",
    "FakeGenerator",
    "FakeEvaluator",
    "register_fakes",
    "fake_doc",
]


def fake_doc(
    doc_id: str = "doc-1",
    content: str = "hello world",
    path: str | None = None,
) -> dict[str, Any]:
    """Build a FakeSource doc spec dict (the shape ``FakeSourceConfig.docs`` expects)."""
    return {"doc_id": doc_id, "path": path or f"/fake/{doc_id}.txt", "content": content}


class FakeSource(DocumentSource):
    __config_model__ = FakeSourceConfig

    def __init__(self, cfg: FakeSourceConfig) -> None:
        self._cfg = cfg
        self._by_id: dict[str, dict[str, Any]] = {d.get("doc_id", ""): d for d in cfg.docs}

    @property
    def connector_type(self) -> str:
        return "fake"

    async def list_documents(self) -> AsyncGenerator[DocumentRef, None]:
        for d in self._cfg.docs:
            content: str = d.get("content", "")
            yield DocumentRef(
                doc_id=d.get("doc_id", ""),
                path=d.get("path", d.get("doc_id", "")),
                size=int(d.get("size", len(content.encode("utf-8")))),
                mtime=float(d.get("mtime", 0.0)),
                ctime=float(d.get("ctime", 0.0)),
                content_hash=d.get(
                    "content_hash",
                    hashlib.sha256(content.encode("utf-8")).hexdigest(),
                ),
                mime=d.get("mime"),
            )

    def read(self, ref: DocumentRef) -> bytes:
        content: str = self._by_id[ref.doc_id].get("content", "")
        return content.encode("utf-8")


class FakeParser(Parser):
    __config_model__ = FakeParserConfig

    def __init__(self, cfg: FakeParserConfig) -> None:
        self._cfg = cfg

    @property
    def parser_version(self) -> str:
        return self._cfg.parser_version

    def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
        text = raw.decode("utf-8", "replace")
        return ParsedDocument(
            doc_id=ref.doc_id,
            source=ref.path,
            parser_version=self.parser_version,
            content_hash=ref.content_hash,
            elements=[
                Element(
                    element_id="e0",
                    kind="text",
                    text=text,
                    metadata=ElementMetadata(source=ref.path),
                )
            ],
            is_complete=True,
        )


class FakeMetadataExtractor(MetadataExtractor):
    __config_model__ = FakeMetadataConfig

    def __init__(self, cfg: FakeMetadataConfig) -> None:
        self._cfg = cfg

    @property
    def extractor_version(self) -> str:
        return "fake-meta:0.1"

    def extract(self, parsed: ParsedDocument) -> dict[str, Any]:
        return {"doc_id": parsed.doc_id, "source": parsed.source}


class FakeChunker(BaseChunker):
    __config_model__ = FakeChunkerConfig

    def __init__(self, cfg: FakeChunkerConfig) -> None:
        self._cfg = cfg

    @property
    def strategy(self) -> str:
        return "fake"

    @property
    def strategy_version(self) -> str:
        return self._cfg.strategy_version

    def chunk(self, parsed: ParsedDocument) -> list[Chunk]:
        out: list[Chunk] = []
        for i, el in enumerate(parsed.elements):
            text = el.text or ""
            if not text:
                continue
            h = content_hash(text)
            cid = chunk_id(self.strategy_version, parsed.doc_id, el.metadata.section, h)
            out.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=parsed.doc_id,
                    pos_key=pos_key(parsed.doc_id, el.metadata.section, i),
                    text=text,
                    content_hash=h,
                    strategy=self.strategy,
                    strategy_version=self.strategy_version,
                    chunk_index=i,
                    section=el.metadata.section,
                    source=parsed.source,
                    parser_version=parsed.parser_version,
                    chunker_version=self.strategy_version,
                )
            )
        return out


class FakeEmbedder(Embedder):
    __config_model__ = FakeEmbedderConfig

    def __init__(self, cfg: FakeEmbedderConfig) -> None:
        self._cfg = cfg

    @property
    def model_version(self) -> str:
        return self._cfg.model_version

    @property
    def dim(self) -> int:
        return self._cfg.dim

    async def embed(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for t in texts:
            digest = hashlib.sha256(t.encode("utf-8")).digest()
            vals = [(b / 127.5 - 1.0) for b in digest[: self._cfg.dim]]
            if len(vals) < self._cfg.dim:
                vals += [0.0] * (self._cfg.dim - len(vals))
            out.append(
                Vector(
                    chunk_id="",
                    values=vals,
                    embed_dims=self._cfg.dim,
                    embed_model=self.model_version,
                )
            )
        return out


def _fake_cond(cond: dict[str, Any], payload: dict[str, Any]) -> bool:
    """One canonical condition ({"field", "match"|"range"}) against a payload."""
    field = cond["field"]
    if field not in payload:
        return False
    val = payload[field]
    if "match" in cond:
        match = cond["match"]
        return val in match if isinstance(match, list) else val == match
    rng = cond["range"]
    checks = {
        "gt": lambda v, b: v > b,
        "gte": lambda v, b: v >= b,
        "lt": lambda v, b: v < b,
        "lte": lambda v, b: v <= b,
    }
    return all(checks[b](val, rng[b]) for b in rng)


def _fake_matches(filter: dict[str, Any], payload: dict[str, Any]) -> bool:
    must = filter.get("must") or []
    must_not = filter.get("must_not") or []
    should = filter.get("should") or []
    return (
        all(_fake_cond(c, payload) for c in must)
        and not any(_fake_cond(c, payload) for c in must_not)
        and (any(_fake_cond(c, payload) for c in should) if should else True)
    )


class FakeVectorStore(VectorStore):
    __config_model__ = FakeStoreConfig

    def __init__(self, cfg: FakeStoreConfig) -> None:
        self._cfg = cfg
        self._points: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self._dim: int | None = None
        self._model: str | None = None

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        if self._dim is not None and self._dim != dim:
            from open_rag.stores import StoreDimensionError

            raise StoreDimensionError(f"docs: expected dim {self._dim}, got {dim}")
        if self._model is not None and self._model != model_version:
            from open_rag.stores import StoreMetadataError

            raise StoreMetadataError(f"docs: recorded model {self._model} != {model_version}")
        self._dim = dim
        self._model = model_version

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        for v, p in zip(vectors, payloads, strict=False):
            cid = str(p["chunk_id"])
            self._points[cid] = (v.values, p)

    async def delete(self, ids: list[str]) -> None:
        for cid in ids:
            self._points.pop(cid, None)  # delete-missing is a no-op

    async def delete_by_filter(self, filter: dict[str, Any] | None) -> int:
        if filter is None:  # match-all
            n = len(self._points)
            self._points.clear()
            return n
        doomed = [cid for cid, (_, p) in self._points.items() if _fake_matches(filter, p)]
        for cid in doomed:
            del self._points[cid]
        return len(doomed)

    async def set_payload(self, ids: list[str], payload: dict[str, Any]) -> None:
        for cid in ids:
            if cid in self._points:
                vals, p = self._points[cid]
                self._points[cid] = (vals, {**p, **payload})

    async def list_ids(self, limit: int, offset: str | None = None) -> tuple[list[str], str | None]:
        ids = list(self._points)  # insertion order
        start = ids.index(offset) + 1 if offset is not None else 0
        page = ids[start : start + limit]
        return page, (page[-1] if page and start + limit < len(ids) else None)

    async def query(
        self,
        vector: list[float],
        top_k: int,
        *,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        na = math.sqrt(sum(a * a for a in vector))
        results: list[ScoredDoc] = []
        for cid, (vals, p) in self._points.items():
            nb = math.sqrt(sum(b * b for b in vals))
            sim = (
                (sum(a * b for a, b in zip(vector, vals, strict=False)) / (na * nb))
                if na and nb
                else 0.0
            )
            score = (sim + 1.0) / 2.0  # COSINE [-1,1] -> [0,1] (store-layer normalization)
            results.append(ScoredDoc(chunk_id=cid, score=score, payload=p))
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


class FakeGenerator(Generator):
    __config_model__ = FakeGeneratorConfig

    def __init__(self, cfg: FakeGeneratorConfig) -> None:
        self._cfg = cfg

    @property
    def model_version(self) -> str:
        return self._cfg.model_version

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        return self._cfg.response

    async def chat(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        if not messages:
            raise ValueError("messages must not be empty")
        return self._cfg.response


class FakeEvaluator(Evaluator):
    __config_model__ = FakeEvaluatorConfig

    def __init__(self, cfg: FakeEvaluatorConfig) -> None:
        self._cfg = cfg

    @property
    def evaluator_name(self) -> str:
        return "fake"

    @property
    def evaluator_version(self) -> str:
        return self._cfg.evaluator_version

    async def evaluate(
        self,
        dataset: EvalDataset,
        retriever: EvalRetriever,
        *,
        corpus: EvalCorpus | None = None,
        setup_id: str = "default",
        chunker: str = "",
        chunk_size: int | None = None,
        overlap: int | None = None,
        embed_model: str = "",
        embed_dims: int = 0,
        mode: EvalMode = "in_memory",
        num_chunks: int = 0,
        avg_chunk_tokens: float = 0.0,
        duration_s: float = 0.0,
        cache_hits: int = 0,
        cache_misses: int = 0,
    ) -> SetupResult:
        cases: list[CaseScore] = []
        for c in dataset.cases:
            hits = await retriever.retrieve(c.query, top_k=5)
            cases.append(
                CaseScore(
                    case_id=c.id,
                    query_class=c.query_class,
                    query=c.query,
                    budget_hit=1.0 if hits else 0.0,
                    budget_recall=1.0 if hits else 0.0,
                    budget_precision=1.0 if hits else 0.0,
                    budget_mrr=1.0 if hits else 0.0,
                    budget_ndcg=1.0 if hits else 0.0,
                    budget_token_recall=1.0 if hits else 0.0,
                    budget_token_precision=1.0 if hits else 0.0,
                    budget_token_iou=1.0 if hits else 0.0,
                    k_scores={5: {"hit_rate": 1.0 if hits else 0.0}},
                    retrieved_sources=[h.source for h in hits],
                    top_score=hits[0].score if hits else None,
                )
            )
        mean = 1.0 if cases else 0.0
        metric = MetricCI(mean=mean, ci_low=mean, ci_high=mean)
        return SetupResult(
            setup_id=setup_id,
            chunker=chunker,
            chunk_size=chunk_size,
            overlap=overlap,
            embed_model=embed_model,
            embed_dims=embed_dims,
            mode=mode,
            num_chunks=num_chunks,
            avg_chunk_tokens=avg_chunk_tokens,
            token_budget=2048,
            k_values=[5],
            budget_metrics={"hit_rate": metric, "mrr": metric},
            k_metrics={5: {"hit_rate": metric}},
            chunk_metrics={},
            evidence_split_rate=None if mode == "live" else 0.0,
            per_class={},
            cases=cases,
            duration_s=duration_s,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )


def register_fakes(registry: PluginRegistry) -> None:
    """Register all ``Fake*`` plugins under the name ``"fake"`` on ``registry``."""
    registry.register("source", "fake", FakeSource, FakeSourceConfig)
    registry.register("parser", "fake", FakeParser, FakeParserConfig)
    registry.register("metadata", "fake", FakeMetadataExtractor, FakeMetadataConfig)
    registry.register("chunker", "fake", FakeChunker, FakeChunkerConfig)
    registry.register("embedder", "fake", FakeEmbedder, FakeEmbedderConfig)
    registry.register("store", "fake", FakeVectorStore, FakeStoreConfig)
    registry.register("generator", "fake", FakeGenerator, FakeGeneratorConfig)
    registry.register("evaluator", "fake", FakeEvaluator, FakeEvaluatorConfig)
