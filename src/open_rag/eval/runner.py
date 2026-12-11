"""Sweep and live-store evaluation orchestrator (Phase 2A)."""

from __future__ import annotations

import time
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from open_rag.chunkers.base import _count_tokens
from open_rag.config.models import RetrievalEvaluatorConfig
from open_rag.config.settings import Settings
from open_rag.core import Chunk, ParsedDocument
from open_rag.embedders._errors import EmbeddingDimensionError
from open_rag.eval.cache import CachedEmbedder, SQLiteEvalCache
from open_rag.eval.config import EvalSweepConfig
from open_rag.eval.dataset import (
    DatasetValidationError,
    compute_dataset_hash,
    filter_dataset,
    load_dataset,
    validate_dataset,
)
from open_rag.eval.evaluator import RetrievalEvaluator
from open_rag.eval.matching import corpus_doc_text
from open_rag.eval.retrievers import InMemoryRetriever, LiveStoreRetriever
from open_rag.eval.types import EvalCorpus, EvalDataset, EvalReport, SetupResult
from open_rag.interfaces.chunker import BaseChunker
from open_rag.interfaces.embedder import EmbedderProtocol
from open_rag.interfaces.store import VectorStoreProtocol
from open_rag.pipeline import build_source_and_parser
from open_rag.registry.registry import PluginRegistry

__all__ = ["parse_eval_model_spec", "run_eval"]


def parse_eval_model_spec(spec: str) -> tuple[str | None, str, int | None]:
    """Parse ``[PROVIDER::]NAME[@DIM]`` into ``(provider, model, dim)``.

    Uses ``::`` for optional provider prefix because Ollama tags contain ``:`` and OpenRouter
    models contain ``/``.
    """
    provider: str | None = None
    rest = spec.strip()
    if "::" in rest:
        prov, _, tail = rest.partition("::")
        if not prov or not tail:
            raise ValueError(f"bad model {spec!r}: expected [PROVIDER::]NAME[@DIM]")
        provider = prov
        rest = tail
    name, sep, dim_str = rest.rpartition("@") if "@" in rest else (rest, "", "")
    if not name:
        raise ValueError(f"bad model {spec!r}: expected [PROVIDER::]NAME[@DIM]")
    if not sep:
        return provider, name, None
    if not dim_str.isdigit() or int(dim_str) <= 0:
        raise ValueError(f"bad model {spec!r}: DIM must be a positive whole number")
    return provider, name, int(dim_str)


def _chunker_cfg(
    name: str,
    size: int,
    overlap: int | None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    if name == "section":
        return {"type": name, "max_chunk_size": size}
    if name == "semantic":
        cfg: dict[str, Any] = {"type": "semantic", "max_chunk_size": size}
        if settings is not None:
            if settings.pipeline.chunker.type == "semantic":
                cfg = settings.pipeline.chunker.model_dump()
                cfg["max_chunk_size"] = size
            elif settings.pipeline.embedder.type in ("ollama", "openai", "openrouter"):
                emb = settings.pipeline.embedder
                cfg["provider"] = emb.type
                cfg["embed_model"] = emb.model
                if emb.type == "ollama":
                    cfg["base_url"] = emb.host
                else:
                    if emb.base_url is not None:
                        cfg["base_url"] = emb.base_url
                    if emb.api_key is not None:
                        cfg["api_key"] = emb.api_key
        return cfg
    ov = size // 8 if overlap is None else overlap
    return {"type": name, "chunk_size": size, "overlap": ov}


async def _parse_corpus(
    settings: Settings, registry: PluginRegistry, path_override: str | None
) -> tuple[list[ParsedDocument], list[str]]:
    source, parser = build_source_and_parser(settings, registry, path_override)
    parsed: list[ParsedDocument] = []
    errors: list[str] = []
    async for ref in source.list_documents():
        try:
            parsed.append(parser.parse(ref, source.read(ref)))
        except Exception as exc:
            errors.append(f"{ref.path}: {exc}")
    return parsed, errors


def _build_embedder(
    settings: Settings,
    registry: PluginRegistry,
    provider: str | None,
    model: str | None,
    dim: int | None,
) -> EmbedderProtocol:
    base = settings.pipeline.embedder.model_dump()
    if provider is not None and provider != base.get("type"):
        cfg: dict[str, Any] = {"type": provider}
        if model is not None:
            cfg["model_version" if provider == "fake" else "model"] = model
        if dim is not None:
            cfg["dim"] = dim
    else:
        cfg = dict(base)
        if model is not None:
            cfg["model_version" if cfg.get("type") == "fake" else "model"] = model
        if dim is not None:
            cfg["dim"] = dim
    return registry.build("embedder", cfg["type"], cfg)  # type: ignore[no-any-return]


def _metric_mean(res: SetupResult, name: str) -> float:
    m = res.budget_metrics.get(name)
    return m.mean if m is not None else 0.0


def _rank_key(res: SetupResult) -> tuple[float, float, float]:
    return (
        _metric_mean(res, "ndcg"),
        _metric_mean(res, "mrr"),
        _metric_mean(res, "hit_rate"),
    )


async def run_eval(
    settings: Settings,
    registry: PluginRegistry,
    *,
    sweep: EvalSweepConfig,
    dataset: EvalDataset | None = None,
) -> EvalReport:
    """Execute a Phase 2A evaluation sweep (in-memory or ``--live``) and return ``EvalReport``."""
    raw_ds = dataset if dataset is not None else load_dataset(Path(sweep.dataset))
    filtered = filter_dataset(raw_ds, include_drafts=sweep.include_drafts)
    report_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(UTC).isoformat()

    if not filtered.cases:
        return EvalReport(
            report_id=report_id,
            created_at=created_at,
            dataset_hash=filtered.dataset_hash,
            num_cases=0,
            setups=[],
            errors=["no reviewed cases to evaluate (add reviewed rows or pass --include-drafts)"],
        )

    parsed_docs, parse_errors = await _parse_corpus(settings, registry, sweep.path)
    doc_texts = {doc.source: corpus_doc_text(doc) for doc in parsed_docs}
    errors: list[str] = list(parse_errors)

    val_report = validate_dataset(filtered, doc_texts)
    if not val_report.ok:
        if not sweep.skip_invalid:
            raise DatasetValidationError(val_report)
        bad_ids = {iss.case_id for iss in val_report.issues}
        for iss in val_report.issues:
            errors.append(f"skipped invalid [{iss.case_id}] {iss.source}: {iss.reason}")
        kept = [c for c in filtered.cases if c.id not in bad_ids]
        filtered = EvalDataset(
            cases=kept,
            dataset_hash=compute_dataset_hash(kept),
            version=filtered.version,
        )
        if not filtered.cases:
            return EvalReport(
                report_id=report_id,
                created_at=created_at,
                dataset_hash=filtered.dataset_hash,
                num_cases=0,
                setups=[],
                errors=errors,
            )

    evaluator = RetrievalEvaluator(
        RetrievalEvaluatorConfig(
            token_budget=sweep.token_budget,
            k_values=sweep.k_values,
            hit_threshold=sweep.hit_threshold,
            bootstrap_samples=sweep.bootstrap_samples,
            seed=sweep.seed,
        )
    )

    cache_ctx = (
        SQLiteEvalCache(sweep.cache_path) if sweep.cache_path is not None else nullcontext(None)
    )
    setups: list[SetupResult] = []

    with cache_ctx as cache:
        if sweep.live:
            t0 = time.perf_counter()
            store_cfg = settings.pipeline.store.model_dump()
            store: VectorStoreProtocol = registry.build("store", store_cfg["type"], store_cfg)
            base_emb = _build_embedder(settings, registry, None, None, None)
            wrapped_emb = CachedEmbedder(base_emb, cache=cache)
            live_ret = LiveStoreRetriever(store=store, embedder=wrapped_emb)
            live_corpus = EvalCorpus(chunks=[], doc_texts=doc_texts, doc_chunks={})
            res = await evaluator.evaluate(
                filtered,
                live_ret,
                corpus=live_corpus,
                setup_id=f"live:{store_cfg['type']}:{wrapped_emb.model_version}",
                chunker="live",
                chunk_size=None,
                overlap=None,
                embed_model=wrapped_emb.model_version,
                embed_dims=wrapped_emb.dim,
                mode="live",
                num_chunks=0,
                avg_chunk_tokens=0.0,
                duration_s=time.perf_counter() - t0,
                cache_hits=wrapped_emb.hits,
                cache_misses=wrapped_emb.misses,
            )
            setups.append(res)
        else:
            p = settings.pipeline
            chunker_names = sweep.chunkers or [p.chunker.type]
            default_size = int(
                getattr(p.chunker, "chunk_size", None)
                or getattr(p.chunker, "max_chunk_size", None)
                or 1024
            )
            chunk_sizes = sweep.chunk_sizes or [default_size]
            overlaps: list[int | None] = sweep.overlaps or [None]
            model_specs: list[tuple[str | None, str | None, int | None]] = (
                [parse_eval_model_spec(m) for m in sweep.models]
                if sweep.models
                else [(None, None, None)]
            )

            for ch_name in chunker_names:
                for size in chunk_sizes:
                    ch_overlaps = [None] if ch_name in ("section", "semantic") else overlaps
                    for ov in ch_overlaps:
                        raw_ch_cfg = _chunker_cfg(ch_name, size, ov, settings=settings)
                        eff_ov = raw_ch_cfg.get("overlap")
                        try:
                            chunker: BaseChunker = registry.build("chunker", ch_name, raw_ch_cfg)
                        except (KeyError, ValidationError) as exc:
                            errors.append(f"chunker {ch_name} size={size}: {exc}")
                            continue

                        doc_chunks: dict[str, list[Chunk]] = {}
                        all_chunks: list[Chunk] = []
                        for doc in parsed_docs:
                            chs = chunker.chunk(doc)
                            doc_chunks[doc.source] = chs
                            all_chunks.extend(chs)

                        if not all_chunks:
                            errors.append(f"chunker {ch_name} size={size}: produced 0 chunks")
                            continue

                        tok_counts = [
                            c.token_count if c.token_count is not None else _count_tokens(c.text)
                            for c in all_chunks
                        ]
                        avg_tok = sum(tok_counts) / len(tok_counts)
                        corpus = EvalCorpus(
                            chunks=all_chunks, doc_texts=doc_texts, doc_chunks=doc_chunks
                        )

                        for prov, mod, dim in model_specs:
                            try:
                                base_emb = _build_embedder(settings, registry, prov, mod, dim)
                            except (KeyError, ValidationError) as exc:
                                errors.append(f"embedder {mod or 'default'}: {exc}")
                                continue
                            wrapped_emb = CachedEmbedder(base_emb, cache=cache)
                            setup_id = f"{ch_name}@{size}"
                            if eff_ov is not None:
                                setup_id += f"/{eff_ov}"
                            setup_id += f" | {wrapped_emb.model_version}"

                            t0 = time.perf_counter()
                            try:
                                chunk_vecs = await wrapped_emb.embed([c.text for c in all_chunks])
                                retriever = InMemoryRetriever(
                                    chunks=all_chunks,
                                    chunk_vectors=chunk_vecs,
                                    embedder=wrapped_emb,
                                )
                                res = await evaluator.evaluate(
                                    filtered,
                                    retriever,
                                    corpus=corpus,
                                    setup_id=setup_id,
                                    chunker=ch_name,
                                    chunk_size=size,
                                    overlap=eff_ov,
                                    embed_model=wrapped_emb.model_version,
                                    embed_dims=wrapped_emb.dim,
                                    mode="in_memory",
                                    num_chunks=len(all_chunks),
                                    avg_chunk_tokens=avg_tok,
                                    duration_s=time.perf_counter() - t0,
                                    cache_hits=wrapped_emb.hits,
                                    cache_misses=wrapped_emb.misses,
                                )
                            except EmbeddingDimensionError as exc:
                                errors.append(f"{setup_id}: dimension mismatch: {exc}")
                                continue
                            except Exception as exc:
                                errors.append(f"{setup_id}: {type(exc).__name__}: {exc}")
                                continue
                            setups.append(res)

    setups.sort(key=_rank_key, reverse=True)
    return EvalReport(
        report_id=report_id,
        created_at=created_at,
        dataset_hash=filtered.dataset_hash,
        num_cases=len(filtered.cases),
        setups=setups,
        errors=errors,
    )
