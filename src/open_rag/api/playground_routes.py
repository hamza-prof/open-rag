"""FastAPI endpoints and shared logic for the OpenRAG Chunk & Retrieval Playground."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import ValidationError

from open_rag.api.routes import AppRuntime, allowed_extensions
from open_rag.api.schemas import (
    PlaygroundChunkPreview,
    PlaygroundChunkRequest,
    PlaygroundChunkResponse,
    PlaygroundChunkSetupResult,
    PlaygroundHit,
    PlaygroundModelRanking,
    PlaygroundQueryRequest,
    PlaygroundQueryResponse,
    PlaygroundRankedPassage,
)
from open_rag.chunkers.base import _count_tokens
from open_rag.cli import chunker_config
from open_rag.core import (
    Chunk,
    DocumentRef,
    Element,
    ElementMetadata,
    ParsedDocument,
    doc_id_from_content,
)
from open_rag.embedders._errors import EmbeddingDimensionError
from open_rag.eval.metrics import select_by_token_budget
from open_rag.eval.retrievers import _cosine_normalized
from open_rag.eval.runner import _build_embedder, parse_eval_model_spec
from open_rag.eval.types import RetrievedChunk
from open_rag.interfaces.chunker import BaseChunker
from open_rag.interfaces.embedder import EmbedderProtocol
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.store import VectorStoreProtocol
from open_rag.pipeline import build_source_and_parser, collection_name
from open_rag.stores._base import validate_filter

__all__ = [
    "parse_inline_bytes",
    "router",
    "run_playground_chunk",
    "run_playground_query",
]

router = APIRouter()

_FORMAT_EXT = {
    "markdown": ".md",
    "txt": ".txt",
    "html": ".html",
}


def _runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _chunk_tokens(chunk: Chunk) -> int:
    return chunk.token_count if chunk.token_count is not None else _count_tokens(chunk.text)


def _has_table_or_code(chunk: Chunk) -> tuple[bool, bool]:
    text = chunk.text
    meta = chunk.metadata or {}
    el_kinds = meta.get("element_kinds")
    if isinstance(el_kinds, list):
        has_table = "table" in el_kinds
        has_code = "code" in el_kinds
        return has_table, has_code
    has_code = "```" in text
    has_table = any(
        line.strip().startswith("|") and "|" in line.strip()[1:] for line in text.splitlines()
    )
    return has_table, has_code


def _build_inline_ref(filename: str, raw: bytes) -> DocumentRef:
    digest = hashlib.sha256(raw).hexdigest()
    now = time.time()
    return DocumentRef(
        doc_id=doc_id_from_content(digest),
        path=filename,
        size=len(raw),
        mtime=now,
        ctime=now,
        content_hash=digest,
    )


def _fallback_text_document(ref: DocumentRef, raw: bytes) -> ParsedDocument:
    """Parse UTF-8 plain text without requiring the optional ``[parsers]`` extra."""
    text = raw.decode("utf-8", errors="replace").strip()
    elements: list[Element] = []
    if text:
        for idx, para in enumerate(p.strip() for p in text.split("\n\n") if p.strip()):
            elements.append(
                Element(
                    element_id=f"p{idx}",
                    kind="text",
                    text=para,
                    metadata=ElementMetadata(source=ref.path),
                )
            )
    return ParsedDocument(
        doc_id=ref.doc_id,
        source=ref.path,
        parser_version="playground-txt:0.1",
        content_hash=ref.content_hash,
        elements=elements,
        is_complete=True,
    )


def parse_inline_bytes(
    rt: AppRuntime,
    filename: str,
    raw: bytes,
    *,
    parser_hint: str | None = None,
) -> ParsedDocument:
    """Parse an in-memory byte payload using OpenRAG's registered parsers."""
    ref = _build_inline_ref(filename, raw)
    ext = Path(filename).suffix.lower()
    if parser_hint == "markdown" or ext in (".md", ".markdown"):
        parser: Parser = rt.registry.build("parser", "markdown", {"type": "markdown"})
        return parser.parse(ref, raw)

    if parser_hint == "txt" or ext == ".txt":
        try:
            parser = rt.registry.build("parser", "txt", {"type": "txt"})
            return parser.parse(ref, raw)
        except (ImportError, KeyError, Exception):
            return _fallback_text_document(ref, raw)

    try:
        parser = rt.registry.build(
            "parser",
            rt.settings.pipeline.parser.type,
            rt.settings.pipeline.parser.model_dump(),
        )
        return parser.parse(ref, raw)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"could not parse {filename!r}: {exc}",
        ) from exc


async def run_playground_query(
    rt: AppRuntime,
    req: PlaygroundQueryRequest,
) -> PlaygroundQueryResponse:
    """Query the live configured ``VectorStore`` and return enriched ranked chunks."""
    q_text = req.query.strip()
    if not q_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="query must not be empty",
        )

    try:
        norm_filter = validate_filter(req.filter)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    p = rt.settings.pipeline
    try:
        embedder: EmbedderProtocol = rt.registry.build(
            "embedder", p.embedder.type, p.embedder.model_dump()
        )
        store: VectorStoreProtocol = rt.registry.build("store", p.store.type, p.store.model_dump())
    except (KeyError, ValidationError, ValueError, ImportError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    t0 = time.perf_counter()
    try:
        (q_vec,) = await embedder.embed([q_text])
        raw_hits = await store.query(q_vec.values, req.top_k, filter=norm_filter)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"retrieval failed: {type(exc).__name__}: {exc}",
        ) from exc
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Fallback text lookup cache per doc_id in case a store payload omits raw text
    chunk_text_cache: dict[str, dict[str, str]] = {}
    retrieved: list[RetrievedChunk] = []
    payload_by_id: dict[str, dict[str, Any]] = {}

    for hit in raw_hits:
        payload = dict(hit.payload or {})
        doc_id = str(payload.get("doc_id") or "")
        text = str(payload.get("text") or "")
        if not text and doc_id:
            if doc_id not in chunk_text_cache:
                idx = rt.state_store.chunk_index(doc_id)
                chunk_text_cache[doc_id] = {c.chunk_id: c.text for c in idx.values()}
            text = chunk_text_cache[doc_id].get(hit.chunk_id, "")
        source = str(payload.get("path") or payload.get("source") or "")
        raw_section = payload.get("section")
        section = str(raw_section) if raw_section else None
        tok = _count_tokens(text) if text else 0
        payload_by_id[hit.chunk_id] = payload
        retrieved.append(
            RetrievedChunk(
                chunk_id=hit.chunk_id,
                doc_id=doc_id,
                source=source,
                text=text,
                score=float(hit.score),
                token_count=tok,
                section=section,
            )
        )

    if req.token_budget is not None:
        retrieved = select_by_token_budget(retrieved, req.token_budget)

    hits = [
        PlaygroundHit(
            rank=i,
            chunk_id=rc.chunk_id,
            doc_id=rc.doc_id,
            source=rc.source,
            section=rc.section,
            text=rc.text,
            score=rc.score,
            token_count=rc.token_count,
            payload=payload_by_id.get(rc.chunk_id, {}),
        )
        for i, rc in enumerate(retrieved, start=1)
    ]

    return PlaygroundQueryResponse(
        query=q_text,
        embed_model=embedder.model_version,
        store_type=p.store.type,
        collection=collection_name(rt.settings),
        elapsed_ms=round(elapsed_ms, 2),
        total_tokens=sum(h.token_count for h in hits),
        token_budget=req.token_budget,
        hits=hits,
    )


async def _parse_playground_inputs(
    rt: AppRuntime,
    req: PlaygroundChunkRequest,
    inline_docs: list[ParsedDocument] | None = None,
) -> tuple[list[ParsedDocument], list[str]]:
    if inline_docs is not None:
        return inline_docs, []

    if req.input_mode == "text":
        raw_text = (req.text or "").strip()
        if not raw_text:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="provide sample text when input_mode='text'",
            )
        ext = _FORMAT_EXT[req.text_format]
        doc = parse_inline_bytes(
            rt,
            f"sample{ext}",
            raw_text.encode("utf-8"),
            parser_hint=req.text_format,
        )
        return [doc], []

    if req.input_mode == "doc":
        if not req.doc_id:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="doc_id is required when input_mode='doc'",
            )
        rec = rt.state_store.get(req.doc_id)
        if rec is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"document {req.doc_id!r} not found",
            )
        disk_path = Path(rec.path)
        if disk_path.is_file():
            doc = parse_inline_bytes(rt, disk_path.name, disk_path.read_bytes())
            return [doc], []
        # Fall back to reconstructing a ParsedDocument from stored chunk texts
        ordered = sorted(rt.state_store.chunk_index(rec.doc_id).values(), key=lambda c: c.pos_key)
        elements = [
            Element(
                element_id=f"c{i}",
                kind="text",
                text=c.text,
                metadata=ElementMetadata(source=rec.path, section=c.section or None),
            )
            for i, c in enumerate(ordered)
            if c.text
        ]
        return [
            ParsedDocument(
                doc_id=rec.doc_id,
                source=rec.path,
                parser_version=rec.parser_version,
                content_hash=rec.content_hash,
                elements=elements,
                is_complete=True,
            )
        ], []

    # input_mode == "source" (matches `openrag dry-run [--path ...]`)
    try:
        source, parser = build_source_and_parser(rt.settings, rt.registry, req.source_path)
    except (KeyError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    parsed: list[ParsedDocument] = []
    errors: list[str] = []
    try:
        async for ref in source.list_documents():
            try:
                parsed.append(parser.parse(ref, source.read(ref)))
            except Exception as exc:
                errors.append(f"{ref.path}: {exc}")
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"failed to list source documents: {exc}",
        ) from exc

    return parsed, errors


async def run_playground_chunk(
    rt: AppRuntime,
    req: PlaygroundChunkRequest,
    *,
    inline_docs: list[ParsedDocument] | None = None,
) -> PlaygroundChunkResponse:
    """Run an in-memory chunker sweep (and optional query ranking) with zero side effects."""
    t0 = time.perf_counter()
    p = rt.settings.pipeline
    chunker_names = req.chunkers or [p.chunker.type]
    default_size = int(
        getattr(p.chunker, "chunk_size", None) or getattr(p.chunker, "max_chunk_size", None) or 1024
    )
    chunk_sizes = req.chunk_sizes or [default_size]

    available_chunkers = set(rt.registry.names("chunker"))
    for name in chunker_names:
        if name not in available_chunkers:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"unknown chunker {name!r}; available: {sorted(available_chunkers)}",
            )

    for size in chunk_sizes:
        if size <= 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"chunk_sizes must be positive (got {size})",
            )

    model_specs: list[tuple[str | None, str | None, int | None]] = []
    if req.models:
        for spec in req.models:
            try:
                model_specs.append(parse_eval_model_spec(spec))
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
                ) from exc
    elif req.query and req.query.strip():
        model_specs = [(None, None, None)]

    parsed_docs, parse_errors = await _parse_playground_inputs(rt, req, inline_docs=inline_docs)
    if not parsed_docs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="no documents could be parsed — check source path or input text",
        )

    setups: list[PlaygroundChunkSetupResult] = []
    built_chunks_by_idx: list[list[Chunk]] = []

    for name in chunker_names:
        for size in chunk_sizes:
            cfg = chunker_config(name, size, req.overlap, settings=rt.settings)
            if name == "semantic" and req.similarity_threshold is not None:
                cfg["similarity_threshold"] = req.similarity_threshold
            eff_ov = cfg.get("overlap")
            label = f"{name}@{size}" + (f"/{eff_ov}" if eff_ov is not None else "")
            try:
                chunker: BaseChunker = rt.registry.build("chunker", name, cfg)
                items = [c for doc in parsed_docs for c in chunker.chunk(doc)]
            except (ValidationError, ValueError, KeyError, Exception) as exc:
                setups.append(
                    PlaygroundChunkSetupResult(
                        label=label,
                        chunker=name,
                        chunk_size=size,
                        overlap=eff_ov,
                        error=str(exc),
                    )
                )
                built_chunks_by_idx.append([])
                continue

            toks = [_chunk_tokens(c) for c in items]
            previews: list[PlaygroundChunkPreview] = []
            for idx, (ch, tok) in enumerate(
                zip(items[: req.max_preview_chunks], toks[: req.max_preview_chunks], strict=True),
                start=1,
            ):
                has_table, has_code = _has_table_or_code(ch)
                previews.append(
                    PlaygroundChunkPreview(
                        index=idx,
                        chunk_id=ch.chunk_id,
                        source=ch.source or "",
                        section=ch.section,
                        token_count=tok,
                        char_count=len(ch.text),
                        text=ch.text,
                        has_table=has_table,
                        has_code=has_code,
                    )
                )

            setups.append(
                PlaygroundChunkSetupResult(
                    label=label,
                    chunker=name,
                    chunk_size=size,
                    overlap=eff_ov,
                    num_chunks=len(items),
                    avg_tokens=round(sum(toks) / len(toks), 1) if toks else 0.0,
                    min_tokens=min(toks) if toks else 0,
                    max_tokens=max(toks) if toks else 0,
                    chunks=previews,
                    truncated_chunks=max(0, len(items) - len(previews)),
                )
            )
            built_chunks_by_idx.append(items)

    # Optional in-memory query ranking across setups and models (mirrors `openrag dry-run --query`)
    q_text = (req.query or "").strip()
    if q_text and model_specs:
        for prov, mod, dim in model_specs:
            try:
                embedder = _build_embedder(rt.settings, rt.registry, prov, mod, dim)
            except (KeyError, ValidationError, ValueError) as exc:
                for setup in setups:
                    if setup.error is None:
                        setup.rankings.append(
                            PlaygroundModelRanking(
                                model_version=mod or "default",
                                elapsed_ms=0.0,
                                error=str(exc),
                            )
                        )
                continue

            for setup, items in zip(setups, built_chunks_by_idx, strict=True):
                if setup.error is not None or not items:
                    continue
                mt0 = time.perf_counter()
                try:
                    vecs = await embedder.embed([c.text for c in items] + [q_text])
                except EmbeddingDimensionError as exc:
                    setup.rankings.append(
                        PlaygroundModelRanking(
                            model_version=embedder.model_version,
                            elapsed_ms=round((time.perf_counter() - mt0) * 1000.0, 2),
                            error=f"{exc} — pass NAME@DIM",
                        )
                    )
                    continue
                except Exception as exc:
                    setup.rankings.append(
                        PlaygroundModelRanking(
                            model_version=embedder.model_version,
                            elapsed_ms=round((time.perf_counter() - mt0) * 1000.0, 2),
                            error=f"{type(exc).__name__}: {exc}",
                        )
                    )
                    continue

                q_vec = vecs[-1].values
                scored = sorted(
                    (
                        (_cosine_normalized(q_vec, v.values), c)
                        for v, c in zip(vecs[:-1], items, strict=True)
                    ),
                    key=lambda pair: (-pair[0], pair[1].chunk_id),
                )
                passages = [
                    PlaygroundRankedPassage(
                        rank=r,
                        score=round(score, 4),
                        chunk_id=c.chunk_id,
                        source=c.source or "",
                        section=c.section,
                        token_count=_chunk_tokens(c),
                        text=c.text,
                    )
                    for r, (score, c) in enumerate(scored[: req.top_k], start=1)
                ]
                setup.rankings.append(
                    PlaygroundModelRanking(
                        model_version=embedder.model_version,
                        elapsed_ms=round((time.perf_counter() - mt0) * 1000.0, 2),
                        passages=passages,
                    )
                )

    return PlaygroundChunkResponse(
        parsed_docs=len(parsed_docs),
        parse_errors=parse_errors,
        setups=setups,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


@router.post("/api/v1/playground/query", response_model=PlaygroundQueryResponse)
async def playground_query(
    request: Request,
    body: PlaygroundQueryRequest,
) -> PlaygroundQueryResponse:
    return await run_playground_query(_runtime(request), body)


@router.post("/api/v1/playground/chunk", response_model=PlaygroundChunkResponse)
async def playground_chunk(
    request: Request,
    body: PlaygroundChunkRequest,
) -> PlaygroundChunkResponse:
    return await run_playground_chunk(_runtime(request), body)


@router.post("/api/v1/playground/chunk-upload", response_model=PlaygroundChunkResponse)
async def playground_chunk_upload(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
    chunkers: str = Form(default=""),  # noqa: B008
    chunk_sizes: str = Form(default=""),  # noqa: B008
    overlap: str = Form(default=""),  # noqa: B008
    query: str = Form(default=""),  # noqa: B008
    models: str = Form(default=""),  # noqa: B008
    top_k: int = Form(default=3),  # noqa: B008
) -> PlaygroundChunkResponse:
    """Parse an uploaded file purely in memory and test chunking without indexing it."""
    rt = _runtime(request)
    filename = Path((file.filename or "upload.md").replace("\\", "/")).name
    ext = Path(filename).suffix.lower()
    allowed = allowed_extensions(rt.settings)
    if not ext or ext not in allowed:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"unsupported file extension {ext!r}; allowed: {', '.join(sorted(allowed))}",
        )

    raw = await file.read(rt.settings.api.max_upload_bytes + 1)
    await file.close()
    if len(raw) > rt.settings.api.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"file exceeds max_upload_bytes ({rt.settings.api.max_upload_bytes})",
        )
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="uploaded file is empty"
        )

    doc = parse_inline_bytes(rt, filename, raw)
    ch_list = [s.strip() for s in chunkers.split(",") if s.strip()]
    try:
        sz_list = [int(s.strip()) for s in chunk_sizes.split(",") if s.strip()]
        ov_val = int(overlap.strip()) if overlap.strip() else None
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"invalid numeric chunk parameter: {exc}",
        ) from exc
    mod_list = [s.strip() for s in models.split(",") if s.strip()]

    req = PlaygroundChunkRequest(
        input_mode="text",
        chunkers=ch_list,
        chunk_sizes=sz_list,
        overlap=ov_val,
        query=query.strip() or None,
        models=mod_list,
        top_k=max(1, min(top_k, 20)),
    )
    return await run_playground_chunk(rt, req, inline_docs=[doc])
