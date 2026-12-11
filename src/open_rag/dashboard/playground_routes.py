"""HTMX + Jinja2 web routes for the OpenRAG Chunk & Retrieval Playground."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from open_rag.api.playground_routes import (
    parse_inline_bytes,
    run_playground_chunk,
    run_playground_query,
)
from open_rag.api.routes import AppRuntime, allowed_extensions
from open_rag.api.schemas import (
    PlaygroundChunkRequest,
    PlaygroundChunkResponse,
    PlaygroundQueryRequest,
    PlaygroundQueryResponse,
)
from open_rag.dashboard.routes import _base_context, _render
from open_rag.pipeline import collection_name

__all__ = ["router"]

router = APIRouter(include_in_schema=False)

_SAMPLE_MARKDOWN = """# OpenRAG Incremental Indexing

OpenRAG uses two-level hashing (document SHA-256 + normalized chunk content hash) backed by
a SQLite WAL manifest so re-running ingestion on unchanged files performs 0 embeddings and
0 vector writes.

## Chunking Comparison

| Strategy | Atomic Tables | Overlap | Best For |
|---|---:|---:|---|
| Recursive | Yes | Configurable | Mixed technical docs |
| Section | Yes | None | Structured specs & manuals |
| Semantic | Yes | None | Long narrative prose |

## Quickstart Example

```bash
openrag ingest
openrag dry-run --chunker recursive,section --chunk-size 256,512
openrag serve
```
"""


def _runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _indexed_docs(rt: AppRuntime) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for doc_id in rt.state_store.all_doc_ids():
        rec = rt.state_store.get(doc_id)
        if rec is not None:
            docs.append({"doc_id": rec.doc_id, "path": rec.path})
    docs.sort(key=lambda d: d["path"])
    return docs


def _playground_context(
    request: Request,
    rt: AppRuntime,
    *,
    tab: str = "query",
    query_form: dict[str, Any] | None = None,
    query_result: PlaygroundQueryResponse | None = None,
    query_error: str | None = None,
    chunk_form: dict[str, Any] | None = None,
    chunk_result: PlaygroundChunkResponse | None = None,
    chunk_error: str | None = None,
) -> dict[str, Any]:
    p = rt.settings.pipeline
    default_size = int(
        getattr(p.chunker, "chunk_size", None) or getattr(p.chunker, "max_chunk_size", None) or 512
    )
    available_chunkers = sorted(
        name for name in rt.registry.names("chunker") if name != "fake" or p.chunker.type == "fake"
    )
    default_query_form: dict[str, Any] = {
        "query": "",
        "top_k": 5,
        "token_budget": "",
        "filter_path": "",
        "filter_section": "",
        "filter_tag": "",
    }
    if query_form:
        default_query_form.update(query_form)

    default_chunk_form: dict[str, Any] = {
        "input_mode": "text",
        "text": _SAMPLE_MARKDOWN,
        "text_format": "markdown",
        "doc_id": "",
        "source_path": "",
        "chunkers": [p.chunker.type],
        "chunk_sizes": str(default_size),
        "overlap": "",
        "similarity_threshold": "0.5",
        "query": "",
        "models": "",
        "top_k": 3,
    }
    if chunk_form:
        default_chunk_form.update(chunk_form)

    ctx = _base_context(request, "playground")
    ctx.update(
        {
            "active_tab": tab if tab in ("query", "chunk") else "query",
            "active_store": p.store.type,
            "active_collection": collection_name(rt.settings),
            "active_embedder": f"{p.embedder.type} ({getattr(p.embedder, 'model', '-')})",
            "available_chunkers": available_chunkers,
            "allowed_exts": sorted(allowed_extensions(rt.settings)),
            "indexed_docs": _indexed_docs(rt),
            "qform": default_query_form,
            "query_result": query_result,
            "query_error": query_error,
            "cform": default_chunk_form,
            "chunk_result": chunk_result,
            "chunk_error": chunk_error,
        }
    )
    return ctx


@router.get("/playground", response_class=HTMLResponse)
async def playground_page(request: Request, tab: str = "query") -> HTMLResponse:
    rt = _runtime(request)
    ctx = _playground_context(request, rt, tab=tab)
    return _render(request, "playground.html", None, ctx)


@router.post("/playground/query", response_class=HTMLResponse)
async def playground_query_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()

    def _s(key: str, default: str = "") -> str:
        val = form.get(key)
        return val.strip() if isinstance(val, str) else default

    query_text = _s("query")
    top_k_raw = _s("top_k", "5")
    budget_raw = _s("token_budget")
    filter_path = _s("filter_path")
    filter_section = _s("filter_section")
    filter_tag = _s("filter_tag")

    qform = {
        "query": query_text,
        "top_k": top_k_raw,
        "token_budget": budget_raw,
        "filter_path": filter_path,
        "filter_section": filter_section,
        "filter_tag": filter_tag,
    }

    try:
        top_k = max(1, min(int(top_k_raw), 50))
        token_budget = int(budget_raw) if budget_raw else None
        if token_budget is not None and token_budget <= 0:
            raise ValueError("Token budget must be a positive integer.")
    except ValueError as exc:
        ctx = _playground_context(request, rt, tab="query", query_form=qform, query_error=str(exc))
        return _render(
            request,
            "playground.html",
            "partials/playground_query_results.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    must: list[dict[str, Any]] = []
    if filter_path:
        must.append({"field": "path", "match": filter_path})
    if filter_section:
        must.append({"field": "section", "match": filter_section})
    if filter_tag:
        must.append({"field": "tags", "match": filter_tag})
    filter_dsl = {"must": must} if must else None

    try:
        req = PlaygroundQueryRequest(
            query=query_text,
            top_k=top_k,
            token_budget=token_budget,
            filter=filter_dsl,
        )
        result = await run_playground_query(rt, req)
    except HTTPException as exc:
        ctx = _playground_context(
            request, rt, tab="query", query_form=qform, query_error=str(exc.detail)
        )
        return _render(
            request,
            "playground.html",
            "partials/playground_query_results.html",
            ctx,
            status_code=exc.status_code,
        )
    except Exception as exc:
        ctx = _playground_context(request, rt, tab="query", query_form=qform, query_error=str(exc))
        return _render(
            request,
            "playground.html",
            "partials/playground_query_results.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    ctx = _playground_context(request, rt, tab="query", query_form=qform, query_result=result)
    return _render(request, "playground.html", "partials/playground_query_results.html", ctx)


@router.post("/playground/chunk", response_class=HTMLResponse)
async def playground_chunk_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()

    def _s(key: str, default: str = "") -> str:
        val = form.get(key)
        return val.strip() if isinstance(val, str) else default

    input_mode_raw = _s("input_mode", "text")
    text_val = form.get("text")
    text_str = text_val if isinstance(text_val, str) else ""
    text_format_raw = _s("text_format", "markdown")
    text_format: Literal["markdown", "txt", "html"] = (
        text_format_raw if text_format_raw in ("markdown", "txt", "html") else "markdown"  # type: ignore[assignment]
    )
    doc_id = _s("doc_id")
    source_path = _s("source_path")
    chunkers = [str(v).strip() for v in form.getlist("chunkers") if str(v).strip()]
    chunk_sizes_raw = _s("chunk_sizes", "512")
    overlap_raw = _s("overlap")
    sim_raw = _s("similarity_threshold")
    query_text = _s("query")
    models_raw = _s("models")
    top_k_raw = _s("top_k", "3")

    cform: dict[str, Any] = {
        "input_mode": input_mode_raw,
        "text": text_str,
        "text_format": text_format,
        "doc_id": doc_id,
        "source_path": source_path,
        "chunkers": chunkers or [rt.settings.pipeline.chunker.type],
        "chunk_sizes": chunk_sizes_raw,
        "overlap": overlap_raw,
        "similarity_threshold": sim_raw or "0.5",
        "query": query_text,
        "models": models_raw,
        "top_k": top_k_raw,
    }

    try:
        sizes = [int(x.strip()) for x in chunk_sizes_raw.split(",") if x.strip()]
        if not sizes or any(s <= 0 for s in sizes):
            raise ValueError("Chunk sizes must be positive integers (e.g. 256, 512).")
        overlap = int(overlap_raw) if overlap_raw else None
        if overlap is not None and overlap < 0:
            raise ValueError("Overlap must be >= 0.")
        sim_thresh = float(sim_raw) if sim_raw else None
        top_k = max(1, min(int(top_k_raw), 20))
    except ValueError as exc:
        ctx = _playground_context(request, rt, tab="chunk", chunk_form=cform, chunk_error=str(exc))
        return _render(
            request,
            "playground.html",
            "partials/playground_chunk_results.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    models = [m.strip() for m in models_raw.split(",") if m.strip()]
    inline_docs = None
    eff_mode: Literal["text", "doc", "source"] = "text"

    try:
        if input_mode_raw == "upload":
            uploaded = form.get("sample_file")
            if (
                not isinstance(uploaded, StarletteUploadFile)
                or not (uploaded.filename or "").strip()
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Select a file to test in Upload File mode.",
                )
            fname = Path((uploaded.filename or "upload.md").replace("\\", "/")).name
            raw = await uploaded.read(rt.settings.api.max_upload_bytes + 1)
            await uploaded.close()
            if not raw:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded test file is empty.",
                )
            if len(raw) > rt.settings.api.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail="Uploaded test file exceeds max_upload_bytes.",
                )
            inline_docs = [parse_inline_bytes(rt, fname, raw)]
        elif input_mode_raw == "doc":
            eff_mode = "doc"
        elif input_mode_raw == "source":
            eff_mode = "source"
        else:
            eff_mode = "text"

        req = PlaygroundChunkRequest(
            input_mode=eff_mode,
            text=text_str if eff_mode == "text" else None,
            text_format=text_format,
            doc_id=doc_id or None,
            source_path=source_path or None,
            chunkers=chunkers,
            chunk_sizes=sizes,
            overlap=overlap,
            similarity_threshold=sim_thresh,
            query=query_text or None,
            models=models,
            top_k=top_k,
        )
        result = await run_playground_chunk(rt, req, inline_docs=inline_docs)
    except HTTPException as exc:
        ctx = _playground_context(
            request, rt, tab="chunk", chunk_form=cform, chunk_error=str(exc.detail)
        )
        return _render(
            request,
            "playground.html",
            "partials/playground_chunk_results.html",
            ctx,
            status_code=exc.status_code,
        )
    except Exception as exc:
        ctx = _playground_context(request, rt, tab="chunk", chunk_form=cform, chunk_error=str(exc))
        return _render(
            request,
            "playground.html",
            "partials/playground_chunk_results.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    ctx = _playground_context(request, rt, tab="chunk", chunk_form=cform, chunk_result=result)
    return _render(request, "playground.html", "partials/playground_chunk_results.html", ctx)
