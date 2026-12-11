"""Jinja2 + HTMX web dashboard routes for OpenRAG (M13)."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import yaml
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from pydantic import SecretStr

from open_rag.api.routes import (
    PLUGIN_KINDS,
    AppRuntime,
    allowed_extensions,
    apply_config_update,
    build_pipeline,
    run_clean_janitor,
    save_uploaded_file,
)
from open_rag.api.schemas import CleanResponse, JobResponse
from open_rag.indexing.diff import ChunkRef
from open_rag.pipeline import collection_name

__all__ = ["STATIC_DIR", "TEMPLATES_DIR", "router"]

DASHBOARD_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = DASHBOARD_DIR / "templates"
STATIC_DIR = DASHBOARD_DIR / "static"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
router = APIRouter(include_in_schema=False)

_DOCS_PAGE_SIZE = 25
_CHUNKS_PAGE_SIZE = 50


@dataclass(frozen=True, slots=True)
class _UploadItemView:
    filename: str
    doc_id: str = ""
    size_label: str = ""
    already_exists: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class _ChunkItemView:
    number: int
    chunk: ChunkRef
    word_count: int
    char_count: int


@dataclass(frozen=True, slots=True)
class _PluginItemView:
    name: str
    active: bool
    description: str
    fields: list[str]


@dataclass(frozen=True, slots=True)
class _PluginGroupView:
    kind: str
    items: list[_PluginItemView]


def _runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _package_version() -> str:
    try:
        return importlib.metadata.version("open-rag")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "0.1.0"


def _is_htmx_partial(request: Request) -> bool:
    return (
        request.headers.get("HX-Request") == "true" and request.headers.get("HX-Boosted") != "true"
    )


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _asset_version() -> str:
    """Short cache-busting version derived from static asset modification times."""
    css = STATIC_DIR / "dashboard.css"
    js = STATIC_DIR / "dashboard.js"
    css_m = int(css.stat().st_mtime) if css.exists() else 0
    js_m = int(js.stat().st_mtime) if js.exists() else 0
    return f"{css_m}-{js_m}"


def _base_context(request: Request, active_nav: str) -> dict[str, Any]:
    return {
        "request": request,
        "active_nav": active_nav,
        "app_version": _package_version(),
        "asset_version": _asset_version(),
    }


def _render(
    request: Request,
    full_template: str,
    partial_template: str | None,
    context: dict[str, Any],
    *,
    status_code: int = status.HTTP_200_OK,
) -> HTMLResponse:
    template_name = (
        partial_template
        if partial_template is not None and _is_htmx_partial(request)
        else full_template
    )
    return templates.TemplateResponse(
        request=request,
        name=template_name,
        context=context,
        status_code=status_code,
    )


def _not_found(
    request: Request,
    message: str,
    *,
    back_url: str = "/",
) -> HTMLResponse:
    ctx = _base_context(request, "")
    ctx.update({"message": message, "back_url": back_url})
    return templates.TemplateResponse(
        request=request,
        name="not_found.html",
        context=ctx,
        status_code=status.HTTP_404_NOT_FOUND,
    )


def _stage_cards(rt: AppRuntime) -> list[tuple[str, str]]:
    p = rt.settings.pipeline
    chunk_detail = getattr(p.chunker, "chunk_size", None) or getattr(
        p.chunker, "max_chunk_size", "-"
    )
    return [
        ("Source", p.source.type),
        ("Parser", p.parser.type),
        ("Metadata", p.metadata.type),
        ("Chunker", f"{p.chunker.type} ({chunk_detail})"),
        ("Embedder", f"{p.embedder.type} ({getattr(p.embedder, 'model', '-')})"),
        ("Store", f"{p.store.type} ({getattr(p.store, 'collection', '-')})"),
        ("State DB", rt.settings.state.path),
        ("Max Upload", _format_bytes(rt.settings.api.max_upload_bytes)),
    ]


def _dump_settings_yaml(rt: AppRuntime) -> str:
    dumped = rt.settings.model_dump(mode="json")
    return yaml.safe_dump(dumped, sort_keys=False)


def _build_page_url(base_path: str, params: dict[str, str | int]) -> str:
    filtered = {k: str(v) for k, v in params.items() if str(v) != ""}
    if not filtered:
        return base_path
    return f"{base_path}?{urlencode(filtered)}"


def _job_list_context(
    request: Request,
    rt: AppRuntime,
    *,
    error_message: str | None = None,
    info_message: str | None = None,
) -> dict[str, Any]:
    jobs = [JobResponse.from_job(job) for job in rt.runner.list_jobs()]
    ctx = _base_context(request, "jobs")
    ctx.update(
        {
            "jobs": jobs,
            "has_active_jobs": rt.runner.has_active_jobs(),
            "error_message": error_message,
            "info_message": info_message,
        }
    )
    return ctx


def _overview_context(
    request: Request,
    rt: AppRuntime,
    *,
    clean_report: CleanResponse | None = None,
    clean_error: str | None = None,
) -> dict[str, Any]:
    counts = {"total": 0, "committed": 0, "in_progress": 0, "failed": 0}
    total_chunks = 0
    last_update: str | None = None
    for doc_id in rt.state_store.all_doc_ids():
        rec = rt.state_store.get(doc_id)
        if rec is None:
            continue
        counts["total"] += 1
        if rec.status in counts:
            counts[rec.status] += 1
        total_chunks += len(rec.chunk_ids)
        if last_update is None or rec.updated_at > last_update:
            last_update = rec.updated_at

    jobs = [JobResponse.from_job(j) for j in rt.runner.list_jobs()]
    p = rt.settings.pipeline
    ctx = _base_context(request, "overview")
    ctx.update(
        {
            "doc_counts": counts,
            "total_chunks": total_chunks,
            "state_path": rt.settings.state.path,
            "collection_name": collection_name(rt.settings),
            "last_update": last_update,
            "pipeline_summary": {
                "source": p.source.type,
                "parser": p.parser.type,
                "chunker": p.chunker.type,
                "embedder": p.embedder.type,
                "store": p.store.type,
            },
            "latest_job": jobs[0] if jobs else None,
            "recent_jobs": jobs[:5],
            "has_active_jobs": rt.runner.has_active_jobs(),
            "clean_report": clean_report,
            "clean_error": clean_error,
        }
    )
    return ctx


@router.get("/", response_class=HTMLResponse)
async def overview(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    ctx = _overview_context(request, rt)
    return _render(request, "overview.html", "partials/overview_body.html", ctx)


@router.post("/clean", response_class=HTMLResponse)
async def run_clean_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    target = request.headers.get("HX-Target")
    try:
        report = await run_clean_janitor(rt)
    except HTTPException as exc:
        if target == "jobs-table-container" and _is_htmx_partial(request):
            jctx = _job_list_context(request, rt, error_message=f"Clean failed: {exc.detail}")
            return _render(
                request,
                "jobs.html",
                "partials/jobs_table.html",
                jctx,
                status_code=exc.status_code,
            )
        octx = _overview_context(request, rt, clean_error=str(exc.detail))
        return _render(
            request,
            "overview.html",
            "partials/overview_body.html",
            octx,
            status_code=exc.status_code,
        )

    summary = (
        f"Janitor clean finished: removed {report.orphans_deleted} orphan vectors · "
        f"rebuilt {report.backfilled_docs} docs ({report.backfilled_vectors} vectors) · "
        f"repaired {report.stale_repaired} crashed runs."
    )
    if target == "jobs-table-container" and _is_htmx_partial(request):
        jctx = _job_list_context(
            request,
            rt,
            info_message=summary if report.ok else None,
            error_message="; ".join(report.errors) if report.errors else None,
        )
        return _render(request, "jobs.html", "partials/jobs_table.html", jctx)

    octx = _overview_context(request, rt, clean_report=report)
    return _render(request, "overview.html", "partials/overview_body.html", octx)


@router.get("/jobs", response_class=HTMLResponse)
async def jobs_page(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    ctx = _job_list_context(request, rt)
    return _render(request, "jobs.html", "partials/jobs_table.html", ctx)


@router.post("/jobs", response_model=None)
async def start_job(
    request: Request,
    allow_wipe: bool = Form(default=False),  # noqa: B008
) -> Response:
    rt = _runtime(request)
    try:
        pipeline = build_pipeline(rt)
    except HTTPException as exc:
        ctx = _job_list_context(request, rt, error_message=str(exc.detail))
        return _render(
            request,
            "jobs.html",
            "partials/jobs_table.html",
            ctx,
            status_code=exc.status_code,
        )

    job = rt.runner.submit(pipeline, allow_wipe=allow_wipe)
    if request.headers.get("HX-Target") == "jobs-table-container" and _is_htmx_partial(request):
        ctx = _job_list_context(
            request,
            rt,
            info_message=f"Started ingestion job {job.id}.",
        )
        return _render(request, "jobs.html", "partials/jobs_table.html", ctx)
    return RedirectResponse(url=f"/jobs/{job.id}", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/jobs/{job_id}", response_class=HTMLResponse)
async def job_detail(request: Request, job_id: str) -> HTMLResponse:
    rt = _runtime(request)
    job = rt.runner.get(job_id)
    if job is None:
        return _not_found(request, f"Job {job_id!r} was not found.", back_url="/jobs")

    ctx = _base_context(request, "jobs")
    ctx.update({"job": JobResponse.from_job(job), "error_message": None})
    return _render(request, "job_detail.html", "partials/job_detail_body.html", ctx)


@router.post("/jobs/{job_id}/cancel", response_model=None)
async def cancel_job_action(request: Request, job_id: str) -> Response:
    rt = _runtime(request)
    job = rt.runner.get(job_id)
    if job is None:
        return _not_found(request, f"Job {job_id!r} was not found.", back_url="/jobs")

    if job.state in ("succeeded", "failed"):
        msg = f"Job {job_id!r} already finished in state {job.state!r}."
        if request.headers.get("HX-Target") == "job-detail-body":
            ctx = _base_context(request, "jobs")
            ctx.update({"job": JobResponse.from_job(job), "error_message": msg})
            return _render(
                request,
                "job_detail.html",
                "partials/job_detail_body.html",
                ctx,
                status_code=status.HTTP_409_CONFLICT,
            )
        ctx = _job_list_context(request, rt, error_message=msg)
        return _render(
            request,
            "jobs.html",
            "partials/jobs_table.html",
            ctx,
            status_code=status.HTTP_409_CONFLICT,
        )

    rt.runner.cancel(job_id)
    updated = rt.runner.get(job_id) or job
    if request.headers.get("HX-Target") == "job-detail-body" and _is_htmx_partial(request):
        ctx = _base_context(request, "jobs")
        ctx.update({"job": JobResponse.from_job(updated), "error_message": None})
        return _render(request, "job_detail.html", "partials/job_detail_body.html", ctx)
    if _is_htmx_partial(request):
        ctx = _job_list_context(
            request,
            rt,
            info_message=f"Cancelled job {job_id}.",
        )
        return _render(request, "jobs.html", "partials/jobs_table.html", ctx)
    return RedirectResponse(url=f"/jobs/{job_id}", status_code=status.HTTP_303_SEE_OTHER)


def _upload_page_context(
    request: Request,
    rt: AppRuntime,
    *,
    upload_submitted: bool = False,
    results: list[_UploadItemView] | None = None,
    job_id: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    ctx = _base_context(request, "upload")
    ctx.update(
        {
            "allowed_exts": sorted(allowed_extensions(rt.settings)),
            "max_upload_label": _format_bytes(rt.settings.api.max_upload_bytes),
            "upload_submitted": upload_submitted,
            "results": results or [],
            "job_id": job_id,
            "error_message": error_message,
        }
    )
    return ctx


@router.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    ctx = _upload_page_context(request, rt)
    return _render(request, "upload.html", None, ctx)


@router.post("/upload", response_class=HTMLResponse)
async def upload_files(
    request: Request,
    files: list[UploadFile] = File(default_factory=list),  # noqa: B008
    ingest: bool = Form(default=False),  # noqa: B008
) -> HTMLResponse:
    rt = _runtime(request)
    non_empty = [f for f in files if (f.filename or "").strip() or (f.size or 0) > 0]
    for f in files:
        if f not in non_empty:
            await f.close()

    if not non_empty:
        ctx = _upload_page_context(
            request,
            rt,
            upload_submitted=True,
            error_message="Select at least one file to upload.",
        )
        return _render(
            request,
            "upload.html",
            "partials/upload_results.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    results: list[_UploadItemView] = []
    saved_count = 0
    for upload in non_empty:
        display_name = upload.filename or "(unnamed)"
        try:
            saved = await save_uploaded_file(rt, upload)
            saved_count += 1
            results.append(
                _UploadItemView(
                    filename=saved.filename,
                    doc_id=saved.doc_id,
                    size_label=_format_bytes(saved.size),
                    already_exists=saved.already_exists,
                )
            )
        except HTTPException as exc:
            results.append(
                _UploadItemView(
                    filename=display_name,
                    error=str(exc.detail),
                )
            )

    job_id: str | None = None
    error_message: str | None = None
    if ingest and saved_count > 0:
        try:
            pipeline = build_pipeline(rt)
            job_id = rt.runner.submit(pipeline).id
        except HTTPException as exc:
            error_message = f"Files uploaded, but ingest failed to start: {exc.detail}"

    ctx = _upload_page_context(
        request,
        rt,
        upload_submitted=True,
        results=results,
        job_id=job_id,
        error_message=error_message,
    )
    return _render(request, "upload.html", "partials/upload_results.html", ctx)


@router.get("/documents", response_class=HTMLResponse)
async def documents_page(
    request: Request,
    q: str = "",
    status_filter: str = "",
    page: int = 1,
) -> HTMLResponse:
    rt = _runtime(request)
    # Also accept `?status=` in URL query parameters to match the filter form field name.
    status_param = request.query_params.get("status", status_filter).strip()
    q_clean = q.strip()
    q_norm = q_clean.lower()

    records = [
        rec
        for doc_id in rt.state_store.all_doc_ids()
        if (rec := rt.state_store.get(doc_id)) is not None
    ]
    records.sort(key=lambda r: r.updated_at, reverse=True)

    if q_norm:
        records = [
            rec for rec in records if q_norm in rec.path.lower() or q_norm in rec.doc_id.lower()
        ]
    if status_param:
        records = [rec for rec in records if rec.status == status_param]

    total_docs = len(records)
    total_pages = max(1, (total_docs + _DOCS_PAGE_SIZE - 1) // _DOCS_PAGE_SIZE)
    current_page = min(max(page, 1), total_pages)
    start = (current_page - 1) * _DOCS_PAGE_SIZE
    end = start + _DOCS_PAGE_SIZE
    page_records = records[start:end]

    docs_view = [
        {
            "doc_id": rec.doc_id,
            "path": rec.path,
            "status": rec.status,
            "chunk_count": len(rec.chunk_ids),
            "parser_version": rec.parser_version,
            "chunker_version": rec.chunker_version,
            "embed_model": rec.embed_model,
            "embed_dims": rec.embed_dims,
            "updated_at": rec.updated_at,
        }
        for rec in page_records
    ]

    prev_url = (
        _build_page_url(
            "/documents", {"q": q_clean, "status": status_param, "page": current_page - 1}
        )
        if current_page > 1
        else None
    )
    next_url = (
        _build_page_url(
            "/documents", {"q": q_clean, "status": status_param, "page": current_page + 1}
        )
        if current_page < total_pages
        else None
    )

    ctx = _base_context(request, "documents")
    ctx.update(
        {
            "documents": docs_view,
            "q": q_clean,
            "status_filter": status_param,
            "page": current_page,
            "total_pages": total_pages,
            "total_docs": total_docs,
            "start_idx": start + 1 if page_records else 0,
            "end_idx": start + len(page_records),
            "prev_url": prev_url,
            "next_url": next_url,
        }
    )
    return _render(request, "documents.html", "partials/documents_table.html", ctx)


@router.get("/documents/{doc_id}", response_class=HTMLResponse)
async def document_chunks_page(
    request: Request,
    doc_id: str,
    q: str = "",
    section: str = "",
    page: int = 1,
) -> HTMLResponse:
    rt = _runtime(request)
    rec = rt.state_store.get(doc_id)
    if rec is None:
        return _not_found(
            request,
            f"Document {doc_id!r} was not found.",
            back_url="/documents",
        )

    ordered = sorted(rt.state_store.chunk_index(doc_id).values(), key=lambda c: c.pos_key)
    all_chunk_count = len(ordered)
    sections = sorted({c.section for c in ordered if c.section})

    q_clean = q.strip()
    q_norm = q_clean.lower()
    section_clean = section.strip()

    numbered = list(enumerate(ordered, 1))
    if section_clean:
        numbered = [(idx, c) for idx, c in numbered if c.section == section_clean]
    if q_norm:
        numbered = [
            (idx, c)
            for idx, c in numbered
            if q_norm in c.text.lower()
            or q_norm in c.section.lower()
            or q_norm in c.pos_key.lower()
        ]

    total_matching = len(numbered)
    total_pages = max(1, (total_matching + _CHUNKS_PAGE_SIZE - 1) // _CHUNKS_PAGE_SIZE)
    current_page = min(max(page, 1), total_pages)
    start = (current_page - 1) * _CHUNKS_PAGE_SIZE
    end = start + _CHUNKS_PAGE_SIZE
    page_items = [
        _ChunkItemView(
            number=idx,
            chunk=chunk,
            word_count=len(chunk.text.split()),
            char_count=len(chunk.text),
        )
        for idx, chunk in numbered[start:end]
    ]

    base_path = f"/documents/{doc_id}"
    prev_url = (
        _build_page_url(
            base_path, {"q": q_clean, "section": section_clean, "page": current_page - 1}
        )
        if current_page > 1
        else None
    )
    next_url = (
        _build_page_url(
            base_path, {"q": q_clean, "section": section_clean, "page": current_page + 1}
        )
        if current_page < total_pages
        else None
    )

    ctx = _base_context(request, "documents")
    ctx.update(
        {
            "doc": rec,
            "all_chunk_count": all_chunk_count,
            "sections": sections,
            "q": q_clean,
            "section_filter": section_clean,
            "chunks": page_items,
            "page": current_page,
            "total_pages": total_pages,
            "total_matching": total_matching,
            "start_idx": start + 1 if page_items else 0,
            "end_idx": start + len(page_items),
            "prev_url": prev_url,
            "next_url": next_url,
        }
    )
    return _render(request, "document_chunks.html", "partials/chunks_list.html", ctx)


def _config_context(
    request: Request,
    rt: AppRuntime,
    *,
    config_yaml: str,
    error_message: str | None = None,
    success_message: str | None = None,
) -> dict[str, Any]:
    ctx = _base_context(request, "config")
    ctx.update(
        {
            "config_yaml": config_yaml,
            "stage_cards": _stage_cards(rt),
            "has_active_jobs": rt.runner.has_active_jobs(),
            "error_message": error_message,
            "success_message": success_message,
        }
    )
    return ctx


def _settings_form_defaults(rt: AppRuntime) -> dict[str, Any]:
    p = rt.settings.pipeline
    src = p.source
    chk = p.chunker
    emb = p.embedder
    st = p.store

    def _has_secret(obj: object, attr: str) -> bool:
        return isinstance(getattr(obj, attr, None), SecretStr)

    return {
        "source_type": src.type,
        "local_path": getattr(src, "path", "./data") if src.type == "local" else "./data",
        "upload_dir": (
            getattr(src, "upload_dir", ".openrag/uploads")
            if src.type == "upload"
            else ".openrag/uploads"
        ),
        "parser_type": p.parser.type,
        "chunker_type": chk.type,
        "recursive_chunk_size": getattr(chk, "chunk_size", 1024)
        if chk.type == "recursive"
        else 1024,
        "recursive_overlap": getattr(chk, "overlap", 128) if chk.type == "recursive" else 128,
        "fixed_chunk_size": getattr(chk, "chunk_size", 1024) if chk.type == "fixed" else 1024,
        "fixed_overlap": getattr(chk, "overlap", 0) if chk.type == "fixed" else 0,
        "section_max_chunk_size": (
            getattr(chk, "max_chunk_size", 1024) if chk.type == "section" else 1024
        ),
        "semantic_provider": getattr(chk, "provider", "openai")
        if chk.type == "semantic"
        else "openai",
        "semantic_embed_model": getattr(chk, "embed_model", "text-embedding-3-small")
        if chk.type == "semantic"
        else "text-embedding-3-small",
        "semantic_max_chunk_size": (
            getattr(chk, "max_chunk_size", 1024) if chk.type == "semantic" else 1024
        ),
        "semantic_similarity_threshold": (
            getattr(chk, "similarity_threshold", 0.5) if chk.type == "semantic" else 0.5
        ),
        "semantic_base_url": (getattr(chk, "base_url", None) or "")
        if chk.type == "semantic"
        else "",
        "semantic_has_key": chk.type == "semantic" and _has_secret(chk, "api_key"),
        "embedder_type": emb.type,
        "openrouter_model": (
            getattr(emb, "model", "nvidia/nemotron-3.5-embed-1b:free")
            if emb.type == "openrouter"
            else "nvidia/nemotron-3.5-embed-1b:free"
        ),
        "openrouter_dim": getattr(emb, "dim", 2048) if emb.type == "openrouter" else 2048,
        "openrouter_base_url": (
            getattr(emb, "base_url", "https://openrouter.ai/api/v1")
            if emb.type == "openrouter"
            else "https://openrouter.ai/api/v1"
        ),
        "openrouter_has_key": emb.type == "openrouter" and _has_secret(emb, "api_key"),
        "ollama_host": (
            getattr(emb, "host", "http://localhost:11434")
            if emb.type == "ollama"
            else "http://localhost:11434"
        ),
        "ollama_model": (
            getattr(emb, "model", "nomic-embed-text")
            if emb.type == "ollama"
            else "nomic-embed-text"
        ),
        "ollama_dim": getattr(emb, "dim", 768) if emb.type == "ollama" else 768,
        "openai_model": (
            getattr(emb, "model", "text-embedding-3-small")
            if emb.type == "openai"
            else "text-embedding-3-small"
        ),
        "openai_dim": getattr(emb, "dim", 1536) if emb.type == "openai" else 1536,
        "openai_base_url": (getattr(emb, "base_url", None) or "") if emb.type == "openai" else "",
        "openai_has_key": emb.type == "openai" and _has_secret(emb, "api_key"),
        "store_type": st.type,
        "qdrant_host": getattr(st, "host", "localhost") if st.type == "qdrant" else "localhost",
        "qdrant_grpc_port": getattr(st, "grpc_port", 6334) if st.type == "qdrant" else 6334,
        "qdrant_collection": (
            getattr(st, "collection", "openrag") if st.type == "qdrant" else "openrag"
        ),
        "chroma_collection": (
            getattr(st, "collection", "openrag") if st.type == "chroma" else "openrag"
        ),
        "chroma_path": (getattr(st, "path", ".openrag/chroma") or "")
        if st.type == "chroma"
        else ".openrag/chroma",
        "chroma_host": (getattr(st, "host", None) or "") if st.type == "chroma" else "",
        "chroma_port": getattr(st, "port", 8000) if st.type == "chroma" else 8000,
        "pgvector_has_dsn": st.type == "pgvector" and _has_secret(st, "dsn"),
        "pgvector_collection": (
            getattr(st, "collection", "openrag") if st.type == "pgvector" else "openrag"
        ),
        "pgvector_schema_name": (
            getattr(st, "schema_name", "public") if st.type == "pgvector" else "public"
        ),
        "weaviate_url": (
            getattr(st, "url", "http://localhost:8080")
            if st.type == "weaviate"
            else "http://localhost:8080"
        ),
        "weaviate_grpc_port": getattr(st, "grpc_port", 50051) if st.type == "weaviate" else 50051,
        "weaviate_collection": (
            getattr(st, "collection", "Openrag") if st.type == "weaviate" else "Openrag"
        ),
        "weaviate_has_key": st.type == "weaviate" and _has_secret(st, "api_key"),
        "milvus_uri": (
            getattr(st, "uri", ".openrag/milvus.db")
            if st.type == "milvus"
            else ".openrag/milvus.db"
        ),
        "milvus_collection": (
            getattr(st, "collection", "openrag") if st.type == "milvus" else "openrag"
        ),
        "milvus_has_token": st.type == "milvus" and _has_secret(st, "token"),
        "lancedb_uri": (
            getattr(st, "uri", ".openrag/lancedb") if st.type == "lancedb" else ".openrag/lancedb"
        ),
        "lancedb_collection": (
            getattr(st, "collection", "openrag") if st.type == "lancedb" else "openrag"
        ),
        "lancedb_region": (getattr(st, "region", None) or "") if st.type == "lancedb" else "",
        "lancedb_has_key": st.type == "lancedb" and _has_secret(st, "api_key"),
        "pinecone_index_name": (
            getattr(st, "index_name", "openrag") if st.type == "pinecone" else "openrag"
        ),
        "pinecone_namespace": (
            getattr(st, "namespace", "default") if st.type == "pinecone" else "default"
        ),
        "pinecone_cloud": getattr(st, "cloud", "aws") if st.type == "pinecone" else "aws",
        "pinecone_region": (
            getattr(st, "region", "us-east-1") if st.type == "pinecone" else "us-east-1"
        ),
        "pinecone_host": (getattr(st, "host", None) or "") if st.type == "pinecone" else "",
        "pinecone_has_key": st.type == "pinecone" and _has_secret(st, "api_key"),
        "metadata_tags": ", ".join(getattr(p.metadata, "tags", []) or []),
        "state_path": rt.settings.state.path,
        "max_upload_mib": max(1, rt.settings.api.max_upload_bytes // (1024 * 1024)),
    }


def _fstr(form: Mapping[str, Any], key: str, default: str = "") -> str:
    val = form.get(key)
    return val.strip() if isinstance(val, str) else default


def _fopt(form: Mapping[str, Any], key: str) -> str | None:
    val = _fstr(form, key)
    return val if val else None


def _fint(form: Mapping[str, Any], key: str, label: str) -> int:
    raw = _fstr(form, key)
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{label} must be an integer (got {raw!r})") from exc


def _ffloat(form: Mapping[str, Any], key: str, label: str) -> float:
    raw = _fstr(form, key)
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{label} must be a number (got {raw!r})") from exc


def _fsecret(form: Mapping[str, Any], key: str, has_existing: bool) -> str | None:
    raw = _fstr(form, key)
    if raw:
        return raw
    return "**********" if has_existing else None


def _build_settings_payload_from_form(
    rt: AppRuntime,
    form: Mapping[str, Any],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    current = rt.settings.model_dump(mode="json")

    source_type = _fstr(form, "source_type", str(defaults["source_type"]))
    if source_type == "local":
        source_cfg: dict[str, Any] = {"type": "local", "path": _fstr(form, "local_path", "./data")}
    elif source_type == "upload":
        source_cfg = {
            "type": "upload",
            "upload_dir": _fstr(form, "upload_dir", ".openrag/uploads"),
        }
    else:
        source_cfg = current["pipeline"]["source"]

    parser_type = _fstr(form, "parser_type", str(defaults["parser_type"]))
    if parser_type == current["pipeline"]["parser"].get("type"):
        parser_cfg: dict[str, Any] = current["pipeline"]["parser"]
    else:
        parser_cfg = {"type": parser_type}

    chunker_type = _fstr(form, "chunker_type", str(defaults["chunker_type"]))
    if chunker_type == "recursive":
        chunker_cfg: dict[str, Any] = {
            "type": "recursive",
            "chunk_size": _fint(form, "recursive_chunk_size", "Recursive chunk size"),
            "overlap": _fint(form, "recursive_overlap", "Recursive overlap"),
        }
    elif chunker_type == "fixed":
        chunker_cfg = {
            "type": "fixed",
            "chunk_size": _fint(form, "fixed_chunk_size", "Fixed chunk size"),
            "overlap": _fint(form, "fixed_overlap", "Fixed overlap"),
        }
    elif chunker_type == "section":
        chunker_cfg = {
            "type": "section",
            "max_chunk_size": _fint(form, "section_max_chunk_size", "Section max chunk size"),
        }
    elif chunker_type == "semantic":
        chunker_cfg = {
            "type": "semantic",
            "provider": _fstr(form, "semantic_provider", "openai"),
            "embed_model": _fstr(form, "semantic_embed_model", "text-embedding-3-small"),
            "max_chunk_size": _fint(form, "semantic_max_chunk_size", "Semantic max chunk size"),
            "similarity_threshold": _ffloat(
                form, "semantic_similarity_threshold", "Similarity threshold"
            ),
            "base_url": _fopt(form, "semantic_base_url"),
            "api_key": _fsecret(form, "semantic_api_key", bool(defaults["semantic_has_key"])),
        }
    else:
        chunker_cfg = current["pipeline"]["chunker"]

    embedder_type = _fstr(form, "embedder_type", str(defaults["embedder_type"]))
    if embedder_type == "openrouter":
        embedder_cfg: dict[str, Any] = {
            "type": "openrouter",
            "model": _fstr(form, "openrouter_model") or "nvidia/nemotron-3.5-embed-1b:free",
            "dim": _fint(form, "openrouter_dim", "OpenRouter vector dimensions"),
            "base_url": _fstr(form, "openrouter_base_url") or "https://openrouter.ai/api/v1",
            "api_key": _fsecret(form, "openrouter_api_key", bool(defaults["openrouter_has_key"])),
        }
    elif embedder_type == "ollama":
        embedder_cfg = {
            "type": "ollama",
            "host": _fstr(form, "ollama_host", "http://localhost:11434"),
            "model": _fstr(form, "ollama_model", "nomic-embed-text"),
            "dim": _fint(form, "ollama_dim", "Ollama vector dimensions"),
        }
    elif embedder_type == "openai":
        embedder_cfg = {
            "type": "openai",
            "model": _fstr(form, "openai_model", "text-embedding-3-small"),
            "dim": _fint(form, "openai_dim", "OpenAI vector dimensions"),
            "base_url": _fopt(form, "openai_base_url"),
            "api_key": _fsecret(form, "openai_api_key", bool(defaults["openai_has_key"])),
        }
    else:
        embedder_cfg = current["pipeline"]["embedder"]

    store_type = _fstr(form, "store_type", str(defaults["store_type"]))
    if store_type == "qdrant":
        store_cfg: dict[str, Any] = {
            "type": "qdrant",
            "host": _fstr(form, "qdrant_host", "localhost"),
            "grpc_port": _fint(form, "qdrant_grpc_port", "Qdrant gRPC port"),
            "collection": _fstr(form, "qdrant_collection", "openrag"),
        }
    elif store_type == "chroma":
        store_cfg = {
            "type": "chroma",
            "collection": _fstr(form, "chroma_collection", "openrag"),
            "path": _fopt(form, "chroma_path"),
            "host": _fopt(form, "chroma_host"),
            "port": _fint(form, "chroma_port", "Chroma port"),
        }
    elif store_type == "pgvector":
        dsn = _fsecret(form, "pgvector_dsn", bool(defaults["pgvector_has_dsn"]))
        if not dsn:
            raise ValueError("Postgres DSN is required for pgvector.")
        store_cfg = {
            "type": "pgvector",
            "dsn": dsn,
            "collection": _fstr(form, "pgvector_collection", "openrag"),
            "schema_name": _fstr(form, "pgvector_schema_name", "public"),
        }
    elif store_type == "weaviate":
        store_cfg = {
            "type": "weaviate",
            "url": _fstr(form, "weaviate_url", "http://localhost:8080"),
            "grpc_port": _fint(form, "weaviate_grpc_port", "Weaviate gRPC port"),
            "collection": _fstr(form, "weaviate_collection", "Openrag"),
            "api_key": _fsecret(form, "weaviate_api_key", bool(defaults["weaviate_has_key"])),
        }
    elif store_type == "milvus":
        store_cfg = {
            "type": "milvus",
            "uri": _fstr(form, "milvus_uri", ".openrag/milvus.db"),
            "collection": _fstr(form, "milvus_collection", "openrag"),
            "token": _fsecret(form, "milvus_token", bool(defaults["milvus_has_token"])),
        }
    elif store_type == "lancedb":
        store_cfg = {
            "type": "lancedb",
            "uri": _fstr(form, "lancedb_uri", ".openrag/lancedb"),
            "collection": _fstr(form, "lancedb_collection", "openrag"),
            "region": _fopt(form, "lancedb_region"),
            "api_key": _fsecret(form, "lancedb_api_key", bool(defaults["lancedb_has_key"])),
        }
    elif store_type == "pinecone":
        p_key = _fsecret(form, "pinecone_api_key", bool(defaults["pinecone_has_key"]))
        if not p_key:
            raise ValueError("Pinecone API Key is required for Pinecone.")
        store_cfg = {
            "type": "pinecone",
            "api_key": p_key,
            "index_name": _fstr(form, "pinecone_index_name") or "openrag",
            "namespace": _fstr(form, "pinecone_namespace") or "default",
            "host": _fopt(form, "pinecone_host"),
            "cloud": _fstr(form, "pinecone_cloud") or "aws",
            "region": _fstr(form, "pinecone_region") or "us-east-1",
        }
    else:
        store_cfg = current["pipeline"]["store"]

    metadata_cfg = dict(current["pipeline"]["metadata"])
    if metadata_cfg.get("type") == "default" and "metadata_tags" in form:
        raw_tags = _fstr(form, "metadata_tags")
        metadata_cfg["tags"] = [t.strip() for t in raw_tags.split(",") if t.strip()]

    max_mib = _fint(form, "max_upload_mib", "Max upload size (MiB)")
    return {
        "pipeline": {
            "source": source_cfg,
            "parser": parser_cfg,
            "metadata": metadata_cfg,
            "chunker": chunker_cfg,
            "embedder": embedder_cfg,
            "store": store_cfg,
        },
        "state": {"path": _fstr(form, "state_path", ".openrag/state.db")},
        "api": {"max_upload_bytes": max_mib * 1024 * 1024},
    }


def _settings_context(
    request: Request,
    rt: AppRuntime,
    *,
    form_values: dict[str, Any] | None = None,
    error_message: str | None = None,
    success_message: str | None = None,
) -> dict[str, Any]:
    ctx = _base_context(request, "settings")
    ctx.update(
        {
            "form": form_values if form_values is not None else _settings_form_defaults(rt),
            "has_active_jobs": rt.runner.has_active_jobs(),
            "error_message": error_message,
            "success_message": success_message,
        }
    )
    return ctx


@router.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    ctx = _settings_context(request, rt)
    return _render(request, "settings.html", "partials/settings_form.html", ctx)


@router.post("/settings", response_class=HTMLResponse)
async def save_settings_page(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    defaults = _settings_form_defaults(rt)
    raw_form = await request.form()

    submitted_view = dict(defaults)
    for k in defaults:
        if k.endswith(("_has_key", "_has_dsn", "_has_token")):
            continue
        if k in raw_form:
            submitted_view[k] = _fstr(raw_form, k)

    try:
        payload = _build_settings_payload_from_form(rt, raw_form, defaults)
        apply_config_update(rt, payload, keep_masked_secrets=True)
    except ValueError as exc:
        ctx = _settings_context(
            request,
            rt,
            form_values=submitted_view,
            error_message=str(exc),
        )
        return _render(
            request,
            "settings.html",
            "partials/settings_form.html",
            ctx,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )
    except HTTPException as exc:
        ctx = _settings_context(
            request,
            rt,
            form_values=submitted_view,
            error_message=str(exc.detail),
        )
        return _render(
            request,
            "settings.html",
            "partials/settings_form.html",
            ctx,
            status_code=exc.status_code,
        )

    ctx = _settings_context(
        request,
        rt,
        form_values=_settings_form_defaults(rt),
        success_message="Settings validated and applied in memory.",
    )
    return _render(request, "settings.html", "partials/settings_form.html", ctx)


@router.get("/config", response_class=HTMLResponse)
async def config_page(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    ctx = _config_context(request, rt, config_yaml=_dump_settings_yaml(rt))
    return _render(request, "config.html", "partials/config_editor.html", ctx)


@router.post("/config", response_class=HTMLResponse)
async def save_config_page(
    request: Request,
    config_yaml: str = Form(...),  # noqa: B008
) -> HTMLResponse:
    rt = _runtime(request)
    try:
        parsed = yaml.safe_load(config_yaml)
    except yaml.YAMLError as exc:
        ctx = _config_context(
            request,
            rt,
            config_yaml=config_yaml,
            error_message=f"Invalid YAML syntax: {exc}",
        )
        return _render(
            request,
            "config.html",
            "partials/config_editor.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if not isinstance(parsed, dict):
        ctx = _config_context(
            request,
            rt,
            config_yaml=config_yaml,
            error_message="Configuration YAML must define a mapping at the top level.",
        )
        return _render(
            request,
            "config.html",
            "partials/config_editor.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        apply_config_update(rt, parsed, keep_masked_secrets=True)
    except HTTPException as exc:
        ctx = _config_context(
            request,
            rt,
            config_yaml=config_yaml,
            error_message=str(exc.detail),
        )
        return _render(
            request,
            "config.html",
            "partials/config_editor.html",
            ctx,
            status_code=exc.status_code,
        )

    ctx = _config_context(
        request,
        rt,
        config_yaml=_dump_settings_yaml(rt),
        success_message="Configuration validated and applied in memory.",
    )
    return _render(request, "config.html", "partials/config_editor.html", ctx)


@router.get("/plugins", response_class=HTMLResponse)
async def plugins_page(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    active_by_kind: dict[str, str] = {}
    for stage_kind in ("source", "parser", "metadata", "chunker", "embedder", "store"):
        stage_cfg = getattr(rt.settings.pipeline, stage_kind, None)
        if stage_cfg is not None:
            active_by_kind[stage_kind] = str(getattr(stage_cfg, "type", ""))

    groups: list[_PluginGroupView] = []
    for kind in PLUGIN_KINDS:
        items: list[_PluginItemView] = []
        for name in sorted(rt.registry.names(kind)):
            spec = rt.registry.get(kind, name)
            doc = (spec.cls.__doc__ or "").strip().splitlines()
            desc = doc[0].strip() if doc else ""
            fields = sorted(f for f in spec.config_model.model_fields if f != "type")
            items.append(
                _PluginItemView(
                    name=name,
                    active=(active_by_kind.get(kind) == name),
                    description=desc,
                    fields=fields,
                )
            )
        groups.append(_PluginGroupView(kind=kind, items=items))

    ctx = _base_context(request, "plugins")
    ctx.update({"plugin_groups": groups})
    return _render(request, "plugins.html", None, ctx)


@router.get("/logs", response_class=HTMLResponse)
async def logs_page(request: Request, run_id: str | None = None) -> HTMLResponse:
    rt = _runtime(request)
    selected_run_id = run_id.strip() if run_id and run_id.strip() else None
    stream_url = (
        f"/api/v1/logs?{urlencode({'run_id': selected_run_id})}"
        if selected_run_id
        else "/api/v1/logs"
    )
    jobs = [JobResponse.from_job(j) for j in rt.runner.list_jobs()]
    ctx = _base_context(request, "logs")
    ctx.update(
        {
            "jobs": jobs,
            "selected_run_id": selected_run_id,
            "stream_url": stream_url,
        }
    )
    return _render(request, "logs.html", None, ctx)
