"""FastAPI endpoints for OpenRAG ingestion, documents, config, plugins, and logs (M12)."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Body, File, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, SecretStr, ValidationError

from open_rag.api.events import JobEventBroker
from open_rag.api.schemas import (
    ChunkResponse,
    CleanResponse,
    CreateJobRequest,
    DocumentChunksResponse,
    DocumentSummary,
    HealthResponse,
    JobResponse,
    PluginsResponse,
    UploadResponse,
)
from open_rag.config.models import AutoParserConfig
from open_rag.config.settings import Settings
from open_rag.core import doc_id_from_content
from open_rag.indexing._errors import CollectionLockedError
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.state import StateStore
from open_rag.observability.logfire import LogfireRecorder
from open_rag.pipeline.jobs import JobRunner
from open_rag.pipeline.pipeline import Pipeline
from open_rag.registry.registry import PluginRegistry

__all__ = [
    "PLUGIN_KINDS",
    "AppRuntime",
    "allowed_extensions",
    "apply_config_update",
    "build_pipeline",
    "preserve_masked_secrets",
    "router",
    "run_clean_janitor",
    "save_uploaded_file",
]

_STREAM_CHUNK_BYTES = 1 << 20  # 1 MiB
_MASKED_SECRET = "**********"
PLUGIN_KINDS = (
    "source",
    "parser",
    "metadata",
    "chunker",
    "embedder",
    "store",
    "generator",
    "evaluator",
)
_SINGLE_PARSER_EXTENSIONS: dict[str, set[str]] = {
    "markdown": {".md", ".markdown"},
    "pdf": {".pdf"},
    "html": {".html", ".htm"},
    "docx": {".docx"},
    "txt": {".txt"},
    "fake": {".md", ".markdown", ".pdf", ".html", ".htm", ".docx", ".txt"},
}

router = APIRouter()


@dataclass
class AppRuntime:
    """Mutable runtime state owned by one FastAPI app instance."""

    settings: Settings
    registry: PluginRegistry
    state_store: StateStore
    owns_state_store: bool
    runner: JobRunner
    broker: JobEventBroker
    metrics: LogfireRecorder | None = None
    upload_dir: Path | None = None
    eval_jobs: Any = None


def _runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _package_version() -> str:
    try:
        return importlib.metadata.version("open-rag")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "0.1.0"


def allowed_extensions(settings: Settings) -> set[str]:
    """Return the normalized lowercase file extensions accepted by the configured parser."""
    parser_cfg = settings.pipeline.parser
    if isinstance(parser_cfg, AutoParserConfig):
        return {f".{ext.lower().lstrip('.')}" for ext in parser_cfg.by_extension}
    return set(_SINGLE_PARSER_EXTENSIONS.get(parser_cfg.type, set()))


def _resolve_upload_dir(rt: AppRuntime) -> Path:
    if rt.upload_dir is not None:
        return rt.upload_dir
    src_cfg = rt.settings.pipeline.source
    if src_cfg.type == "upload":
        return Path(src_cfg.upload_dir)
    if src_cfg.type == "local":
        return Path(src_cfg.path) / "_uploads"
    return Path(".openrag/uploads")


def _safe_filename(raw_name: str | None) -> str:
    cleaned = (raw_name or "").replace("\\", "/")
    return Path(cleaned).name


def build_pipeline(rt: AppRuntime) -> Pipeline:
    """Build a ``Pipeline`` from runtime settings or raise HTTP 400 on plugin/config error."""
    try:
        return Pipeline.from_settings(rt.settings, rt.registry, rt.state_store)
    except (KeyError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


async def save_uploaded_file(rt: AppRuntime, file: UploadFile) -> UploadResponse:
    """Validate and stream one uploaded file to disk using content-addressed deduplication."""
    filename = _safe_filename(file.filename)
    ext = Path(filename).suffix.lower()
    allowed = allowed_extensions(rt.settings)
    if not filename or not ext or ext not in allowed:
        await file.close()
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(f"unsupported file extension {ext!r}; allowed: {', '.join(sorted(allowed))}"),
        )

    target_dir = _resolve_upload_dir(rt)
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = target_dir / f".upload-{uuid.uuid4().hex}.part"

    max_bytes = rt.settings.api.max_upload_bytes
    hasher = hashlib.sha256()
    total_bytes = 0

    try:
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"upload exceeds max_upload_bytes ({max_bytes})",
                    )
                hasher.update(chunk)
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="uploaded file is empty",
            )

        doc_id = doc_id_from_content(hasher.hexdigest())
        final_path = target_dir / f"{doc_id}{ext}"
        already_exists = final_path.exists()
        if already_exists:
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    return UploadResponse(
        doc_id=doc_id,
        filename=filename,
        path=str(final_path),
        size=total_bytes,
        already_exists=already_exists,
        job_id=None,
    )


def _restore_submodel_secrets(current_submodel: BaseModel, incoming: dict[str, Any]) -> None:
    for field_name in type(current_submodel).model_fields:
        val = getattr(current_submodel, field_name, None)
        if isinstance(val, SecretStr) and incoming.get(field_name) == _MASKED_SECRET:
            incoming[field_name] = val.get_secret_value()


def preserve_masked_secrets(current: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``payload`` with ``**********`` restored from ``current`` secrets."""
    merged = copy.deepcopy(payload)
    pipeline_payload = merged.get("pipeline")
    if isinstance(pipeline_payload, dict):
        for stage_name in ("source", "parser", "metadata", "chunker", "embedder", "store"):
            incoming_stage = pipeline_payload.get(stage_name)
            current_stage = getattr(current.pipeline, stage_name, None)
            if (
                isinstance(incoming_stage, dict)
                and isinstance(current_stage, BaseModel)
                and incoming_stage.get("type") == getattr(current_stage, "type", None)
            ):
                _restore_submodel_secrets(current_stage, incoming_stage)

    for section_name in ("state", "api"):
        incoming_section = merged.get(section_name)
        current_section = getattr(current, section_name, None)
        if isinstance(incoming_section, dict) and isinstance(current_section, BaseModel):
            _restore_submodel_secrets(current_section, incoming_section)
    return merged


def apply_config_update(
    rt: AppRuntime,
    payload: dict[str, Any],
    *,
    keep_masked_secrets: bool = False,
) -> Settings:
    """Validate and apply an in-memory settings update, guarding against active jobs."""
    if rt.runner.has_active_jobs():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="cannot update config while a job is running",
        )
    candidate = preserve_masked_secrets(rt.settings, payload) if keep_masked_secrets else payload
    try:
        new_settings = Settings.model_validate(candidate)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    try:
        rt.registry.validate_pipeline(new_settings)
    except (KeyError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if new_settings.state.path != rt.settings.state.path and rt.owns_state_store:
        db_path = Path(new_settings.state.path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        new_store = SQLiteStateStore(db_path)
        rt.state_store.close()
        rt.state_store = new_store

    rt.settings = new_settings
    return new_settings


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version=_package_version())


@router.get("/metrics")
async def metrics(request: Request) -> PlainTextResponse:
    rt = _runtime(request)
    body = rt.metrics.render_prometheus() if rt.metrics is not None else ""
    return PlainTextResponse(body, media_type="text/plain; version=0.0.4; charset=utf-8")


@router.post("/api/v1/docs/upload", response_model=UploadResponse)
async def upload_document(
    request: Request,
    response: Response,
    file: UploadFile = File(...),  # noqa: B008
    ingest: bool = False,
) -> UploadResponse:
    rt = _runtime(request)
    result = await save_uploaded_file(rt, file)
    response.status_code = status.HTTP_200_OK if result.already_exists else status.HTTP_201_CREATED
    if ingest:
        pipeline = build_pipeline(rt)
        job_id = rt.runner.submit(pipeline).id
        return result.model_copy(update={"job_id": job_id})
    return result


@router.post("/api/v1/jobs", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_job(
    request: Request,
    body: CreateJobRequest = Body(default_factory=CreateJobRequest),  # noqa: B008
) -> JobResponse:
    rt = _runtime(request)
    pipeline = build_pipeline(rt)
    job = rt.runner.submit(pipeline, allow_wipe=body.allow_wipe)
    return JobResponse.from_job(job)


async def run_clean_janitor(rt: AppRuntime) -> CleanResponse:
    """Run the index janitor on demand, refusing if a job or collection lock is active."""
    if rt.runner.has_active_jobs():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="cannot run clean while an ingestion job is active",
        )
    pipeline = build_pipeline(rt)
    try:
        report = await pipeline.clean()
    except CollectionLockedError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return CleanResponse.from_report(report)


@router.post("/api/v1/clean", response_model=CleanResponse)
async def clean_index(request: Request) -> CleanResponse:
    return await run_clean_janitor(_runtime(request))


@router.get("/api/v1/jobs", response_model=list[JobResponse])
async def list_jobs(request: Request) -> list[JobResponse]:
    rt = _runtime(request)
    return [JobResponse.from_job(job) for job in rt.runner.list_jobs()]


@router.get("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def get_job(request: Request, job_id: str) -> JobResponse:
    rt = _runtime(request)
    job = rt.runner.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"job {job_id!r} not found"
        )
    return JobResponse.from_job(job)


@router.delete("/api/v1/jobs/{job_id}", response_model=JobResponse)
async def cancel_job(request: Request, job_id: str) -> JobResponse:
    rt = _runtime(request)
    job = rt.runner.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"job {job_id!r} not found"
        )
    if job.state in ("succeeded", "failed"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"job {job_id!r} already finished in state {job.state!r}",
        )
    rt.runner.cancel(job_id)
    return JobResponse.from_job(job)


@router.get("/api/v1/docs", response_model=list[DocumentSummary])
async def list_docs(request: Request) -> list[DocumentSummary]:
    rt = _runtime(request)
    summaries: list[DocumentSummary] = []
    for doc_id in rt.state_store.all_doc_ids():
        rec = rt.state_store.get(doc_id)
        if rec is None:
            continue
        summaries.append(
            DocumentSummary(
                doc_id=rec.doc_id,
                path=rec.path,
                content_hash=rec.content_hash,
                status=rec.status,
                updated_at=rec.updated_at,
                chunk_count=len(rec.chunk_ids),
                parser_version=rec.parser_version,
                chunker_version=rec.chunker_version,
                embed_model=rec.embed_model,
                embed_dims=rec.embed_dims,
            )
        )
    return summaries


@router.get("/api/v1/docs/{doc_id}/chunks", response_model=DocumentChunksResponse)
async def get_doc_chunks(request: Request, doc_id: str) -> DocumentChunksResponse:
    rt = _runtime(request)
    rec = rt.state_store.get(doc_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"document {doc_id!r} not found"
        )
    idx = rt.state_store.chunk_index(doc_id)
    ordered = sorted(idx.values(), key=lambda c: c.pos_key)
    return DocumentChunksResponse(
        doc_id=rec.doc_id,
        path=rec.path,
        chunks=[
            ChunkResponse(
                chunk_id=c.chunk_id,
                pos_key=c.pos_key,
                content_hash=c.content_hash,
                section=c.section,
                text=c.text,
            )
            for c in ordered
        ],
    )


@router.get("/api/v1/config")
async def get_config(request: Request) -> dict[str, Any]:
    rt = _runtime(request)
    return rt.settings.model_dump(mode="json")


@router.put("/api/v1/config")
async def update_config(
    request: Request,
    payload: dict[str, Any] = Body(...),  # noqa: B008
) -> dict[str, Any]:
    rt = _runtime(request)
    new_settings = apply_config_update(rt, payload, keep_masked_secrets=False)
    return new_settings.model_dump(mode="json")


@router.get("/api/v1/plugins", response_model=PluginsResponse)
async def list_plugins(request: Request) -> PluginsResponse:
    rt = _runtime(request)
    return PluginsResponse(plugins={kind: sorted(rt.registry.names(kind)) for kind in PLUGIN_KINDS})


@router.get("/api/v1/logs")
async def stream_logs(request: Request, run_id: str | None = None) -> StreamingResponse:
    rt = _runtime(request)
    if run_id is not None and rt.runner.get(run_id) is None and not rt.broker.has_run(run_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"run {run_id!r} not found"
        )
    return StreamingResponse(
        rt.broker.stream(run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
