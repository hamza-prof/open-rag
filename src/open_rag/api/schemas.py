"""Pydantic request and response schemas for the M12 FastAPI surface."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict

from open_rag.pipeline.jobs import Job, JobState
from open_rag.pipeline.pipeline import RunReport

__all__ = [
    "ChunkResponse",
    "CreateJobRequest",
    "DocumentChunksResponse",
    "DocumentSummary",
    "HealthResponse",
    "JobResponse",
    "PluginsResponse",
    "RunReportResponse",
    "UploadResponse",
]


class HealthResponse(BaseModel):
    """Liveness payload returned by ``GET /health``."""

    status: Literal["ok"] = "ok"
    version: str


class UploadResponse(BaseModel):
    """Result of streaming an uploaded file onto disk."""

    doc_id: str
    filename: str
    path: str
    size: int
    already_exists: bool
    job_id: str | None = None


class CreateJobRequest(BaseModel):
    """Request body for ``POST /api/v1/jobs``."""

    model_config = ConfigDict(extra="forbid")

    allow_wipe: bool = False


class RunReportResponse(BaseModel):
    """JSON representation of ``pipeline.RunReport``."""

    run_id: str
    started: datetime
    finished: datetime
    added: int
    modified: int
    unchanged: int
    moved: int
    deleted: int
    embedded: int
    upserted: int
    removed_vectors: int
    orphans_deleted: int
    backfilled: int
    stale_repaired: int
    errors: list[str]
    ok: bool

    @classmethod
    def from_report(cls, report: RunReport) -> Self:
        return cls(
            run_id=report.run_id,
            started=report.started,
            finished=report.finished,
            added=report.added,
            modified=report.modified,
            unchanged=report.unchanged,
            moved=report.moved,
            deleted=report.deleted,
            embedded=report.embedded,
            upserted=report.upserted,
            removed_vectors=report.removed_vectors,
            orphans_deleted=report.orphans_deleted,
            backfilled=report.backfilled,
            stale_repaired=report.stale_repaired,
            errors=list(report.errors),
            ok=report.ok,
        )


class JobResponse(BaseModel):
    """Public status snapshot for one ingestion job."""

    id: str
    state: JobState
    started: datetime | None = None
    finished: datetime | None = None
    error: str | None = None
    report: RunReportResponse | None = None

    @classmethod
    def from_job(cls, job: Job) -> Self:
        err = f"{type(job.error).__name__}: {job.error}" if job.error is not None else None
        rep = RunReportResponse.from_report(job.report) if job.report is not None else None
        return cls(
            id=job.id,
            state=job.state,
            started=job.started,
            finished=job.finished,
            error=err,
            report=rep,
        )


class DocumentSummary(BaseModel):
    """Summary of one indexed document from the manifest."""

    doc_id: str
    path: str
    content_hash: str
    status: str
    updated_at: str
    chunk_count: int
    parser_version: str
    chunker_version: str
    embed_model: str
    embed_dims: int


class ChunkResponse(BaseModel):
    """One stored chunk for ``GET /api/v1/docs/{doc_id}/chunks``."""

    chunk_id: str
    pos_key: str
    content_hash: str
    section: str
    text: str


class DocumentChunksResponse(BaseModel):
    """All chunks belonging to one document."""

    doc_id: str
    path: str
    chunks: list[ChunkResponse]


class PluginsResponse(BaseModel):
    """Registered plugin names grouped by pipeline stage."""

    plugins: dict[str, list[str]]
