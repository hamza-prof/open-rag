"""Pydantic request and response schemas for the M12 FastAPI surface."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from open_rag.indexing.incremental import JanitorReport
from open_rag.pipeline.jobs import Job, JobState
from open_rag.pipeline.pipeline import RunReport

__all__ = [
    "ChunkResponse",
    "CleanResponse",
    "CreateJobRequest",
    "DocumentChunksResponse",
    "DocumentSummary",
    "EvalCaseUpdateRequest",
    "EvalCompareRequest",
    "EvalDatasetSummary",
    "EvalDraftRequest",
    "EvalJobResponse",
    "EvalRunRequest",
    "EvalValidateRequest",
    "HealthResponse",
    "JobResponse",
    "PlaygroundChunkPreview",
    "PlaygroundChunkRequest",
    "PlaygroundChunkResponse",
    "PlaygroundChunkSetupResult",
    "PlaygroundHit",
    "PlaygroundModelRanking",
    "PlaygroundQueryRequest",
    "PlaygroundQueryResponse",
    "PlaygroundRankedPassage",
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


class CleanResponse(BaseModel):
    """JSON representation of ``JanitorReport`` returned by ``POST /api/v1/clean``."""

    orphans_deleted: int
    backfilled_docs: int
    backfilled_vectors: int
    stale_repaired: int
    errors: list[str]
    ok: bool

    @classmethod
    def from_report(cls, report: JanitorReport) -> Self:
        return cls(
            orphans_deleted=report.orphans_deleted,
            backfilled_docs=report.backfilled_docs,
            backfilled_vectors=report.backfilled_vectors,
            stale_repaired=report.stale_repaired,
            errors=list(report.errors),
            ok=not report.errors,
        )


# ---------------------------------------------------------------------------
# Playground schemas
# ---------------------------------------------------------------------------


class PlaygroundQueryRequest(BaseModel):
    """Request body for ``POST /api/v1/playground/query``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    token_budget: int | None = Field(default=None, gt=0)
    filter: dict[str, Any] | None = None


class PlaygroundHit(BaseModel):
    """One ranked chunk returned by the live retrieval playground."""

    rank: int
    chunk_id: str
    doc_id: str
    source: str
    section: str | None = None
    text: str
    score: float
    token_count: int
    payload: dict[str, Any] = Field(default_factory=dict)


class PlaygroundQueryResponse(BaseModel):
    """Response from ``POST /api/v1/playground/query``."""

    query: str
    embed_model: str
    store_type: str
    collection: str
    elapsed_ms: float
    total_tokens: int
    token_budget: int | None = None
    hits: list[PlaygroundHit]


class PlaygroundChunkRequest(BaseModel):
    """Request body for ``POST /api/v1/playground/chunk`` (in-memory dry-run)."""

    model_config = ConfigDict(extra="forbid")

    input_mode: Literal["text", "doc", "source"] = "text"
    text: str | None = None
    text_format: Literal["markdown", "txt", "html"] = "markdown"
    doc_id: str | None = None
    source_path: str | None = None
    chunkers: list[str] = Field(default_factory=list)
    chunk_sizes: list[int] = Field(default_factory=list)
    overlap: int | None = Field(default=None, ge=0)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    query: str | None = None
    models: list[str] = Field(default_factory=list)
    top_k: int = Field(default=3, ge=1, le=20)
    max_preview_chunks: int = Field(default=40, ge=1, le=200)


class PlaygroundChunkPreview(BaseModel):
    """Visual chunk card preview emitted by the chunking sandbox."""

    index: int
    chunk_id: str
    source: str
    section: str | None = None
    token_count: int
    char_count: int
    text: str
    has_table: bool = False
    has_code: bool = False


class PlaygroundRankedPassage(BaseModel):
    """One in-memory query hit inside a dry-run setup."""

    rank: int
    score: float
    chunk_id: str
    source: str
    section: str | None = None
    token_count: int
    text: str


class PlaygroundModelRanking(BaseModel):
    """Ranked dry-run passages for one embedding model."""

    model_version: str
    elapsed_ms: float
    passages: list[PlaygroundRankedPassage] = Field(default_factory=list)
    error: str | None = None


class PlaygroundChunkSetupResult(BaseModel):
    """Chunk stats, previews, and optional query ranking for one chunker setup."""

    label: str
    chunker: str
    chunk_size: int
    overlap: int | None = None
    num_chunks: int = 0
    avg_tokens: float = 0.0
    min_tokens: int = 0
    max_tokens: int = 0
    chunks: list[PlaygroundChunkPreview] = Field(default_factory=list)
    truncated_chunks: int = 0
    rankings: list[PlaygroundModelRanking] = Field(default_factory=list)
    error: str | None = None


class PlaygroundChunkResponse(BaseModel):
    """Response from ``POST /api/v1/playground/chunk``."""

    parsed_docs: int
    parse_errors: list[str] = Field(default_factory=list)
    setups: list[PlaygroundChunkSetupResult] = Field(default_factory=list)
    elapsed_ms: float


# ---------------------------------------------------------------------------
# Evaluation Studio schemas
# ---------------------------------------------------------------------------


class EvalDatasetSummary(BaseModel):
    """Metadata summary of one saved golden JSONL dataset."""

    name: str
    path: str
    total_cases: int
    reviewed_cases: int
    draft_cases: int
    dataset_hash: str
    size_bytes: int


class EvalValidateRequest(BaseModel):
    """Request body for ``POST /api/v1/eval/validate``."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(min_length=1)
    path: str | None = None


class EvalDraftRequest(BaseModel):
    """Request body for ``POST /api/v1/eval/draft``."""

    model_config = ConfigDict(extra="forbid")

    out_name: str = Field(default="drafted.jsonl", min_length=1)
    path: str | None = None
    provider: str | None = None
    model: str | None = None
    num_questions: int = Field(default=2, ge=1, le=20)
    max_docs: int | None = Field(default=None, ge=1)


class EvalCaseUpdateRequest(BaseModel):
    """Request body for updating a single golden dataset case in the UI."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["draft", "reviewed"] | None = None
    query: str | None = None
    query_class: str | None = None


class EvalRunRequest(BaseModel):
    """Request body for ``POST /api/v1/eval/runs``."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(min_length=1)
    path: str | None = None
    chunkers: list[str] = Field(default_factory=list)
    chunk_sizes: list[int] = Field(default_factory=list)
    overlaps: list[int | None] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    token_budget: int = Field(default=2048, gt=0)
    k_values: list[int] = Field(default_factory=lambda: [5])
    hit_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    bootstrap_samples: int = Field(default=500, ge=0, le=5000)
    use_cache: bool = True
    include_drafts: bool = False
    skip_invalid: bool = False
    live: bool = False


class EvalJobResponse(BaseModel):
    """Status snapshot for an asynchronous eval draft or eval run job."""

    id: str
    kind: Literal["run", "draft"]
    state: Literal["queued", "running", "succeeded", "failed"]
    started: datetime | None = None
    finished: datetime | None = None
    dataset: str | None = None
    report_id: str | None = None
    output_dataset: str | None = None
    summary: str | None = None
    error: str | None = None


class EvalCompareRequest(BaseModel):
    """Request body for ``POST /api/v1/eval/compare``."""

    model_config = ConfigDict(extra="forbid")

    report_a: str = Field(min_length=1)
    report_b: str = Field(min_length=1)
    setup_a: str | None = None
    setup_b: str | None = None
