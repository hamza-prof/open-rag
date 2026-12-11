"""FastAPI endpoints and async job manager for OpenRAG Evaluation Studio."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from fastapi.responses import PlainTextResponse
from pydantic import ValidationError

from open_rag.api.routes import AppRuntime
from open_rag.api.schemas import (
    EvalCaseUpdateRequest,
    EvalCompareRequest,
    EvalDatasetSummary,
    EvalDraftRequest,
    EvalJobResponse,
    EvalRunRequest,
    EvalValidateRequest,
)
from open_rag.cli import parse_all
from open_rag.eval import (
    DatasetError,
    DatasetValidationError,
    EvalCase,
    EvalDataset,
    EvalReport,
    EvalSweepConfig,
    compare_reports,
    draft_dataset,
    format_markdown_report,
    load_dataset,
    load_report_json,
    parse_eval_model_spec,
    run_eval,
    save_dataset,
    save_report_json,
    validate_dataset,
)
from open_rag.eval.dataset import compute_dataset_hash
from open_rag.eval.matching import corpus_doc_text
from open_rag.eval.types import CompareReport, to_json

__all__ = [
    "EvalJob",
    "EvalJobManager",
    "eval_datasets_dir",
    "eval_reports_dir",
    "list_eval_datasets",
    "list_eval_reports",
    "load_saved_report",
    "resolve_dataset_path",
    "router",
    "run_eval_compare",
    "run_eval_validate",
    "submit_eval_draft",
    "submit_eval_run",
    "update_dataset_case",
]

router = APIRouter()

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass
class EvalJob:
    """In-memory state for one async ``eval run`` or ``eval draft`` job."""

    id: str
    kind: Literal["run", "draft"]
    state: Literal["queued", "running", "succeeded", "failed"] = "queued"
    started: datetime | None = None
    finished: datetime | None = None
    dataset: str | None = None
    report_id: str | None = None
    output_dataset: str | None = None
    summary: str | None = None
    error: str | None = None

    def to_response(self) -> EvalJobResponse:
        return EvalJobResponse(
            id=self.id,
            kind=self.kind,
            state=self.state,
            started=self.started,
            finished=self.finished,
            dataset=self.dataset,
            report_id=self.report_id,
            output_dataset=self.output_dataset,
            summary=self.summary,
            error=self.error,
        )


class EvalJobManager:
    """In-process asyncio manager for long-running eval sweeps and LLM drafting jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, EvalJob] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def submit(
        self,
        kind: Literal["run", "draft"],
        coro_fn: Any,  # noqa: ANN401
        *,
        dataset: str | None = None,
        output_dataset: str | None = None,
    ) -> EvalJob:
        job_id = uuid.uuid4().hex[:12]
        job = EvalJob(
            id=job_id,
            kind=kind,
            state="queued",
            dataset=dataset,
            output_dataset=output_dataset,
        )
        self._jobs[job_id] = job

        async def _runner() -> None:
            job.state = "running"
            job.started = datetime.now(UTC)
            try:
                await coro_fn(job)
                job.state = "succeeded"
            except Exception as exc:
                job.state = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.finished = datetime.now(UTC)

        self._tasks[job_id] = asyncio.create_task(_runner())
        return job

    def get(self, job_id: str) -> EvalJob | None:
        return self._jobs.get(job_id)

    def list_jobs(self) -> list[EvalJob]:
        return list(reversed(list(self._jobs.values())))

    def has_active(self) -> bool:
        return any(j.state in ("queued", "running") for j in self._jobs.values())

    async def shutdown(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)


def _runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _eval_manager(rt: AppRuntime) -> EvalJobManager:
    mgr = getattr(rt, "eval_jobs", None)
    if isinstance(mgr, EvalJobManager):
        return mgr
    mgr = EvalJobManager()
    rt.eval_jobs = mgr
    return mgr


def _eval_root(rt: AppRuntime) -> Path:
    state_path = Path(rt.settings.state.path)
    return state_path.parent / "eval"


def eval_datasets_dir(rt: AppRuntime) -> Path:
    d = _eval_root(rt) / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def eval_reports_dir(rt: AppRuntime) -> Path:
    d = _eval_root(rt) / "reports"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_filename(name: str, *, suffix: str) -> str:
    cleaned = Path(name.replace("\\", "/")).name.strip()
    if not cleaned or cleaned in (".", "..") or not _SAFE_NAME_RE.match(cleaned):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"invalid filename {name!r}; use letters, digits, '.', '-', '_'",
        )
    if not cleaned.lower().endswith(suffix):
        cleaned = f"{cleaned}{suffix}"
    return cleaned


def resolve_dataset_path(rt: AppRuntime, dataset_ref: str) -> Path:
    """Resolve a dataset by saved name in the eval datasets dir (or explicit existing file path)."""
    ref = dataset_ref.strip()
    if not ref:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="dataset is required")
    ds_dir = eval_datasets_dir(rt)
    candidate = ds_dir / Path(ref.replace("\\", "/")).name
    if candidate.is_file():
        return candidate
    if not candidate.name.endswith(".jsonl"):
        alt = ds_dir / f"{candidate.name}.jsonl"
        if alt.is_file():
            return alt
    explicit = Path(ref)
    if explicit.is_file():
        return explicit
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"dataset {dataset_ref!r} not found",
    )


def _summarize_dataset(path: Path) -> EvalDatasetSummary:
    ds = load_dataset(path)
    reviewed = sum(1 for c in ds.cases if c.status == "reviewed")
    drafts = len(ds.cases) - reviewed
    return EvalDatasetSummary(
        name=path.name,
        path=str(path),
        total_cases=len(ds.cases),
        reviewed_cases=reviewed,
        draft_cases=drafts,
        dataset_hash=ds.dataset_hash,
        size_bytes=path.stat().st_size,
    )


def list_eval_datasets(rt: AppRuntime) -> list[EvalDatasetSummary]:
    ds_dir = eval_datasets_dir(rt)
    out: list[EvalDatasetSummary] = []
    for p in sorted(ds_dir.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            out.append(_summarize_dataset(p))
        except DatasetError:
            continue
    return out


def list_eval_reports(rt: AppRuntime) -> list[dict[str, Any]]:
    rep_dir = eval_reports_dir(rt)
    items: list[dict[str, Any]] = []
    for p in sorted(rep_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            rep = load_report_json(p)
        except Exception:
            continue
        top = rep.setups[0] if rep.setups else None
        items.append(
            {
                "report_id": rep.report_id,
                "created_at": rep.created_at,
                "num_cases": rep.num_cases,
                "num_setups": len(rep.setups),
                "top_setup": top.setup_id if top else None,
                "top_ndcg": top.budget_metrics["ndcg"].mean
                if top and "ndcg" in top.budget_metrics
                else None,
                "top_mrr": top.budget_metrics["mrr"].mean
                if top and "mrr" in top.budget_metrics
                else None,
                "top_hit_rate": top.budget_metrics["hit_rate"].mean
                if top and "hit_rate" in top.budget_metrics
                else None,
                "errors": rep.errors,
            }
        )
    return items


def load_saved_report(rt: AppRuntime, report_id: str) -> EvalReport:
    safe = _safe_filename(report_id, suffix=".json")
    path = eval_reports_dir(rt) / safe
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"eval report {report_id!r} not found",
        )
    try:
        return load_report_json(path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"corrupt eval report {report_id!r}: {exc}",
        ) from exc


async def run_eval_validate(rt: AppRuntime, req: EvalValidateRequest) -> dict[str, Any]:
    path = resolve_dataset_path(rt, req.dataset)
    try:
        dataset = load_dataset(path)
    except DatasetError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    parsed, parse_errors = await parse_all(rt.settings, rt.registry, req.path)
    doc_texts = {doc.source: corpus_doc_text(doc) for doc in parsed}
    report = validate_dataset(dataset, doc_texts)
    return {
        "dataset": path.name,
        "ok": report.ok,
        "checked_cases": report.checked_cases,
        "valid_cases": report.valid_cases,
        "parse_errors": parse_errors,
        "issues": [asdict(i) for i in report.issues],
    }


def update_dataset_case(
    rt: AppRuntime,
    dataset_name: str,
    case_id: str,
    patch: EvalCaseUpdateRequest,
) -> EvalDataset:
    path = resolve_dataset_path(rt, dataset_name)
    try:
        ds = load_dataset(path)
    except DatasetError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    updated_cases: list[EvalCase] = []
    found = False
    for case in ds.cases:
        if case.id == case_id:
            found = True
            updated_cases.append(
                EvalCase(
                    id=case.id,
                    query=patch.query.strip()
                    if patch.query and patch.query.strip()
                    else case.query,
                    query_class=(
                        patch.query_class.strip()
                        if patch.query_class and patch.query_class.strip()
                        else case.query_class
                    ),
                    evidence=case.evidence,
                    status=patch.status if patch.status is not None else case.status,
                    notes=case.notes,
                )
            )
        else:
            updated_cases.append(case)
    if not found:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"case {case_id!r} not found in {path.name}",
        )

    new_ds = EvalDataset(
        cases=updated_cases,
        dataset_hash=compute_dataset_hash(updated_cases),
        version=ds.version,
    )
    save_dataset(new_ds, path)
    return new_ds


def submit_eval_draft(rt: AppRuntime, req: EvalDraftRequest) -> EvalJobResponse:
    out_name = _safe_filename(req.out_name, suffix=".jsonl")
    out_path = eval_datasets_dir(rt) / out_name
    provider = req.provider or ("openai" if os.environ.get("OPENAI_API_KEY") else "ollama")
    if provider not in rt.registry.names("generator"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"unknown generator {provider!r}; "
                f"available: {sorted(rt.registry.names('generator'))}"
            ),
        )
    gen_cfg: dict[str, Any] = {"type": provider}
    if req.model:
        gen_cfg["model"] = req.model
    try:
        generator = rt.registry.build("generator", provider, gen_cfg)
    except (KeyError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    settings_snap = rt.settings
    registry_ref = rt.registry

    async def _work(job: EvalJob) -> None:
        parsed, _ = await parse_all(settings_snap, registry_ref, req.path)
        if not parsed:
            raise ValueError("no documents could be parsed — nothing to draft")
        ds = await draft_dataset(
            parsed,
            generator,
            num_questions_per_doc=req.num_questions,
            max_docs=req.max_docs,
        )
        save_dataset(ds, out_path)
        job.output_dataset = out_name
        job.summary = f"Drafted {len(ds.cases)} question(s) into {out_name}"

    job = _eval_manager(rt).submit("draft", _work, output_dataset=out_name)
    return job.to_response()


def submit_eval_run(rt: AppRuntime, req: EvalRunRequest) -> EvalJobResponse:
    ds_path = resolve_dataset_path(rt, req.dataset)
    for ch in req.chunkers:
        if ch not in rt.registry.names("chunker"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"unknown chunker {ch!r}; available: {sorted(rt.registry.names('chunker'))}",
            )
    for m in req.models:
        try:
            parse_eval_model_spec(m)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    cache_path = str(_eval_root(rt) / "eval_cache.db") if req.use_cache else None
    try:
        sweep = EvalSweepConfig(
            dataset=str(ds_path),
            path=req.path,
            chunkers=req.chunkers,
            chunk_sizes=req.chunk_sizes,
            overlaps=req.overlaps,
            models=req.models,
            token_budget=req.token_budget,
            k_values=req.k_values,
            hit_threshold=req.hit_threshold,
            bootstrap_samples=req.bootstrap_samples,
            cache_path=cache_path,
            include_drafts=req.include_drafts,
            skip_invalid=req.skip_invalid,
            live=req.live,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    settings_snap = rt.settings
    registry_ref = rt.registry
    rep_dir = eval_reports_dir(rt)

    async def _work(job: EvalJob) -> None:
        try:
            report = await run_eval(settings_snap, registry_ref, sweep=sweep)
        except (DatasetError, DatasetValidationError) as exc:
            raise ValueError(str(exc)) from exc
        save_report_json(report, rep_dir / f"{report.report_id}.json")
        job.report_id = report.report_id
        top = report.setups[0] if report.setups else None
        if top is not None and "ndcg" in top.budget_metrics:
            job.summary = (
                f"{len(report.setups)} setup(s) · {report.num_cases} cases · "
                f"top {top.setup_id} (nDCG {top.budget_metrics['ndcg'].mean:.3f})"
            )
        else:
            job.summary = f"{len(report.setups)} setup(s) · {report.num_cases} cases"

    job = _eval_manager(rt).submit("run", _work, dataset=ds_path.name)
    return job.to_response()


def run_eval_compare(rt: AppRuntime, req: EvalCompareRequest) -> CompareReport:
    rep_a = load_saved_report(rt, req.report_a)
    rep_b = load_saved_report(rt, req.report_b)
    try:
        return compare_reports(rep_a, rep_b, setup_a=req.setup_a, setup_b=req.setup_b)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# HTTP Endpoints
# ---------------------------------------------------------------------------


@router.get("/api/v1/eval/datasets", response_model=list[EvalDatasetSummary])
async def api_list_datasets(request: Request) -> list[EvalDatasetSummary]:
    return list_eval_datasets(_runtime(request))


@router.post(
    "/api/v1/eval/datasets/upload",
    response_model=EvalDatasetSummary,
    status_code=status.HTTP_201_CREATED,
)
async def api_upload_dataset(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008
) -> EvalDatasetSummary:
    rt = _runtime(request)
    safe_name = _safe_filename(file.filename or "golden.jsonl", suffix=".jsonl")
    raw = await file.read(rt.settings.api.max_upload_bytes + 1)
    await file.close()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="dataset file is empty")
    if len(raw) > rt.settings.api.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="dataset exceeds max_upload_bytes",
        )
    target = eval_datasets_dir(rt) / safe_name
    tmp = target.with_suffix(".jsonl.tmp")
    tmp.write_bytes(raw)
    try:
        load_dataset(tmp)
    except DatasetError as exc:
        tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    os.replace(tmp, target)
    return _summarize_dataset(target)


@router.get("/api/v1/eval/datasets/{name}")
async def api_get_dataset(request: Request, name: str) -> dict[str, Any]:
    path = resolve_dataset_path(_runtime(request), name)
    ds = load_dataset(path)
    return json.loads(to_json(ds, EvalDataset))  # type: ignore[no-any-return]


@router.patch("/api/v1/eval/datasets/{name}/cases/{case_id}")
async def api_update_case(
    request: Request,
    name: str,
    case_id: str,
    body: EvalCaseUpdateRequest,
) -> dict[str, Any]:
    ds = update_dataset_case(_runtime(request), name, case_id, body)
    return json.loads(to_json(ds, EvalDataset))  # type: ignore[no-any-return]


@router.post("/api/v1/eval/validate")
async def api_validate_dataset(request: Request, body: EvalValidateRequest) -> dict[str, Any]:
    return await run_eval_validate(_runtime(request), body)


@router.post(
    "/api/v1/eval/draft",
    response_model=EvalJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def api_draft_dataset(request: Request, body: EvalDraftRequest) -> EvalJobResponse:
    return submit_eval_draft(_runtime(request), body)


@router.post(
    "/api/v1/eval/runs",
    response_model=EvalJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def api_start_eval_run(request: Request, body: EvalRunRequest) -> EvalJobResponse:
    return submit_eval_run(_runtime(request), body)


@router.get("/api/v1/eval/runs", response_model=list[EvalJobResponse])
async def api_list_eval_runs(request: Request) -> list[EvalJobResponse]:
    return [j.to_response() for j in _eval_manager(_runtime(request)).list_jobs()]


@router.get("/api/v1/eval/runs/{job_id}", response_model=EvalJobResponse)
async def api_get_eval_run(request: Request, job_id: str) -> EvalJobResponse:
    job = _eval_manager(_runtime(request)).get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"eval job {job_id!r} not found"
        )
    return job.to_response()


@router.get("/api/v1/eval/reports")
async def api_list_eval_reports(request: Request) -> list[dict[str, Any]]:
    return list_eval_reports(_runtime(request))


@router.get("/api/v1/eval/reports/{report_id}")
async def api_get_eval_report(request: Request, report_id: str) -> dict[str, Any]:
    rep = load_saved_report(_runtime(request), report_id)
    return json.loads(to_json(rep, EvalReport))  # type: ignore[no-any-return]


@router.get("/api/v1/eval/reports/{report_id}/export")
async def api_export_eval_report(
    request: Request,
    report_id: str,
    format: Literal["json", "markdown"] = "markdown",
) -> PlainTextResponse:
    rep = load_saved_report(_runtime(request), report_id)
    if format == "json":
        return PlainTextResponse(
            to_json(rep, EvalReport),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{rep.report_id}.json"'},
        )
    return PlainTextResponse(
        format_markdown_report(rep),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{rep.report_id}.md"'},
    )


@router.post("/api/v1/eval/compare")
async def api_compare_reports(request: Request, body: EvalCompareRequest) -> dict[str, Any]:
    cmp = run_eval_compare(_runtime(request), body)
    return json.loads(to_json(cmp, CompareReport))  # type: ignore[no-any-return]
