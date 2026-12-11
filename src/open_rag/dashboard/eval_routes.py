"""HTMX + Jinja2 web dashboard routes for OpenRAG Evaluation Studio."""

from __future__ import annotations

import os
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import HTMLResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from open_rag.api.eval_routes import (
    _eval_manager,
    _safe_filename,
    eval_datasets_dir,
    list_eval_datasets,
    list_eval_reports,
    load_saved_report,
    resolve_dataset_path,
    run_eval_compare,
    run_eval_validate,
    submit_eval_draft,
    submit_eval_run,
    update_dataset_case,
)
from open_rag.api.routes import AppRuntime
from open_rag.api.schemas import (
    EvalCaseUpdateRequest,
    EvalCompareRequest,
    EvalDraftRequest,
    EvalRunRequest,
    EvalValidateRequest,
)
from open_rag.dashboard.routes import _base_context, _render
from open_rag.eval import DatasetError, EvalReport, load_dataset
from open_rag.eval.types import CompareReport

__all__ = ["router"]

router = APIRouter(include_in_schema=False)


def _runtime(request: Request) -> AppRuntime:
    return request.app.state.runtime  # type: ignore[no-any-return]


def _eval_context(
    request: Request,
    rt: AppRuntime,
    *,
    tab: str = "datasets",
    selected_dataset: str | None = None,
    validation_result: dict[str, Any] | None = None,
    selected_report: EvalReport | None = None,
    compare_result: CompareReport | None = None,
    compare_form: dict[str, str] | None = None,
    info_message: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    datasets = list_eval_datasets(rt)
    reports = list_eval_reports(rt)
    mgr = _eval_manager(rt)
    eval_jobs = [j.to_response() for j in mgr.list_jobs()]

    active_ds_name = selected_dataset or (datasets[0].name if datasets else None)
    active_ds_cases: list[Any] = []
    if active_ds_name:
        try:
            ds_obj = load_dataset(resolve_dataset_path(rt, active_ds_name))
            active_ds_cases = ds_obj.cases
        except (HTTPException, DatasetError):
            active_ds_name = None

    p = rt.settings.pipeline
    available_chunkers = sorted(
        name for name in rt.registry.names("chunker") if name != "fake" or p.chunker.type == "fake"
    )
    available_generators = sorted(name for name in rt.registry.names("generator") if name != "fake")
    default_size = int(
        getattr(p.chunker, "chunk_size", None) or getattr(p.chunker, "max_chunk_size", None) or 512
    )

    if selected_report is None and reports and tab == "reports":
        try:
            selected_report = load_saved_report(rt, str(reports[0]["report_id"]))
        except HTTPException:
            selected_report = None

    ctx = _base_context(request, "eval")
    ctx.update(
        {
            "active_tab": tab if tab in ("datasets", "run", "reports") else "datasets",
            "datasets": datasets,
            "selected_dataset": active_ds_name,
            "dataset_cases": active_ds_cases,
            "validation_result": validation_result,
            "available_chunkers": available_chunkers,
            "available_generators": available_generators,
            "default_chunker": p.chunker.type,
            "default_chunk_size": default_size,
            "eval_jobs": eval_jobs,
            "has_active_eval_jobs": mgr.has_active(),
            "reports": reports,
            "selected_report": selected_report,
            "compare_result": compare_result,
            "compare_form": compare_form
            or {"report_a": "", "report_b": "", "setup_a": "", "setup_b": ""},
            "info_message": info_message,
            "error_message": error_message,
        }
    )
    return ctx


@router.get("/eval", response_class=HTMLResponse)
async def eval_page(
    request: Request,
    tab: str = "datasets",
    dataset: str | None = None,
    report_id: str | None = None,
) -> HTMLResponse:
    rt = _runtime(request)
    rep: EvalReport | None = None
    err: str | None = None
    if report_id:
        try:
            rep = load_saved_report(rt, report_id)
            tab = "reports"
        except HTTPException as exc:
            err = str(exc.detail)
    ctx = _eval_context(
        request,
        rt,
        tab=tab,
        selected_dataset=dataset,
        selected_report=rep,
        error_message=err,
    )
    partial = None
    if tab == "run":
        partial = "partials/eval_runs.html"
    elif tab == "datasets" and request.headers.get("HX-Target") == "eval-datasets-panel":
        partial = "partials/eval_datasets.html"
    return _render(request, "eval.html", partial, ctx)


@router.post("/eval/datasets/upload", response_class=HTMLResponse)
async def eval_upload_dataset(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()
    uploaded = form.get("file")
    if not isinstance(uploaded, StarletteUploadFile) or not (uploaded.filename or "").strip():
        ctx = _eval_context(
            request, rt, tab="datasets", error_message="Select a .jsonl golden dataset file."
        )
        return _render(
            request,
            "eval.html",
            "partials/eval_datasets.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    try:
        safe_name = _safe_filename(uploaded.filename or "golden.jsonl", suffix=".jsonl")
        raw = await uploaded.read(rt.settings.api.max_upload_bytes + 1)
        await uploaded.close()
        if not raw:
            raise ValueError("Uploaded dataset file is empty.")
        target = eval_datasets_dir(rt) / safe_name
        tmp = target.with_suffix(".jsonl.tmp")
        tmp.write_bytes(raw)
        try:
            ds = load_dataset(tmp)
        except DatasetError:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, target)
    except (HTTPException, DatasetError, ValueError) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        ctx = _eval_context(request, rt, tab="datasets", error_message=str(detail))
        return _render(
            request,
            "eval.html",
            "partials/eval_datasets.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    ctx = _eval_context(
        request,
        rt,
        tab="datasets",
        selected_dataset=safe_name,
        info_message=f"Uploaded {safe_name} ({len(ds.cases)} cases).",
    )
    return _render(request, "eval.html", "partials/eval_datasets.html", ctx)


@router.post("/eval/validate", response_class=HTMLResponse)
async def eval_validate_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()
    ds_name = str(form.get("dataset") or "").strip()
    path_override = str(form.get("path") or "").strip() or None
    try:
        res = await run_eval_validate(rt, EvalValidateRequest(dataset=ds_name, path=path_override))
    except HTTPException as exc:
        ctx = _eval_context(
            request,
            rt,
            tab="datasets",
            selected_dataset=ds_name or None,
            error_message=str(exc.detail),
        )
        return _render(
            request,
            "eval.html",
            "partials/eval_datasets.html",
            ctx,
            status_code=exc.status_code,
        )
    ctx = _eval_context(
        request,
        rt,
        tab="datasets",
        selected_dataset=ds_name,
        validation_result=res,
    )
    return _render(request, "eval.html", "partials/eval_datasets.html", ctx)


@router.post("/eval/datasets/{dataset_name}/cases/{case_id}/status", response_class=HTMLResponse)
async def eval_toggle_case_status(
    request: Request,
    dataset_name: str,
    case_id: str,
) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()
    next_status_raw = str(form.get("status") or "reviewed").strip()
    next_status: Literal["draft", "reviewed"] = (
        "draft" if next_status_raw == "draft" else "reviewed"
    )
    try:
        update_dataset_case(rt, dataset_name, case_id, EvalCaseUpdateRequest(status=next_status))
    except HTTPException as exc:
        ctx = _eval_context(
            request,
            rt,
            tab="datasets",
            selected_dataset=dataset_name,
            error_message=str(exc.detail),
        )
        return _render(
            request,
            "eval.html",
            "partials/eval_datasets.html",
            ctx,
            status_code=exc.status_code,
        )
    ctx = _eval_context(
        request,
        rt,
        tab="datasets",
        selected_dataset=dataset_name,
        info_message=f"Marked case {case_id} as {next_status}.",
    )
    return _render(request, "eval.html", "partials/eval_datasets.html", ctx)


@router.post("/eval/draft", response_class=HTMLResponse)
async def eval_draft_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()
    out_name = str(form.get("out_name") or "drafted.jsonl").strip()
    provider = str(form.get("provider") or "").strip() or None
    model = str(form.get("model") or "").strip() or None
    path_override = str(form.get("path") or "").strip() or None
    num_q_raw = str(form.get("num_questions") or "2").strip()
    max_docs_raw = str(form.get("max_docs") or "").strip()
    try:
        req = EvalDraftRequest(
            out_name=out_name,
            provider=provider,
            model=model,
            path=path_override,
            num_questions=int(num_q_raw),
            max_docs=int(max_docs_raw) if max_docs_raw else None,
        )
        job = submit_eval_draft(rt, req)
    except (HTTPException, ValueError) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        ctx = _eval_context(request, rt, tab="datasets", error_message=str(detail))
        return _render(
            request,
            "eval.html",
            "partials/eval_datasets.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    ctx = _eval_context(
        request,
        rt,
        tab="run",
        info_message=f"Started LLM question drafting job {job.id} -> {job.output_dataset}.",
    )
    return _render(request, "eval.html", "partials/eval_runs.html", ctx)


@router.post("/eval/run", response_class=HTMLResponse)
async def eval_run_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()

    def _s(key: str, default: str = "") -> str:
        v = form.get(key)
        return v.strip() if isinstance(v, str) else default

    def _b(key: str) -> bool:
        return _s(key).lower() in ("true", "1", "on", "yes")

    ds_name = _s("dataset")
    chunkers = [str(v).strip() for v in form.getlist("chunkers") if str(v).strip()]
    sizes_raw = _s("chunk_sizes")
    overlaps_raw = _s("overlaps")
    models_raw = _s("models")
    k_raw = _s("k_values", "5")
    budget_raw = _s("token_budget", "2048")
    hit_raw = _s("hit_threshold", "0.5")
    boot_raw = _s("bootstrap_samples", "500")
    path_override = _s("path") or None

    try:
        sizes = [int(x.strip()) for x in sizes_raw.split(",") if x.strip()]
        overlaps: list[int | None] = [int(x.strip()) for x in overlaps_raw.split(",") if x.strip()]
        k_vals = [int(x.strip()) for x in k_raw.split(",") if x.strip()] or [5]
        models = [m.strip() for m in models_raw.split(",") if m.strip()]
        req = EvalRunRequest(
            dataset=ds_name,
            path=path_override,
            chunkers=chunkers,
            chunk_sizes=sizes,
            overlaps=overlaps,
            models=models,
            token_budget=int(budget_raw),
            k_values=k_vals,
            hit_threshold=float(hit_raw),
            bootstrap_samples=int(boot_raw),
            use_cache=_b("use_cache"),
            include_drafts=_b("include_drafts"),
            skip_invalid=_b("skip_invalid"),
            live=_b("live"),
        )
        job = submit_eval_run(rt, req)
    except (HTTPException, ValueError) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        ctx = _eval_context(request, rt, tab="run", error_message=str(detail))
        return _render(
            request,
            "eval.html",
            "partials/eval_runs.html",
            ctx,
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    ctx = _eval_context(
        request,
        rt,
        tab="run",
        info_message=f"Started evaluation run {job.id} on {ds_name}.",
    )
    return _render(request, "eval.html", "partials/eval_runs.html", ctx)


@router.get("/eval/reports/{report_id}", response_class=HTMLResponse)
async def eval_report_detail(request: Request, report_id: str) -> HTMLResponse:
    rt = _runtime(request)
    try:
        rep = load_saved_report(rt, report_id)
    except HTTPException as exc:
        ctx = _eval_context(request, rt, tab="reports", error_message=str(exc.detail))
        return _render(
            request,
            "eval.html",
            "partials/eval_report_detail.html",
            ctx,
            status_code=exc.status_code,
        )
    ctx = _eval_context(request, rt, tab="reports", selected_report=rep)
    return _render(request, "eval.html", "partials/eval_report_detail.html", ctx)


@router.post("/eval/compare", response_class=HTMLResponse)
async def eval_compare_action(request: Request) -> HTMLResponse:
    rt = _runtime(request)
    form = await request.form()
    report_a = str(form.get("report_a") or "").strip()
    report_b = str(form.get("report_b") or "").strip()
    setup_a = str(form.get("setup_a") or "").strip() or None
    setup_b = str(form.get("setup_b") or "").strip() or None
    cform = {
        "report_a": report_a,
        "report_b": report_b,
        "setup_a": setup_a or "",
        "setup_b": setup_b or "",
    }
    try:
        cmp = run_eval_compare(
            rt,
            EvalCompareRequest(
                report_a=report_a,
                report_b=report_b,
                setup_a=setup_a,
                setup_b=setup_b,
            ),
        )
    except HTTPException as exc:
        ctx = _eval_context(
            request,
            rt,
            tab="reports",
            compare_form=cform,
            error_message=str(exc.detail),
        )
        return _render(
            request,
            "eval.html",
            "partials/eval_compare_result.html",
            ctx,
            status_code=exc.status_code,
        )
    ctx = _eval_context(
        request,
        rt,
        tab="reports",
        compare_result=cmp,
        compare_form=cform,
    )
    return _render(request, "eval.html", "partials/eval_compare_result.html", ctx)
