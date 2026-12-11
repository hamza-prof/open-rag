"""``openrag`` command-line interface.

Commands (all read ``--config``, default ``config.yaml``):

- ``ingest``   — one incremental sync of the configured folder into the vector store, run as a
                 job with live progress on stderr (``--quiet`` hides it; the summary stays on
                 stdout). Unchanged documents cost nothing; ``--force`` allows a sync that would
                 delete most or all of the index (an empty folder, a wrong path).
- ``status``   — what the state database says is indexed. Never creates the database.
- ``clean``    — the janitor on its own: removes orphan vectors, rebuilds missing ones, rolls
                 back crashed runs.
- ``dry-run``  — try chunkers / chunk sizes / embedding models on your documents without
                 touching the state database or the vector store. With ``--query`` it embeds
                 everything in memory and shows which setup finds the best passages.

Exit codes: 0 ok · 1 the run failed or some documents failed · 2 bad usage or config ·
130 interrupted (Ctrl+C; safe — the next ``ingest`` finishes what was started).

``main(argv, registry=...)`` takes the plugin registry as a parameter so tests can swap the
embedder / store for in-memory doubles; the console script uses the default registry.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from open_rag.config.settings import Settings, load_settings
from open_rag.core import Chunk, ParsedDocument
from open_rag.embedders._errors import EmbeddingDimensionError
from open_rag.eval import (
    DatasetError,
    DatasetValidationError,
    EvalSweepConfig,
    compare_reports,
    draft_dataset,
    format_compare_terminal,
    format_markdown_report,
    format_terminal_report,
    load_dataset,
    load_eval_config,
    load_report_json,
    parse_eval_model_spec,
    run_eval,
    save_dataset,
    save_report_json,
    validate_dataset,
)
from open_rag.eval.matching import corpus_doc_text
from open_rag.indexing._errors import CollectionLockedError, LargeDeletionRefusedError
from open_rag.indexing.events import (
    DocDeleted,
    DocFailed,
    DocFinished,
    DocStarted,
    Event,
    JanitorFinished,
    PlanReady,
    StageFinished,
)
from open_rag.indexing.incremental import JanitorReport
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.parser import Parser
from open_rag.interfaces.source import DocumentSource
from open_rag.observability.logfire import LogfireRecorder
from open_rag.pipeline import (
    AsyncioJobRunner,
    Pipeline,
    RunReport,
    build_source_and_parser,
    collection_name,
)
from open_rag.registry.registry import PluginRegistry, default_registry

__all__ = [
    "ChunkStats",
    "ProgressPrinter",
    "chunk_stats",
    "chunker_config",
    "cosine",
    "main",
    "parse_all",
    "parse_model_spec",
]

_KINDS = (
    "source",
    "parser",
    "metadata",
    "chunker",
    "embedder",
    "store",
    "generator",
    "evaluator",
)


class _UsageError(Exception):
    """Bad command-line input or config — exit code 2."""


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


# ---------------------------------------------------------------------------
# building the stages from config
# ---------------------------------------------------------------------------


@contextmanager
def _config_errors(kind: str = "") -> Iterator[None]:
    """Registry / plugin-config failures are usage errors (exit 2), never tracebacks."""
    try:
        yield
    except KeyError as exc:
        raise _UsageError(f"config: {exc.args[0] if exc.args else exc}") from exc
    except ValidationError as exc:
        raise _UsageError(f"invalid config{' for ' + kind if kind else ''}: {exc}") from exc


def _build(registry: PluginRegistry, kind: str, cfg: dict[str, Any]) -> Any:  # noqa: ANN401
    with _config_errors(f"{kind} {cfg['type']!r}"):
        return registry.build(kind, cfg["type"], cfg)


def _source_and_parser(
    settings: Settings, registry: PluginRegistry, path: str | None = None
) -> tuple[DocumentSource, Parser]:
    with _config_errors():
        return build_source_and_parser(settings, registry, path)


def _collection(settings: Settings) -> str:
    return collection_name(settings)


def _pipeline(settings: Settings, registry: PluginRegistry, state: SQLiteStateStore) -> Pipeline:
    with _config_errors():
        return Pipeline.from_settings(settings, registry, state)


def _open_state(settings: Settings) -> SQLiteStateStore:
    path = Path(settings.state.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return SQLiteStateStore(path)


# ---------------------------------------------------------------------------
# live progress
# ---------------------------------------------------------------------------


def _one_line(text: str) -> str:
    return " ".join(text.splitlines())


class ProgressPrinter:
    """Progress subscriber: one plain line per event on stderr (no ANSI — safe to pipe).
    Stage timings are buffered per document and printed with its result line."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream  # None = whatever sys.stderr is at write time
        self._stages: dict[str, list[StageFinished]] = {}

    def _print(self, line: str) -> None:
        print(line, file=self._stream if self._stream is not None else sys.stderr, flush=True)

    def __call__(self, event: Event) -> None:
        if isinstance(event, PlanReady):
            parts = [
                (event.added, "added"),
                (event.modified, "modified"),
                (event.moved, "moved"),
                (event.retried, "retried"),
                (event.unchanged, "unchanged"),
                (event.deleted, "deleted"),
            ]
            text = " · ".join(f"{n} {label}" for n, label in parts if n)
            self._print(f"plan: {text or 'nothing to do'}")
        elif isinstance(event, DocStarted):
            self._print(f"→ [{event.index}/{event.total}] {_one_line(event.path)}")
        elif isinstance(event, StageFinished):
            self._stages.setdefault(event.path, []).append(event)
        elif isinstance(event, DocFinished):
            stages = " · ".join(
                f"{s.stage} {s.seconds:.1f}s"
                + (f" ({s.count})" if s.stage in ("chunk", "embed") and s.count else "")
                for s in self._stages.pop(event.path, [])
            )
            self._print(f"  ✓ {event.outcome:<9} {stages}   {event.seconds:.1f}s")
        elif isinstance(event, DocFailed):
            self._stages.pop(event.path, None)
            self._print(f"  ✗ failed at {event.stage}: {_one_line(event.error)}")
        elif isinstance(event, DocDeleted):
            self._print(f"  ✗ {'deleted':<9} {_one_line(event.path)} ({event.vectors} vectors)")
        elif isinstance(event, JanitorFinished):
            parts = [
                (event.orphans_deleted, "orphans deleted"),
                (event.backfilled, "backfilled"),
                (event.stale_repaired, "stale repaired"),
            ]
            self._print("janitor: " + " · ".join(f"{n} {label}" for n, label in parts if n))


# ---------------------------------------------------------------------------
# ingest / status / clean
# ---------------------------------------------------------------------------


async def _ingest(
    settings: Settings, registry: PluginRegistry, force: bool, quiet: bool = False
) -> int:
    with _open_state(settings) as state:
        pipeline = _pipeline(settings, registry, state)
        runner = AsyncioJobRunner()
        runner.subscribe(LogfireRecorder())
        if not quiet:
            runner.subscribe(ProgressPrinter())
        job = runner.submit(pipeline, allow_wipe=force)
        try:
            job = await runner.wait(job.id)
        except asyncio.CancelledError:  # Ctrl-C: stop the job too, then exit 130 upstream
            runner.cancel(job.id)
            # Let the job's finally blocks release its doc/collection locks while the state
            # database is still open (leaving this ``with`` closes it).
            await runner.wait(job.id)
            raise
        if job.state == "cancelled":
            raise KeyboardInterrupt
        try:
            if job.error is not None:
                raise job.error
            assert job.report is not None
            report: RunReport = job.report
        except CollectionLockedError:
            _err(
                f"another ingest is already running on collection {_collection(settings)!r} "
                "— wait for it to finish (a crashed run's lock expires on its own)"
            )
            return 1
        except LargeDeletionRefusedError as exc:
            _err(f"refused: {exc}")
            _err("if this is intended (you really emptied the folder), re-run with --force")
            return 1
        _print_sync(report, len(state.all_doc_ids()))
    if report.errors:
        n = len(report.errors)
        _err(f"{n} document{'s' if n != 1 else ''} failed:")
        for line in report.errors:
            _err(f"  {line}")
        return 1
    return 0


def _print_sync(r: RunReport, total: int) -> None:
    if not (r.added or r.modified or r.moved or r.deleted or r.errors):
        print(f"nothing changed — index is up to date ({total} documents)")
        return
    print(
        f"added {r.added} · changed {r.modified} · moved {r.moved} · "
        f"deleted {r.deleted} · unchanged {r.unchanged}"
    )
    print(
        f"embedded {r.embedded} chunks · removed {r.removed_vectors} vectors · "
        f"{total} documents indexed"
    )


def _status(settings: Settings) -> int:
    path = Path(settings.state.path)
    print(f"state: {path}")
    print(f"collection: {_collection(settings)}")
    if not path.exists():
        print("nothing indexed yet — run `openrag ingest`")
        return 0
    with SQLiteStateStore(path) as state:
        records = [r for d in state.all_doc_ids() if (r := state.get(d)) is not None]
    in_progress = sum(1 for r in records if r.status == "in_progress")
    print(f"documents: {len(records)}")
    print(f"chunks: {sum(len(r.chunk_ids) for r in records)}")
    print(
        f"in progress: {in_progress}"
        + ("  (the next ingest finishes these)" if in_progress else "")
    )
    if records:
        print(f"last update: {max(r.updated_at for r in records)}")
    return 0


async def _clean(settings: Settings, registry: PluginRegistry) -> int:
    if not Path(settings.state.path).exists():
        print("nothing indexed yet — nothing to clean")
        return 0
    with _open_state(settings) as state:
        pipeline = _pipeline(settings, registry, state)
        try:
            r: JanitorReport = await pipeline.clean()
        except CollectionLockedError:
            _err("an ingest is running on this collection — run clean after it finishes")
            return 1
    print(
        f"removed {r.orphans_deleted} orphan vectors · rebuilt {r.backfilled_docs} documents "
        f"({r.backfilled_vectors} vectors) · rolled back {r.stale_repaired} crashed runs"
    )
    for line in r.errors:
        _err(f"  {line}")
    return 1 if r.errors else 0


# ---------------------------------------------------------------------------
# dry-run
# ---------------------------------------------------------------------------


@dataclass
class ChunkStats:
    """What one chunking setup produced over all parsed documents."""

    chunks: int = 0
    avg_tokens: float = 0.0
    min_tokens: int = 0
    max_tokens: int = 0
    items: list[Chunk] = field(default_factory=list)


def _tokens(c: Chunk) -> int:
    return c.token_count if c.token_count is not None else len(c.text.split())


def chunk_stats(parsed: list[ParsedDocument], chunker: Any) -> ChunkStats:  # noqa: ANN401
    items = [c for doc in parsed for c in chunker.chunk(doc)]
    if not items:
        return ChunkStats()
    toks = [_tokens(c) for c in items]
    return ChunkStats(len(items), sum(toks) / len(toks), min(toks), max(toks), items)


def chunker_config(
    name: str,
    size: int,
    overlap: int | None,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Config for chunker ``name`` at ``size`` tokens. ``section`` and ``semantic`` have no
    overlap (they use ``max_chunk_size``); the others default to an eighth of the size
    (1024 -> 128, the shipped default)."""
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
    return {"type": name, "chunk_size": size, "overlap": size // 8 if overlap is None else overlap}


def parse_model_spec(spec: str) -> tuple[str, int | None]:
    """``name`` or ``name@dim`` (``@`` because Ollama tags already use ``:``)."""
    name, sep, dim = spec.rpartition("@") if "@" in spec else (spec, "", "")
    if not name:
        raise ValueError(f"bad model {spec!r}: expected NAME or NAME@DIM")
    if not sep:
        return name, None
    if not dim.isdigit() or int(dim) <= 0:
        raise ValueError(f"bad model {spec!r}: DIM must be a positive whole number")
    return name, int(dim)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=False)) / (na * nb)


async def parse_all(
    settings: Settings, registry: PluginRegistry, path: str | None
) -> tuple[list[ParsedDocument], list[str]]:
    """Parse every listed document once. Failures are collected, never fatal."""
    source, parser = _source_and_parser(settings, registry, path)
    parsed: list[ParsedDocument] = []
    errors: list[str] = []
    async for ref in source.list_documents():
        try:
            parsed.append(parser.parse(ref, source.read(ref)))
        except Exception as exc:
            errors.append(f"{ref.path}: {exc}")
    return parsed, errors


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _sizes(value: str) -> list[int]:
    try:
        sizes = [int(v) for v in _csv(value)]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"sizes must be whole numbers: {value!r}") from exc
    if not sizes or any(s <= 0 for s in sizes):
        raise argparse.ArgumentTypeError(f"sizes must be positive: {value!r}")
    return sizes


def _overlaps(value: str) -> list[int | None]:
    try:
        ovs: list[int | None] = [int(v) for v in _csv(value)]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"overlaps must be whole numbers: {value!r}") from exc
    if any(o is not None and o < 0 for o in ovs):
        raise argparse.ArgumentTypeError(f"overlaps must be >= 0: {value!r}")
    return ovs


def _preview(text: str, n: int = 100) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[: n - 1] + "…"


async def _dry_run(args: argparse.Namespace, settings: Settings, registry: PluginRegistry) -> int:
    p = settings.pipeline
    names = args.chunker or [p.chunker.type]
    default_size = getattr(p.chunker, "chunk_size", None) or getattr(
        p.chunker, "max_chunk_size", 1024
    )
    sizes = args.chunk_size or [default_size]
    for name in names:  # an unknown chunker is a typo — fail before doing any work
        if name not in registry.names("chunker"):
            raise _UsageError(
                f"unknown chunker {name!r}; available: {sorted(registry.names('chunker'))}"
            )
    try:
        models: list[tuple[str | None, int | None]] = [
            parse_model_spec(m) for m in args.model or []
        ]
    except ValueError as exc:
        raise _UsageError(str(exc)) from exc
    if models and not args.query:
        _err("note: --model only matters with --query (it is used to rank passages)")

    parsed, errors = await parse_all(settings, registry, args.path)
    for line in errors:
        _err(f"could not parse {line}")
    if not parsed:
        _err("no documents could be parsed — nothing to compare")
        return 1
    n = len(parsed)
    print(
        f"parsed {n} document{'s' if n != 1 else ''}"
        + (f" ({len(errors)} failed)" if errors else "")
    )
    print("nothing is written: no state database, no vector store\n")

    setups: list[tuple[str, ChunkStats]] = []
    print(f"{'setup':<32}{'chunks':>8}{'avg tok':>9}{'min':>6}{'max':>6}")
    for name in names:
        for size in sizes:
            label = f"{name} size={size}"
            try:
                chunker = registry.build(
                    "chunker", name, chunker_config(name, size, args.overlap, settings=settings)
                )
            except ValidationError as exc:
                reason = exc.errors()[0]["msg"] if exc.errors() else str(exc)
                print(f"{label:<32}  skipped: {reason}")
                continue
            st = chunk_stats(parsed, chunker)
            setups.append((label, st))
            print(
                f"{label:<32}{st.chunks:>8}{st.avg_tokens:>9.0f}{st.min_tokens:>6}{st.max_tokens:>6}"
            )
            for c in st.items[: args.show]:
                print(f"    · {_preview(c.text)}")

    if args.query:
        failed = await _rank(args, settings, registry, setups, models or [(None, None)])
        return 1 if failed else 0
    return 0


async def _rank(
    args: argparse.Namespace,
    settings: Settings,
    registry: PluginRegistry,
    setups: list[tuple[str, ChunkStats]],
    models: list[tuple[str | None, int | None]],
) -> int:
    """Embed every setup's chunks + the query in memory and print the top-k passages.
    A model/setup that fails to embed is reported and skipped — the rest of the comparison
    still runs. Returns how many model/setup pairs failed."""
    failed = 0
    base = settings.pipeline.embedder.model_dump()
    for model, dim in models:
        cfg = dict(base)
        if model is not None:
            cfg["model"] = model
        if dim is not None:
            cfg["dim"] = dim
        embedder = _build(registry, "embedder", cfg)
        print(f'\nquery: "{args.query}" · model: {embedder.model_version}')
        for label, st in setups:
            if not st.items:
                continue
            t0 = time.perf_counter()
            try:
                vecs = await embedder.embed([c.text for c in st.items] + [args.query])
            except EmbeddingDimensionError as exc:
                _err(f"  {exc} — pass the model's real size as --model NAME@DIM")
                failed += 1
                break  # every setup would fail the same way for this model
            except Exception as exc:  # one provider error must not end the comparison
                _err(f"  {embedder.model_version} · {label}: embedding failed: {exc}")
                failed += 1
                continue
            secs = time.perf_counter() - t0
            q = vecs[-1].values
            scored = sorted(
                ((cosine(q, v.values), c) for v, c in zip(vecs[:-1], st.items, strict=True)),
                key=lambda sc: sc[0],
                reverse=True,
            )
            print(f"  {label} ({len(st.items)} chunks embedded in {secs:.1f}s)")
            for i, (score, c) in enumerate(scored[: args.top_k], 1):
                print(f"    {i}. {score:.3f}  {Path(c.source or '').name}  {_preview(c.text, 80)}")
    return failed


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------


async def _eval_validate(
    args: argparse.Namespace, settings: Settings, registry: PluginRegistry
) -> int:
    try:
        dataset = load_dataset(args.dataset)
    except DatasetError as exc:
        raise _UsageError(str(exc)) from exc
    parsed, parse_errors = await parse_all(settings, registry, args.path)
    for line in parse_errors:
        _err(f"could not parse {line}")
    doc_texts = {doc.source: corpus_doc_text(doc) for doc in parsed}
    report = validate_dataset(dataset, doc_texts)
    if report.ok:
        print(f"valid: {report.valid_cases}/{report.checked_cases} cases verified")
        return 0
    _err(
        f"invalid dataset: {len(report.issues)} issue(s) across "
        f"{report.checked_cases - report.valid_cases}/{report.checked_cases} case(s)"
    )
    for iss in report.issues:
        _err(f"  - [{iss.case_id}] {iss.source}: {iss.reason}")
    return 1


async def _eval_draft(
    args: argparse.Namespace, settings: Settings, registry: PluginRegistry
) -> int:
    import os

    provider = args.provider or ("openrouter" if os.environ.get("OPENROUTER_API_KEY") else "ollama")
    cfg: dict[str, Any] = {"type": provider}
    if args.model:
        cfg["model"] = args.model
    generator = _build(registry, "generator", cfg)

    parsed, parse_errors = await parse_all(settings, registry, args.path)
    for line in parse_errors:
        _err(f"could not parse {line}")
    if not parsed:
        _err("no documents could be parsed — nothing to draft")
        return 1

    dataset = await draft_dataset(
        parsed,
        generator,
        num_questions_per_doc=args.num_questions,
        max_docs=args.max_docs,
    )
    save_dataset(dataset, args.out)
    print(f"drafted {len(dataset.cases)} question(s) -> {args.out}")
    return 0


async def _eval_run(args: argparse.Namespace, settings: Settings, registry: PluginRegistry) -> int:
    if args.eval_config:
        try:
            sweep = load_eval_config(args.eval_config)
        except (FileNotFoundError, ValueError, ValidationError) as exc:
            raise _UsageError(str(exc)) from exc
    else:
        sweep = EvalSweepConfig()

    updates: dict[str, Any] = {}
    if args.dataset is not None:
        updates["dataset"] = args.dataset
    if args.path is not None:
        updates["path"] = args.path
    if args.chunker is not None:
        for name in args.chunker:
            if name not in registry.names("chunker"):
                raise _UsageError(
                    f"unknown chunker {name!r}; available: {sorted(registry.names('chunker'))}"
                )
        updates["chunkers"] = args.chunker
    if args.chunk_size is not None:
        updates["chunk_sizes"] = args.chunk_size
    if args.overlap is not None:
        updates["overlaps"] = args.overlap
    if args.model is not None:
        for m in args.model:
            try:
                parse_eval_model_spec(m)
            except ValueError as exc:
                raise _UsageError(str(exc)) from exc
        updates["models"] = args.model
    if args.token_budget is not None:
        updates["token_budget"] = args.token_budget
    if args.k is not None:
        updates["k_values"] = args.k
    if args.hit_threshold is not None:
        updates["hit_threshold"] = args.hit_threshold
    if args.bootstrap is not None:
        updates["bootstrap_samples"] = args.bootstrap
    if args.no_cache:
        updates["cache_path"] = None
    elif args.cache is not None:
        updates["cache_path"] = args.cache
    if args.include_drafts:
        updates["include_drafts"] = True
    if args.skip_invalid:
        updates["skip_invalid"] = True
    if args.live:
        updates["live"] = True

    try:
        sweep = EvalSweepConfig.model_validate({**sweep.model_dump(), **updates})
    except ValidationError as exc:
        raise _UsageError(f"invalid eval config: {exc}") from exc

    try:
        report = await run_eval(settings, registry, sweep=sweep)
    except DatasetError as exc:
        raise _UsageError(str(exc)) from exc
    except DatasetValidationError as exc:
        _err(str(exc))
        return 1

    print(format_terminal_report(report))
    if args.out:
        save_report_json(report, args.out)
    if args.markdown:
        md_path = Path(args.markdown)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(format_markdown_report(report), encoding="utf-8")

    if not report.setups:
        return 1
    return 0


def _eval_compare(args: argparse.Namespace) -> int:
    try:
        rep_a = load_report_json(args.report_a)
        rep_b = load_report_json(args.report_b)
        cmp = compare_reports(rep_a, rep_b, setup_a=args.setup_a, setup_b=args.setup_b)
    except (FileNotFoundError, OSError, ValueError) as exc:
        raise _UsageError(str(exc)) from exc
    print(format_compare_terminal(cmp))
    return 0


def _serve(
    args: argparse.Namespace,
    settings: Settings,
    registry: PluginRegistry,
    config_path: Path,
) -> int:
    if not (1 <= args.port <= 65535):
        raise _UsageError(f"invalid port {args.port}; expected 1..65535")
    import uvicorn

    from open_rag.observability.logfire import configure_runtime

    configure_runtime()

    if args.reload:
        os.environ["OPENRAG_CONFIG_PATH"] = str(config_path)
        uvicorn.run("open_rag.api.main:app", host=args.host, port=args.port, reload=True)
        return 0

    from open_rag.api import create_app

    api_app = create_app(settings=settings, registry=registry)
    uvicorn.run(api_app, host=args.host, port=args.port)
    return 0


# ---------------------------------------------------------------------------
# entry
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="openrag", description="OpenRAG ingestion CLI")
    ap.add_argument("--config", default="config.yaml", help="config file (default: config.yaml)")
    sub = ap.add_subparsers(dest="command")

    ing = sub.add_parser("ingest", help="index new/changed documents, remove deleted ones")
    ing.add_argument("--force", action="store_true", help="allow deleting most or all of the index")
    ing.add_argument("--quiet", action="store_true", help="no live progress, just the summary")
    sub.add_parser("status", help="show what is indexed")
    sub.add_parser("clean", help="repair the index: orphans, missing vectors, crashed runs")
    srv = sub.add_parser("serve", help="start the OpenRAG FastAPI HTTP server")
    srv.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8000, help="bind port (default: 8000)")
    srv.add_argument("--reload", action="store_true", help="auto-reload on code changes")

    dry = sub.add_parser(
        "dry-run", help="compare chunking setups / embedding models; writes nothing"
    )
    dry.add_argument("--path", help="folder to test on (default: the configured source folder)")
    dry.add_argument("--chunker", type=_csv, help="comma list, e.g. recursive,fixed,section")
    dry.add_argument(
        "--chunk-size", type=_sizes, help="comma list of token sizes, e.g. 256,512,1024"
    )
    dry.add_argument(
        "--overlap", type=int, help="overlap tokens (default: size/8; section ignores it)"
    )
    dry.add_argument("--query", help="a question to rank passages with (embeds in memory)")
    dry.add_argument(
        "--model", type=_csv, help="comma list of embedding models, NAME or NAME@DIM (with --query)"
    )
    dry.add_argument("--top-k", type=int, default=3, help="passages to show per setup (default 3)")
    dry.add_argument("--show", type=int, default=0, help="print the first N chunks of each setup")

    ev = sub.add_parser("eval", help="evaluate retrieval & chunking quality (Phase 2A)")
    ev_sub = ev.add_subparsers(dest="eval_command")

    ev_val = ev_sub.add_parser("validate", help="check golden dataset against source documents")
    ev_val.add_argument("--dataset", required=True, help="path to golden.jsonl")
    ev_val.add_argument("--path", help="source folder override")

    ev_draft = ev_sub.add_parser("draft", help="draft starter questions using an LLM generator")
    ev_draft.add_argument("--out", required=True, help="output JSONL path")
    ev_draft.add_argument("--path", help="source folder override")
    ev_draft.add_argument("--provider", help="generator plugin (ollama, openai, openrouter, fake)")
    ev_draft.add_argument("--model", help="generator model name")
    ev_draft.add_argument("--num-questions", type=int, default=2, help="questions per doc")
    ev_draft.add_argument("--max-docs", type=int, help="limit number of documents to draft from")

    ev_run = ev_sub.add_parser("run", help="run retrieval evaluation sweep or --live score")
    ev_run.add_argument("--dataset", help="path to golden.jsonl")
    ev_run.add_argument("--eval-config", help="path to eval.yaml")
    ev_run.add_argument("--path", help="source folder override")
    ev_run.add_argument("--chunker", type=_csv, help="comma list of chunker types")
    ev_run.add_argument("--chunk-size", type=_sizes, help="comma list of chunk sizes")
    ev_run.add_argument("--overlap", type=_overlaps, help="comma list of overlap tokens")
    ev_run.add_argument("--model", type=_csv, help="comma list of [PROVIDER::]NAME[@DIM]")
    ev_run.add_argument("--token-budget", type=int, help="equal token budget (default 2048)")
    ev_run.add_argument("--k", type=_sizes, help="comma list of fixed top-k cutoffs")
    ev_run.add_argument("--hit-threshold", type=float, help="span overlap hit threshold in (0,1]")
    ev_run.add_argument("--bootstrap", type=int, help="bootstrap samples (default 1000)")
    ev_run.add_argument("--cache", help="SQLite eval cache path (default .openrag/eval_cache.db)")
    ev_run.add_argument("--no-cache", action="store_true", help="disable eval embedding cache")
    ev_run.add_argument("--include-drafts", action="store_true", help="score draft rows too")
    ev_run.add_argument("--skip-invalid", action="store_true", help="warn and skip broken quotes")
    ev_run.add_argument("--live", action="store_true", help="evaluate the live VectorStore")
    ev_run.add_argument("--out", help="write JSON report to PATH")
    ev_run.add_argument("--markdown", help="write Markdown report to PATH")

    ev_cmp = ev_sub.add_parser("compare", help="paired A/B comparison between two JSON reports")
    ev_cmp.add_argument("report_a", help="baseline JSON report")
    ev_cmp.add_argument("report_b", help="candidate JSON report")
    ev_cmp.add_argument("--setup-a", help="setup_id in report_a (default: top setup)")
    ev_cmp.add_argument("--setup-b", help="setup_id in report_b (default: top setup)")
    return ap


def main(argv: Sequence[str] | None = None, *, registry: PluginRegistry | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    if args.command is None:
        ap.print_help()
        return 2
    if args.command == "eval" and getattr(args, "eval_command", None) is None:
        ap.print_help()
        return 2

    if "PYTEST_CURRENT_TEST" not in os.environ:
        from open_rag.observability.logfire import configure_runtime

        configure_runtime()

    reg = registry if registry is not None else default_registry
    for kind in _KINDS:
        reg.load_plugins(kind)

    if args.command == "eval" and args.eval_command == "compare":
        try:
            return _eval_compare(args)
        except _UsageError as exc:
            _err(str(exc))
            return 2
        except Exception as exc:
            _err(f"error: {type(exc).__name__}: {exc}")
            return 1

    config = Path(args.config)
    if not config.is_file():
        _err(f"config file not found: {config} (pass --config PATH)")
        return 2
    try:
        settings = load_settings(config)
    except (ValueError, ValidationError) as exc:
        _err(f"invalid config {config}: {exc}")
        return 2

    try:
        if args.command == "ingest":
            return asyncio.run(_ingest(settings, reg, args.force, args.quiet))
        if args.command == "status":
            return _status(settings)
        if args.command == "clean":
            return asyncio.run(_clean(settings, reg))
        if args.command == "serve":
            return _serve(args, settings, reg, config)
        if args.command == "eval":
            if args.eval_command == "validate":
                return asyncio.run(_eval_validate(args, settings, reg))
            if args.eval_command == "draft":
                return asyncio.run(_eval_draft(args, settings, reg))
            return asyncio.run(_eval_run(args, settings, reg))
        return asyncio.run(_dry_run(args, settings, reg))
    except KeyboardInterrupt:
        _err("interrupted — safe to re-run; the next ingest finishes what was started")
        return 130
    except _UsageError as exc:
        _err(str(exc))
        return 2
    except Exception as exc:
        _err(f"error: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
