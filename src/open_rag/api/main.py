"""FastAPI application factory and lifespan management (M12)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from open_rag.api.eval_routes import EvalJobManager
from open_rag.api.eval_routes import router as eval_api_router
from open_rag.api.events import JobEventBroker
from open_rag.api.playground_routes import router as playground_api_router
from open_rag.api.routes import AppRuntime, _package_version, router
from open_rag.config.settings import Settings, load_settings
from open_rag.dashboard import STATIC_DIR
from open_rag.dashboard import router as dashboard_router
from open_rag.dashboard.eval_routes import router as dashboard_eval_router
from open_rag.dashboard.playground_routes import router as dashboard_playground_router
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.state import StateStore
from open_rag.observability.logfire import LogfireRecorder
from open_rag.pipeline.jobs import AsyncioJobRunner, JobRunner
from open_rag.registry.registry import PluginRegistry, default_registry

__all__ = ["app", "create_app"]

_PLUGIN_KINDS = (
    "source",
    "parser",
    "metadata",
    "chunker",
    "embedder",
    "store",
    "generator",
    "evaluator",
)


def create_app(
    *,
    settings: Settings | None = None,
    config_path: str | Path | None = None,
    registry: PluginRegistry | None = None,
    state_store: StateStore | None = None,
    runner: JobRunner | None = None,
    upload_dir: str | Path | None = None,
) -> FastAPI:
    """Create the OpenRAG FastAPI application.

    Settings are loaded lazily on lifespan startup when not injected so importing this module
    never fails if ``config.yaml`` is absent or overridden via ``OPENRAG_CONFIG_PATH``.
    """

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        reg = registry if registry is not None else default_registry
        for kind in _PLUGIN_KINDS:
            reg.load_plugins(kind)

        cfg_source = config_path or os.environ.get("OPENRAG_CONFIG_PATH")
        active_settings = settings if settings is not None else load_settings(cfg_source)

        owns_store = state_store is None
        if state_store is not None:
            active_store = state_store
        else:
            db_path = Path(active_settings.state.path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            active_store = SQLiteStateStore(db_path)

        active_runner: JobRunner = runner if runner is not None else AsyncioJobRunner()
        metrics_recorder = LogfireRecorder()
        active_runner.subscribe(metrics_recorder)
        broker = JobEventBroker()
        broker.attach(active_runner)

        eval_jobs = EvalJobManager()
        fastapi_app.state.runtime = AppRuntime(
            settings=active_settings,
            registry=reg,
            state_store=active_store,
            owns_state_store=owns_store,
            runner=active_runner,
            broker=broker,
            metrics=metrics_recorder,
            upload_dir=Path(upload_dir) if upload_dir is not None else None,
            eval_jobs=eval_jobs,
        )
        try:
            yield
        finally:
            await eval_jobs.shutdown()
            await active_runner.shutdown()
            if owns_store:
                rt: AppRuntime = fastapi_app.state.runtime
                rt.state_store.close()

    fastapi_app = FastAPI(title="OpenRAG API", version=_package_version(), lifespan=lifespan)
    fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="dashboard-static")
    fastapi_app.include_router(router)
    fastapi_app.include_router(playground_api_router)
    fastapi_app.include_router(eval_api_router)
    fastapi_app.include_router(dashboard_router)
    fastapi_app.include_router(dashboard_playground_router)
    fastapi_app.include_router(dashboard_eval_router)
    return fastapi_app


app = create_app()
