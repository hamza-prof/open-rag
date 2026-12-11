"""Offline ASGI integration tests for the M12 FastAPI surface (``open_rag.api``).

Uses ``httpx.AsyncClient`` + ``ASGITransport`` against the real FastAPI app, real
``LocalFolderSource`` / ``UploadSource`` / ``AutoParser`` / ``MarkdownParser`` /
``RecursiveChunker`` / ``DefaultMetadataExtractor`` / ``SQLiteStateStore``, and an in-memory
shared-dict ``FakeVectorStore`` + ``FakeEmbedder`` so the full suite runs fast with no external
services.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
from httpx import ASGITransport

from open_rag.api import create_app
from open_rag.config.models import (
    FakeEmbedderConfig,
    FakeParserConfig,
    FakeStoreConfig,
)
from open_rag.config.settings import Settings, load_settings
from open_rag.core import DocumentRef, Element, ElementMetadata, ParsedDocument, Vector
from open_rag.pipeline import AsyncioJobRunner
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeEmbedder, FakeParser, FakeVectorStore, register_fakes


def _make_registry(
    shared_points: dict[str, tuple[list[float], dict[str, Any]]] | None = None,
    *,
    embedder_cls: type | None = None,
    parser_cls: type | None = None,
) -> PluginRegistry:
    points = shared_points if shared_points is not None else {}
    reg = PluginRegistry()
    for kind in (
        "source",
        "parser",
        "metadata",
        "chunker",
        "embedder",
        "store",
        "generator",
        "evaluator",
    ):
        reg.load_plugins(kind)
    register_fakes(reg)

    class _ServerStore(FakeVectorStore):
        __config_model__ = FakeStoreConfig

        def __init__(self, cfg: FakeStoreConfig) -> None:
            super().__init__(cfg)
            self._points = points

    reg.register("store", "fake", _ServerStore, FakeStoreConfig)
    if embedder_cls is not None:
        reg.register("embedder", "fake", embedder_cls, FakeEmbedderConfig)
    if parser_cls is not None:
        reg.register("parser", "fake", parser_cls, FakeParserConfig)
    return reg


def _make_settings(
    tmp_path: Path,
    *,
    source_type: str = "upload",
    parser_type: str = "auto",
    max_upload_bytes: int | None = None,
) -> tuple[Settings, Path]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "state.db"
    if source_type == "upload":
        source_block = f'source: {{type: upload, upload_dir: "{docs_dir}"}}'
    else:
        source_block = f'source: {{type: local, path: "{docs_dir}"}}'
    api_block = f"\napi:\n  max_upload_bytes: {max_upload_bytes}\n" if max_upload_bytes else ""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
pipeline:
  {source_block}
  parser:   {{type: {parser_type}}}
  metadata: {{type: default}}
  chunker:  {{type: recursive, chunk_size: 256, overlap: 32}}
  embedder: {{type: fake, dim: 4}}
  store:    {{type: fake}}
state:
  path: "{db_path}"
{api_block}""",
        encoding="utf-8",
    )
    return load_settings(cfg_path), cfg_path


async def _wait_job(
    client: httpx.AsyncClient, job_id: str, timeout: float = 15.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["state"] in ("succeeded", "failed", "cancelled"):
            return dict(data)
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not reach terminal state within {timeout}s")


def _parse_sse(raw: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_line = line[len("data: ") :]
        if data_line:
            payload = json.loads(data_line)
            if ev_name:
                payload["_sse_event"] = ev_name
            events.append(payload)
    return events


async def test_api_health(tmp_path: Path) -> None:
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]


async def test_api_large_upload_streaming(tmp_path: Path) -> None:
    """Edge 10.1: multi-MiB upload (> 1 MiB chunk size) streams cleanly to disk."""
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    payload = b"# Big Doc\n\n" + (b"a" * (2 * 1024 * 1024 + 123))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("big.md", payload, "text/markdown")},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["size"] == len(payload)
    assert data["already_exists"] is False
    saved = Path(data["path"])
    assert saved.is_file()
    assert saved.read_bytes() == payload


async def test_api_upload_oversize_rejected_413_and_temp_cleaned(tmp_path: Path) -> None:
    settings, _ = _make_settings(tmp_path, max_upload_bytes=1024)
    app = create_app(settings=settings, registry=_make_registry())
    oversize = b"x" * 2048
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("too_big.md", oversize, "text/markdown")},
        )
    assert resp.status_code == 413
    assert list((tmp_path / "docs").iterdir()) == []


async def test_api_upload_idempotent(tmp_path: Path) -> None:
    """Edge 10.2: identical upload twice yields same doc_id, 201 then 200, and 1 indexed doc."""
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry(points))
    content = b"# Heading\n\nSome repeatable paragraph.\n"
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        r1 = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("first.md", content, "text/markdown")},
        )
        r2 = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("renamed.md", content, "text/markdown")},
        )
        assert r1.status_code == 201
        assert r2.status_code == 200
        assert r1.json()["doc_id"] == r2.json()["doc_id"]
        assert r1.json()["already_exists"] is False
        assert r2.json()["already_exists"] is True
        assert len(list((tmp_path / "docs").iterdir())) == 1

        j_resp = await client.post("/api/v1/jobs")
        assert j_resp.status_code == 202
        done = await _wait_job(client, j_resp.json()["id"])
        assert done["state"] == "succeeded"
        assert done["report"]["added"] == 1
        assert len(points) >= 1


async def test_api_upload_disallowed_extension_and_empty_rejected(tmp_path: Path) -> None:
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        bad_ext = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("malware.exe", b"MZ", "application/octet-stream")},
        )
        no_ext = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("README", b"hello", "text/plain")},
        )
        empty = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("empty.md", b"", "text/markdown")},
        )
    assert bad_ext.status_code == 415
    assert no_ext.status_code == 415
    assert empty.status_code == 400
    assert list((tmp_path / "docs").iterdir()) == []


async def test_api_upload_path_traversal_sanitized(tmp_path: Path) -> None:
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("../../evil.md", b"# Safe\n\nbody\n", "text/markdown")},
        )
    assert resp.status_code == 201
    data = resp.json()
    assert data["filename"] == "evil.md"
    saved = Path(data["path"]).resolve()
    assert saved.parent == (tmp_path / "docs").resolve()
    assert saved.name == f"{data['doc_id']}.md"


async def test_api_upload_with_ingest_flag(tmp_path: Path) -> None:
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post(
            "/api/v1/docs/upload?ingest=true",
            files={"file": ("note.md", b"# Note\n\nIndexed immediately.\n", "text/markdown")},
        )
        assert resp.status_code == 201
        job_id = resp.json()["job_id"]
        assert job_id is not None
        done = await _wait_job(client, job_id)
        assert done["state"] == "succeeded"
        assert done["report"]["added"] == 1


async def test_api_upload_with_local_source_saves_to_uploads_subdir(tmp_path: Path) -> None:
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path, source_type="local")
    (tmp_path / "docs" / "existing.md").write_text("# Local\n\nAlready here.\n", encoding="utf-8")
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        up = await client.post(
            "/api/v1/docs/upload",
            files={"file": ("uploaded.md", b"# Uploaded\n\nNew doc.\n", "text/markdown")},
        )
        assert up.status_code == 201
        saved = Path(up.json()["path"])
        assert saved.parent == tmp_path / "docs" / "_uploads"

        job = await client.post("/api/v1/jobs")
        done = await _wait_job(client, job.json()["id"])
        assert done["state"] == "succeeded"
        assert done["report"]["added"] == 2
        assert done["report"]["deleted"] == 0


async def test_api_job_status_lifecycle_rerun_noop_and_list(tmp_path: Path) -> None:
    """Edge 10.3: queued/running -> succeeded lifecycle, rerun no-op, newest-first list, 404."""
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "a.md").write_text("# Alpha\n\nParagraph one.\n", encoding="utf-8")
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        r1 = await client.post("/api/v1/jobs")
        assert r1.status_code == 202
        j1_id = r1.json()["id"]
        d1 = await _wait_job(client, j1_id)
        assert d1["state"] == "succeeded"
        assert d1["report"]["added"] == 1
        assert d1["report"]["embedded"] >= 1

        r2 = await client.post("/api/v1/jobs", json={"allow_wipe": False})
        assert r2.status_code == 202
        j2_id = r2.json()["id"]
        d2 = await _wait_job(client, j2_id)
        assert d2["state"] == "succeeded"
        assert d2["report"]["unchanged"] == 1
        assert d2["report"]["embedded"] == 0
        assert d2["report"]["upserted"] == 0

        listed = await client.get("/api/v1/jobs")
        assert listed.status_code == 200
        assert [j["id"] for j in listed.json()] == [j2_id, j1_id]

        missing = await client.get("/api/v1/jobs/does-not-exist")
        assert missing.status_code == 404


async def test_api_job_cancel_releases_locks(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class _SlowEmbedder(FakeEmbedder):
        __config_model__ = FakeEmbedderConfig

        async def embed(self, texts: list[str]) -> list[Vector]:
            entered.set()
            await release.wait()
            return await super().embed(texts)

    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "a.md").write_text("# Doc\n\nBody text.\n", encoding="utf-8")
    app = create_app(
        settings=settings,
        registry=_make_registry(points, embedder_cls=_SlowEmbedder),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j1 = (await client.post("/api/v1/jobs")).json()["id"]
        await asyncio.wait_for(entered.wait(), 5)

        cancel_resp = await client.delete(f"/api/v1/jobs/{j1}")
        assert cancel_resp.status_code == 200
        cancelled = await _wait_job(client, j1)
        assert cancelled["state"] == "cancelled"

        # Swap back to fast embedder or release gate -> next job succeeds cleanly (locks released)
        release.set()
        j2 = (await client.post("/api/v1/jobs")).json()["id"]
        d2 = await _wait_job(client, j2)
        assert d2["state"] == "succeeded"

        # Cancelling a finished job returns 409; missing job returns 404
        assert (await client.delete(f"/api/v1/jobs/{j2}")).status_code == 409
        assert (await client.delete("/api/v1/jobs/unknown")).status_code == 404


async def test_api_job_collection_lock_failure(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class _GateEmbedder(FakeEmbedder):
        __config_model__ = FakeEmbedderConfig

        async def embed(self, texts: list[str]) -> list[Vector]:
            entered.set()
            await release.wait()
            return await super().embed(texts)

    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "a.md").write_text("# Doc\n\nBody text.\n", encoding="utf-8")
    app = create_app(
        settings=settings,
        registry=_make_registry(points, embedder_cls=_GateEmbedder),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j1 = (await client.post("/api/v1/jobs")).json()["id"]
        await asyncio.wait_for(entered.wait(), 5)
        j2 = (await client.post("/api/v1/jobs")).json()["id"]
        d2 = await _wait_job(client, j2)
        assert d2["state"] == "failed"
        assert "CollectionLockedError" in (d2["error"] or "")
        release.set()
        d1 = await _wait_job(client, j1)
        assert d1["state"] == "succeeded"


async def test_api_invalid_job_request(tmp_path: Path) -> None:
    """Edge 10.4: extra/invalid fields on POST /api/v1/jobs -> 422."""
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.post("/api/v1/jobs", json={"unknown_flag": True})
    assert resp.status_code == 422


async def test_api_docs_and_chunks(tmp_path: Path) -> None:
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "guide.md").write_text(
        "# Setup\n\nInstall OpenRAG locally.\n\n## Usage\n\nRun ingest.\n",
        encoding="utf-8",
    )
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        done = await _wait_job(client, j_id)
        assert done["state"] == "succeeded"

        docs_resp = await client.get("/api/v1/docs")
        assert docs_resp.status_code == 200
        docs = docs_resp.json()
        assert len(docs) == 1
        doc_id = docs[0]["doc_id"]
        assert docs[0]["status"] == "committed"
        assert docs[0]["chunk_count"] >= 1

        chunks_resp = await client.get(f"/api/v1/docs/{doc_id}/chunks")
        assert chunks_resp.status_code == 200
        body = chunks_resp.json()
        assert body["doc_id"] == doc_id
        assert len(body["chunks"]) == docs[0]["chunk_count"]
        combined = "\n".join(c["text"] for c in body["chunks"])
        assert "Install OpenRAG locally." in combined
        assert "Run ingest." in combined
        sections = {c["section"] for c in body["chunks"]}
        assert "Setup" in sections or "Usage" in sections

        assert (await client.get("/api/v1/docs/missing-doc/chunks")).status_code == 404


async def test_api_config_get_redacts_secrets(tmp_path: Path) -> None:
    secret = "sk-test-never-leak-12345"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
pipeline:
  source:   {{type: fake, docs: []}}
  parser:   {{type: fake}}
  metadata: {{type: fake}}
  chunker:  {{type: fake}}
  embedder: {{type: openai, api_key: "{secret}"}}
  store:    {{type: fake}}
state:
  path: "{tmp_path / "state.db"}"
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/api/v1/config")
    assert resp.status_code == 200
    assert secret not in resp.text
    assert resp.json()["pipeline"]["embedder"]["api_key"] == "**********"


async def test_api_config_put_hot_reload_and_guards(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    class _GateEmbedder(FakeEmbedder):
        __config_model__ = FakeEmbedderConfig

        async def embed(self, texts: list[str]) -> list[Vector]:
            entered.set()
            await release.wait()
            return await super().embed(texts)

    settings, cfg_path = _make_settings(tmp_path)
    original_yaml = cfg_path.read_text(encoding="utf-8")
    (tmp_path / "docs" / "a.md").write_text("# Doc\n\nBody.\n", encoding="utf-8")

    app = create_app(
        settings=settings,
        registry=_make_registry(embedder_cls=_GateEmbedder),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        current = (await client.get("/api/v1/config")).json()

        # 1. Valid update changes in-memory settings only, never rewrites config.yaml
        updated = json.loads(json.dumps(current))
        updated["pipeline"]["chunker"] = {"type": "fixed", "chunk_size": 512, "overlap": 64}
        put_ok = await client.put("/api/v1/config", json=updated)
        assert put_ok.status_code == 200
        assert put_ok.json()["pipeline"]["chunker"]["type"] == "fixed"
        cfg_after = (await client.get("/api/v1/config")).json()
        assert cfg_after["pipeline"]["chunker"]["chunk_size"] == 512
        assert cfg_path.read_text(encoding="utf-8") == original_yaml

        # 2. Invalid schema -> 422, active settings untouched
        bad_schema = json.loads(json.dumps(updated))
        bad_schema["api"]["max_upload_bytes"] = -1
        assert (await client.put("/api/v1/config", json=bad_schema)).status_code == 422
        assert (await client.get("/api/v1/config")).json()["pipeline"]["chunker"]["type"] == "fixed"

        # 3. Unregistered plugin -> 400, active settings untouched
        app.state.runtime.registry._specs.pop(("chunker", "section"), None)
        bad_plugin = json.loads(json.dumps(updated))
        bad_plugin["pipeline"]["chunker"] = {"type": "section", "max_chunk_size": 512}
        assert (await client.put("/api/v1/config", json=bad_plugin)).status_code == 400
        assert (await client.get("/api/v1/config")).json()["pipeline"]["chunker"]["type"] == "fixed"

        # 4. Active job running -> 409 Conflict
        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        await asyncio.wait_for(entered.wait(), 5)
        conflict = await client.put("/api/v1/config", json=current)
        assert conflict.status_code == 409
        release.set()
        await _wait_job(client, j_id)


async def test_api_plugins_lists_registered_by_kind(tmp_path: Path) -> None:
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/api/v1/plugins")
    assert resp.status_code == 200
    plugins = resp.json()["plugins"]
    assert {"source", "parser", "metadata", "chunker", "embedder", "store"} <= set(plugins)
    assert "auto" in plugins["parser"] and "markdown" in plugins["parser"]
    assert "recursive" in plugins["chunker"]
    assert "qdrant" in plugins["store"]


async def test_api_logs_sse_replay_and_close_on_success_and_failure(tmp_path: Path) -> None:
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "a.md").write_text("# SSE\n\nStream events.\n", encoding="utf-8")
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Unknown run_id -> 404
        assert (await client.get("/api/v1/logs?run_id=nope")).status_code == 404

        # 1. Success run: replay buffered events + close cleanly
        j_ok = (await client.post("/api/v1/jobs")).json()["id"]
        await _wait_job(client, j_ok)
        sse_ok = await asyncio.wait_for(client.get(f"/api/v1/logs?run_id={j_ok}"), timeout=5.0)
        assert sse_ok.status_code == 200
        assert sse_ok.headers["content-type"].startswith("text/event-stream")
        parsed_ok = _parse_sse(sse_ok.text)
        types_ok = [e["type"] for e in parsed_ok]
        assert types_ok[0] == "run_started"
        assert "plan_ready" in types_ok
        assert "run_finished" in types_ok
        assert types_ok[-1] == "job_terminated"
        assert parsed_ok[-1]["state"] == "succeeded"

        # 2. Failed run (wipe refused when docs folder emptied): stream closes on failure too
        (tmp_path / "docs" / "a.md").unlink()
        j_fail = (await client.post("/api/v1/jobs")).json()["id"]
        done_fail = await _wait_job(client, j_fail)
        assert done_fail["state"] == "failed"

        sse_fail = await asyncio.wait_for(client.get(f"/api/v1/logs?run_id={j_fail}"), timeout=5.0)
        assert sse_fail.status_code == 200
        parsed_fail = _parse_sse(sse_fail.text)
        assert parsed_fail[-1]["type"] == "job_terminated"
        assert parsed_fail[-1]["state"] == "failed"
        assert "LargeDeletionRefusedError" in (parsed_fail[-1]["error"] or "")


async def test_api_nonblocking_parse_health_responds(tmp_path: Path) -> None:
    """FLOW G12: slow CPU-bound parsing runs in a thread so /health stays responsive."""

    class _SlowBlockingParser(FakeParser):
        __config_model__ = FakeParserConfig

        def parse(self, ref: DocumentRef, raw: bytes) -> ParsedDocument:
            time.sleep(0.15)
            return ParsedDocument(
                doc_id=ref.doc_id,
                source=ref.path,
                parser_version="slow:0.1",
                content_hash=ref.content_hash,
                elements=[
                    Element(
                        element_id="e1",
                        kind="text",
                        text=raw.decode("utf-8"),
                        metadata=ElementMetadata(source=ref.path),
                    )
                ],
                is_complete=True,
            )

    settings, _ = _make_settings(tmp_path, source_type="local", parser_type="fake")
    (tmp_path / "docs" / "slow.md").write_text("blocking parse text", encoding="utf-8")
    app = create_app(
        settings=settings,
        registry=_make_registry(parser_cls=_SlowBlockingParser),
        runner=AsyncioJobRunner(),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        t0 = time.perf_counter()
        health = await asyncio.wait_for(client.get("/health"), timeout=0.1)
        elapsed = time.perf_counter() - t0
        assert health.status_code == 200
        assert elapsed < 0.1
        done = await _wait_job(client, j_id)
        assert done["state"] == "succeeded"


async def test_api_metrics_endpoint_exposes_low_cardinality_prometheus(tmp_path: Path) -> None:
    """M14: GET /metrics returns Prometheus text with low-cardinality run/doc/stage counters."""
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "m14.md").write_text(
        "# Metrics\n\nObservable pipeline.\n", encoding="utf-8"
    )
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        done = await _wait_job(client, j_id)
        assert done["state"] == "succeeded"

        resp = await client.get("/metrics")
        assert resp.status_code == 200
        assert "text/plain" in resp.headers["content-type"]
        body = resp.text
        assert "openrag_runs_total 1" in body
        assert 'openrag_docs_total{status="added"} 1' in body
        assert 'openrag_stage_duration_seconds_count{stage="embed",status="ok"}' in body
        assert j_id not in body
        assert "m14.md" not in body
