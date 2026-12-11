"""Offline ASGI integration tests for the M13 Jinja2 + HTMX Web Dashboard."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from httpx import ASGITransport
from pydantic import SecretStr

from open_rag.api import create_app
from open_rag.api.routes import preserve_masked_secrets
from open_rag.config.models import FakeEmbedderConfig, FakeStoreConfig, PineconeStoreConfig
from open_rag.config.settings import Settings, load_settings
from open_rag.core import Vector
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeEmbedder, FakeVectorStore, register_fakes


def _make_registry(
    shared_points: dict[str, tuple[list[float], dict[str, Any]]] | None = None,
    *,
    embedder_cls: type | None = None,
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
    return reg


def _make_settings(
    tmp_path: Path,
    *,
    source_type: str = "upload",
    chunk_size: int = 256,
    overlap: int = 32,
    embedder_yaml: str | None = None,
) -> tuple[Settings, Path]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "state.db"
    if source_type == "upload":
        source_block = f'source: {{type: upload, upload_dir: "{docs_dir}"}}'
    else:
        source_block = f'source: {{type: local, path: "{docs_dir}"}}'
    embed_block = embedder_yaml or "embedder: {type: fake, dim: 4}"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
pipeline:
  {source_block}
  parser:   {{type: auto}}
  metadata: {{type: default}}
  chunker:  {{type: recursive, chunk_size: {chunk_size}, overlap: {overlap}}}
  {embed_block}
  store:    {{type: fake}}
state:
  path: "{db_path}"
""",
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


async def test_dashboard_all_pages_and_static_assets_render_offline(tmp_path: Path) -> None:
    """Edge 13.1: all dashboard pages + local assets render offline with no external CDN links."""
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        for path in (
            "/",
            "/jobs",
            "/upload",
            "/documents",
            "/settings",
            "/config",
            "/plugins",
            "/logs",
        ):
            resp = await client.get(path)
            assert resp.status_code == 200, f"{path} failed: {resp.status_code}"
            assert "<!DOCTYPE html>" in resp.text
            assert "/static/htmx.min.js" in resp.text
            assert "/static/dashboard.css?v=" in resp.text
            assert "/static/dashboard.js?v=" in resp.text
            # Never load JS/CSS from external CDNs.
            assert not re.search(r'(?:src|href)="https?://', resp.text)

        htmx_js = await client.get("/static/htmx.min.js")
        assert htmx_js.status_code == 200
        assert "htmx" in htmx_js.text and len(htmx_js.content) > 20_000

        css = await client.get("/static/dashboard.css")
        assert css.status_code == 200
        assert "--accent" in css.text

        js = await client.get("/static/dashboard.js")
        assert js.status_code == 200
        assert "EventSource" in js.text
        assert "activeLogContainer" in js.text

        # FastAPI Swagger API docs and /health remain untouched.
        assert (await client.get("/docs")).status_code == 200
        assert (await client.get("/health")).status_code == 200


async def test_dashboard_hx_request_returns_fragment_while_boosted_returns_full_page(
    tmp_path: Path,
) -> None:
    """Edge 13.2: HX-Request swaps return partials, while hx-boost navigation returns full HTML."""
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        for path, marker in (
            ("/jobs", 'id="jobs-table-container"'),
            ("/documents", 'id="documents-table"'),
            ("/config", 'id="config-editor"'),
        ):
            full = await client.get(path)
            assert full.status_code == 200
            assert "<html" in full.text and marker in full.text

            boosted = await client.get(path, headers={"HX-Request": "true", "HX-Boosted": "true"})
            assert boosted.status_code == 200
            assert "<html" in boosted.text and marker in boosted.text

            partial = await client.get(path, headers={"HX-Request": "true"})
            assert partial.status_code == 200
            assert "<html" not in partial.text and marker in partial.text


async def test_dashboard_jobs_lifecycle_polling_and_cancel(tmp_path: Path) -> None:
    """Edge 13.3: active jobs emit 2s HTMX polling & Cancel; finished jobs stop polling; 409/404."""
    entered = asyncio.Event()
    release = asyncio.Event()

    class _GateEmbedder(FakeEmbedder):
        __config_model__ = FakeEmbedderConfig

        async def embed(self, texts: list[str]) -> list[Vector]:
            entered.set()
            await release.wait()
            return await super().embed(texts)

    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "sample.md").write_text("# Hello\n\nSome content.\n", encoding="utf-8")
    app = create_app(settings=settings, registry=_make_registry(embedder_cls=_GateEmbedder))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Unknown job -> 404
        assert (await client.get("/jobs/nonexistent")).status_code == 404

        # Start job via dashboard HTMX target
        start = await client.post(
            "/jobs",
            data={"allow_wipe": "false"},
            headers={"HX-Request": "true", "HX-Target": "jobs-table-container"},
        )
        assert start.status_code == 200
        assert 'hx-trigger="every 2s"' in start.text
        assert "Cancel" in start.text

        await asyncio.wait_for(entered.wait(), 5)
        jobs = (await client.get("/api/v1/jobs")).json()
        job_id = jobs[0]["id"]

        detail_active = await client.get(f"/jobs/{job_id}")
        assert detail_active.status_code == 200
        assert 'hx-trigger="every 2s"' in detail_active.text
        assert "Cancel Job" in detail_active.text

        # Let job finish
        release.set()
        done = await _wait_job(client, job_id)
        assert done["state"] == "succeeded"

        jobs_done = await client.get("/jobs")
        assert 'hx-trigger="every 2s"' not in jobs_done.text
        assert "+1 ~0" in jobs_done.text

        detail_done = await client.get(f"/jobs/{job_id}")
        assert 'hx-trigger="every 2s"' not in detail_done.text
        assert "Cancel Job" not in detail_done.text

        # Cancelling finished job returns 409
        cancel_finished = await client.post(
            f"/jobs/{job_id}/cancel",
            headers={"HX-Request": "true", "HX-Target": "job-detail-body"},
        )
        assert cancel_finished.status_code == 409
        assert "already finished" in cancel_finished.text

        # Start a second job and cancel it while active
        entered.clear()
        release.clear()
        (tmp_path / "docs" / "second.md").write_text("# Two\n\nMore content.\n", encoding="utf-8")
        redir = await client.post("/jobs", follow_redirects=False)
        assert redir.status_code == 303
        second_id = redir.headers["location"].rsplit("/", 1)[-1]
        await asyncio.wait_for(entered.wait(), 5)

        cancelled = await client.post(
            f"/jobs/{second_id}/cancel",
            headers={"HX-Request": "true", "HX-Target": "job-detail-body"},
        )
        assert cancelled.status_code == 200
        term = await _wait_job(client, second_id)
        assert term["state"] == "cancelled"


async def test_dashboard_multi_file_upload_and_single_ingest_job(tmp_path: Path) -> None:
    """Edge 13.4: multi-file upload saves valid files, isolates bad extensions, starts one job."""
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        # Empty upload rejected with 400
        empty = await client.post("/upload", headers={"HX-Request": "true"})
        assert empty.status_code == 400
        assert "Select at least one file" in empty.text

        # Mixed valid + disallowed extension in one batch with ingest=true
        resp = await client.post(
            "/upload",
            files=[
                ("files", ("first.md", b"# First\n\nAlpha.\n", "text/markdown")),
                ("files", ("second.md", b"# Second\n\nBeta.\n", "text/markdown")),
                ("files", ("bad.exe", b"MZ...", "application/octet-stream")),
            ],
            data={"ingest": "true"},
            headers={"HX-Request": "true"},
        )
        assert resp.status_code == 200
        assert "first.md" in resp.text and "Saved" in resp.text
        assert "second.md" in resp.text
        assert "bad.exe" in resp.text and "unsupported file extension" in resp.text

        jobs = (await client.get("/api/v1/jobs")).json()
        assert len(jobs) == 1
        done = await _wait_job(client, jobs[0]["id"])
        assert done["state"] == "succeeded"
        assert done["report"]["added"] == 2

        # Re-uploading identical content marks Already exists
        dup = await client.post(
            "/upload",
            files=[("files", ("first.md", b"# First\n\nAlpha.\n", "text/markdown"))],
            headers={"HX-Request": "true"},
        )
        assert dup.status_code == 200
        assert "Already exists" in dup.text


async def test_dashboard_documents_and_chunk_inspector_search_and_pagination(
    tmp_path: Path,
) -> None:
    """Edge 13.5: documents filter + chunk inspector search, section filter, and 50/page paging."""
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path, source_type="local", chunk_size=16, overlap=0)

    # Create a large doc that splits into >50 chunks across two sections.
    sec1_paras = "\n\n".join(
        f"Alpha paragraph {i} with enough distinct tokens to force splitting into its own chunk."
        for i in range(35)
    )
    sec2_paras = "\n\n".join(
        f"Beta paragraph {i} with needle_keyword and plenty of extra words for splitting."
        for i in range(35)
    )
    (tmp_path / "docs" / "big.md").write_text(
        f"# Intro\n\n{sec1_paras}\n\n# Deep Dive\n\n{sec2_paras}\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "small.md").write_text("# Small\n\nTiny note.\n", encoding="utf-8")

    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        assert (await _wait_job(client, j_id))["state"] == "succeeded"

        # /documents filtering
        all_docs = await client.get("/documents")
        assert all_docs.status_code == 200
        assert "big.md" in all_docs.text and "small.md" in all_docs.text

        filtered_docs = await client.get("/documents?q=small&status=committed")
        assert filtered_docs.status_code == 200
        assert "small.md" in filtered_docs.text
        assert "big.md" not in filtered_docs.text

        # Unknown doc -> 404
        assert (await client.get("/documents/missing-doc")).status_code == 404

        docs_api = (await client.get("/api/v1/docs")).json()
        big_doc = next(d for d in docs_api if d["path"].endswith("big.md"))
        assert big_doc["chunk_count"] > 50
        big_id = big_doc["doc_id"]

        # Page 1 has 50 chunks + Next link
        p1 = await client.get(f"/documents/{big_id}")
        assert p1.status_code == 200
        assert p1.text.count('class="chunk-card"') == 50
        assert "page 1 of 2" in p1.text
        assert f"/documents/{big_id}?page=2" in p1.text

        # Page 2 has remaining chunks + Previous link
        p2 = await client.get(f"/documents/{big_id}?page=2")
        assert p2.status_code == 200
        assert p2.text.count('class="chunk-card"') == big_doc["chunk_count"] - 50
        assert "page 2 of 2" in p2.text

        # Filter by section and search query
        sec_filtered = await client.get(f"/documents/{big_id}?section=Deep+Dive&q=needle_keyword")
        assert sec_filtered.status_code == 200
        assert "needle_keyword" in sec_filtered.text
        assert "Alpha paragraph" not in sec_filtered.text


async def test_dashboard_html_escapes_chunk_text_and_filenames_xss_safe(tmp_path: Path) -> None:
    """Edge 13.6: raw HTML/script tags in document content are escaped on render."""
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, _ = _make_settings(tmp_path, source_type="local")
    xss_payload = '<script>alert("xss")</script>'
    (tmp_path / "docs" / "xss.md").write_text(
        f"# Heading {xss_payload}\n\nBody {xss_payload} text.\n",
        encoding="utf-8",
    )
    app = create_app(settings=settings, registry=_make_registry(points))
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        assert (await _wait_job(client, j_id))["state"] == "succeeded"

        doc_id = (await client.get("/api/v1/docs")).json()[0]["doc_id"]
        page = await client.get(f"/documents/{doc_id}")
        assert page.status_code == 200
        assert xss_payload not in page.text
        assert "&lt;script&gt;alert(&#34;xss&#34;)&lt;/script&gt;" in page.text


async def test_dashboard_config_yaml_edit_guards_and_secret_preservation(tmp_path: Path) -> None:
    """Edge 13.7: /config masks secrets, preserves ********** on save, and enforces guards."""
    secret = "sk-super-secret-dashboard-999"
    embed_cfg = (
        f'embedder: {{type: openai, model: text-embedding-3-small, dim: 1536, api_key: "{secret}"}}'
    )
    settings, cfg_path = _make_settings(tmp_path, embedder_yaml=embed_cfg)
    original_yaml = cfg_path.read_text(encoding="utf-8")

    entered = asyncio.Event()
    release = asyncio.Event()

    class _GateEmbedder(FakeEmbedder):
        __config_model__ = FakeEmbedderConfig

        async def embed(self, texts: list[str]) -> list[Vector]:
            entered.set()
            await release.wait()
            return await super().embed(texts)

    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        get_cfg = await client.get("/config")
        assert get_cfg.status_code == 200
        assert secret not in get_cfg.text
        assert "**********" in get_cfg.text

        # Edit chunk_size while keeping masked ********** api_key
        raw_dumped = yaml.safe_load(
            yaml.safe_dump(app.state.runtime.settings.model_dump(mode="json"), sort_keys=False)
        )
        assert raw_dumped["pipeline"]["embedder"]["api_key"] == "**********"
        raw_dumped["pipeline"]["chunker"]["chunk_size"] = 512
        updated_yaml = yaml.safe_dump(raw_dumped, sort_keys=False)

        save_ok = await client.post(
            "/config",
            data={"config_yaml": updated_yaml},
            headers={"HX-Request": "true"},
        )
        assert save_ok.status_code == 200
        assert "validated and applied" in save_ok.text
        assert app.state.runtime.settings.pipeline.chunker.chunk_size == 512
        # Secret remained intact in memory!
        assert app.state.runtime.settings.pipeline.embedder.api_key.get_secret_value() == secret
        # config.yaml on disk was untouched
        assert cfg_path.read_text(encoding="utf-8") == original_yaml

        # Invalid YAML -> 400 and preserves submitted text
        bad_yaml_text = "pipeline: [\nunclosed"
        bad_yaml = await client.post(
            "/config",
            data={"config_yaml": bad_yaml_text},
            headers={"HX-Request": "true"},
        )
        assert bad_yaml.status_code == 400
        assert "Invalid YAML" in bad_yaml.text
        assert "unclosed" in bad_yaml.text

        # Invalid schema -> 422
        raw_bad_schema = yaml.safe_load(updated_yaml)
        raw_bad_schema["pipeline"]["chunker"]["chunk_size"] = -10
        bad_schema = await client.post(
            "/config",
            data={"config_yaml": yaml.safe_dump(raw_bad_schema, sort_keys=False)},
            headers={"HX-Request": "true"},
        )
        assert bad_schema.status_code == 422

        # Unregistered plugin -> 400
        app.state.runtime.registry._specs.pop(("chunker", "section"), None)
        raw_bad_plugin = yaml.safe_load(updated_yaml)
        raw_bad_plugin["pipeline"]["chunker"] = {
            "type": "section",
            "max_chunk_size": 512,
        }
        bad_plugin = await client.post(
            "/config",
            data={"config_yaml": yaml.safe_dump(raw_bad_plugin, sort_keys=False)},
            headers={"HX-Request": "true"},
        )
        assert bad_plugin.status_code == 400

    # Active job running -> 409 Conflict
    settings2, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "lock.md").write_text("# Lock\n\nHold job.\n", encoding="utf-8")
    app2 = create_app(settings=settings2, registry=_make_registry(embedder_cls=_GateEmbedder))
    async with (
        app2.router.lifespan_context(app2),
        httpx.AsyncClient(transport=ASGITransport(app=app2), base_url="http://test") as client2,
    ):
        j_id = (await client2.post("/api/v1/jobs")).json()["id"]
        await asyncio.wait_for(entered.wait(), 5)
        locked_yaml = yaml.safe_dump(app2.state.runtime.settings.model_dump(mode="json"))
        locked = await client2.post(
            "/config",
            data={"config_yaml": locked_yaml},
            headers={"HX-Request": "true"},
        )
        assert locked.status_code == 409
        assert "while a job is running" in locked.text
        release.set()
        await _wait_job(client2, j_id)


def test_preserve_masked_secrets_edge_cases(tmp_path: Path) -> None:
    """Switching plugin type does not carry over secrets; explicit values overwrite them."""
    settings, _ = _make_settings(
        tmp_path,
        embedder_yaml=(
            'embedder: {type: openai, model: text-embedding-3-small, dim: 1536, api_key: "sk-old"}'
        ),
    )
    dumped = settings.model_dump(mode="json")

    # Same type with ********** restores old secret
    restored = preserve_masked_secrets(settings, dumped)
    assert restored["pipeline"]["embedder"]["api_key"] == "sk-old"

    # Explicit new value overrides secret
    changed = settings.model_dump(mode="json")
    changed["pipeline"]["embedder"]["api_key"] = "sk-new"
    assert preserve_masked_secrets(settings, changed)["pipeline"]["embedder"]["api_key"] == "sk-new"

    # Explicit null clears secret
    cleared = settings.model_dump(mode="json")
    cleared["pipeline"]["embedder"]["api_key"] = None
    assert preserve_masked_secrets(settings, cleared)["pipeline"]["embedder"]["api_key"] is None

    # Different type does NOT carry over old secret
    switched = settings.model_dump(mode="json")
    switched["pipeline"]["embedder"] = {"type": "fake", "dim": 4, "api_key": "**********"}
    switched_result = preserve_masked_secrets(settings, switched)
    assert switched_result["pipeline"]["embedder"]["api_key"] == "**********"

    # Confirm SecretStr check works on Settings
    assert isinstance(settings.pipeline.embedder.api_key, SecretStr)


async def test_dashboard_plugins_page_lists_all_kinds_and_active_badges(tmp_path: Path) -> None:
    """Edge 13.8: /plugins renders all 8 plugin kinds and marks active pipeline plugins."""
    settings, _ = _make_settings(tmp_path)
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/plugins")
        assert resp.status_code == 200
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
            assert kind in resp.text
        assert "Active" in resp.text
        assert "chunk_size" in resp.text
        assert "qdrant" in resp.text


async def test_dashboard_logs_page_wires_sse_stream(tmp_path: Path) -> None:
    """Edge 13.9: /logs and /jobs/{id} embed the live SSE stream URL."""
    settings, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "log.md").write_text("# Log\n\nSSE wire.\n", encoding="utf-8")
    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        all_logs = await client.get("/logs")
        assert all_logs.status_code == 200
        assert 'data-stream-url="/api/v1/logs"' in all_logs.text

        j_id = (await client.post("/api/v1/jobs")).json()["id"]
        await _wait_job(client, j_id)

        run_logs = await client.get(f"/logs?run_id={j_id}")
        assert run_logs.status_code == 200
        assert f'data-stream-url="/api/v1/logs?run_id={j_id}"' in run_logs.text

        detail = await client.get(f"/jobs/{j_id}")
        assert detail.status_code == 200
        assert f'data-stream-url="/api/v1/logs?run_id={j_id}"' in detail.text


async def test_dashboard_settings_form_updates_semantic_chunker_and_openrouter_embedder(
    tmp_path: Path,
) -> None:
    """Interactive /settings tab switches to semantic chunking + OpenRouter with guards."""
    secret = "sk-or-secret-settings-123"
    settings, _ = _make_settings(
        tmp_path,
        embedder_yaml=(
            'embedder: {type: openrouter, model: "nvidia/nemotron-3.5-embed-1b:free", '
            f'dim: 2048, api_key: "{secret}"}}'
        ),
    )

    entered = asyncio.Event()
    release = asyncio.Event()

    class _GateEmbedder(FakeEmbedder):
        __config_model__ = FakeEmbedderConfig

        async def embed(self, texts: list[str]) -> list[Vector]:
            entered.set()
            await release.wait()
            return await super().embed(texts)

    app = create_app(settings=settings, registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        page = await client.get("/settings")
        assert page.status_code == 200
        assert secret not in page.text
        assert "nvidia/nemotron-3.5-embed-1b:free" in page.text
        assert "semantic (embedding similarity)" in page.text

        # Switch chunker to semantic while leaving openrouter_api_key blank to keep stored secret.
        saved = await client.post(
            "/settings",
            data={
                "source_type": "upload",
                "upload_dir": str(tmp_path / "docs"),
                "parser_type": "auto",
                "chunker_type": "semantic",
                "semantic_provider": "openrouter",
                "semantic_embed_model": "nvidia/nemotron-3.5-embed-1b:free",
                "semantic_max_chunk_size": "512",
                "semantic_similarity_threshold": "0.65",
                "embedder_type": "openrouter",
                "openrouter_model": "nvidia/nemotron-3.5-embed-1b:free",
                "openrouter_dim": "2048",
                "openrouter_base_url": "https://openrouter.ai/api/v1",
                "openrouter_api_key": "",
                "store_type": "fake",
                "state_path": str(tmp_path / "state.db"),
                "max_upload_mib": "100",
            },
            headers={"HX-Request": "true"},
        )
        assert saved.status_code == 200
        assert "Settings validated and applied" in saved.text
        assert app.state.runtime.settings.pipeline.chunker.type == "semantic"
        assert app.state.runtime.settings.pipeline.chunker.similarity_threshold == 0.65
        assert app.state.runtime.settings.pipeline.embedder.type == "openrouter"
        assert app.state.runtime.settings.pipeline.embedder.api_key.get_secret_value() == secret

        # Out-of-range similarity threshold -> 422
        bad = await client.post(
            "/settings",
            data={
                "source_type": "upload",
                "upload_dir": str(tmp_path / "docs"),
                "parser_type": "auto",
                "chunker_type": "semantic",
                "semantic_provider": "openrouter",
                "semantic_embed_model": "nvidia/nemotron-3.5-embed-1b:free",
                "semantic_max_chunk_size": "512",
                "semantic_similarity_threshold": "1.8",
                "embedder_type": "openrouter",
                "openrouter_model": "nvidia/nemotron-3.5-embed-1b:free",
                "openrouter_dim": "2048",
                "openrouter_base_url": "https://openrouter.ai/api/v1",
                "openrouter_api_key": "",
                "store_type": "fake",
                "state_path": str(tmp_path / "state.db"),
                "max_upload_mib": "100",
            },
            headers={"HX-Request": "true"},
        )
        assert bad.status_code == 422
        assert "similarity_threshold" in bad.text

    # Active job blocks /settings save with 409
    settings2, _ = _make_settings(tmp_path)
    (tmp_path / "docs" / "hold.md").write_text("# Hold\n\nBody.\n", encoding="utf-8")
    app2 = create_app(settings=settings2, registry=_make_registry(embedder_cls=_GateEmbedder))
    async with (
        app2.router.lifespan_context(app2),
        httpx.AsyncClient(transport=ASGITransport(app=app2), base_url="http://test") as client2,
    ):
        j_id = (await client2.post("/api/v1/jobs")).json()["id"]
        await asyncio.wait_for(entered.wait(), 5)
        locked = await client2.post(
            "/settings",
            data={
                "source_type": "upload",
                "upload_dir": str(tmp_path / "docs"),
                "parser_type": "auto",
                "chunker_type": "recursive",
                "recursive_chunk_size": "512",
                "recursive_overlap": "64",
                "embedder_type": "fake",
                "store_type": "fake",
                "state_path": str(tmp_path / "state.db"),
                "max_upload_mib": "100",
            },
            headers={"HX-Request": "true"},
        )
        assert locked.status_code == 409
        release.set()
        await _wait_job(client2, j_id)


def _group_tag(html: str, stage: str, value: str) -> str:
    match = re.search(
        rf'<div\b[^>]*data-stage-group="{re.escape(stage)}"[^>]*data-stage-value="{re.escape(value)}"[^>]*>',
        html,
    )
    assert match is not None, f"missing stage panel {stage}={value}"
    return match.group(0)


async def test_dashboard_settings_hides_inactive_stage_panels_server_side(tmp_path: Path) -> None:
    """Inactive stage panels are rendered with `hidden` in raw HTML so no clutter leaks."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
pipeline:
  source:   {{type: local, path: "{docs_dir}"}}
  parser:   {{type: auto}}
  metadata: {{type: default}}
  chunker:  {{type: recursive, chunk_size: 256, overlap: 32}}
  embedder: {{type: openrouter, model: "nvidia/nemotron-3.5-embed-1b:free", dim: 2048}}
  store:    {{type: qdrant, host: localhost, grpc_port: 6334, collection: openrag}}
state:
  path: "{tmp_path / "state.db"}"
""",
        encoding="utf-8",
    )
    app = create_app(settings=load_settings(cfg_path), registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/settings")
        assert resp.status_code == 200
        assert " hidden" not in _group_tag(resp.text, "store", "qdrant")
        for inactive_store in ("pinecone", "chroma", "pgvector", "weaviate", "milvus", "lancedb"):
            assert " hidden" in _group_tag(resp.text, "store", inactive_store)
        assert " hidden" not in _group_tag(resp.text, "chunker", "recursive")
        for inactive_chunker in ("fixed", "section", "semantic"):
            assert " hidden" in _group_tag(resp.text, "chunker", inactive_chunker)
        assert " hidden" not in _group_tag(resp.text, "embedder", "openrouter")
        for inactive_emb in ("ollama", "openai"):
            assert " hidden" in _group_tag(resp.text, "embedder", inactive_emb)


async def test_dashboard_settings_pinecone_cloud_switch_and_validation(tmp_path: Path) -> None:
    """Selecting Pinecone switches to cloud settings (no localhost), validates key, and keeps it."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
pipeline:
  source:   {{type: local, path: "{docs_dir}"}}
  parser:   {{type: auto}}
  metadata: {{type: default}}
  chunker:  {{type: recursive, chunk_size: 256, overlap: 32}}
  embedder: {{type: openrouter, model: "nvidia/nemotron-3.5-embed-1b:free", dim: 2048}}
  store:    {{type: qdrant, host: localhost, grpc_port: 6334, collection: openrag}}
state:
  path: "{tmp_path / "state.db"}"
""",
        encoding="utf-8",
    )
    app = create_app(settings=load_settings(cfg_path), registry=_make_registry())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        missing_key = await client.post(
            "/settings",
            data={
                "source_type": "local",
                "local_path": str(docs_dir),
                "parser_type": "auto",
                "chunker_type": "recursive",
                "recursive_chunk_size": "256",
                "recursive_overlap": "32",
                "embedder_type": "openrouter",
                "openrouter_model": "nvidia/nemotron-3.5-embed-1b:free",
                "openrouter_dim": "2048",
                "store_type": "pinecone",
                "pinecone_index_name": "my-docs",
                "pinecone_namespace": "prod",
                "pinecone_cloud": "aws",
                "pinecone_region": "us-east-1",
                "pinecone_api_key": "",
                "state_path": str(tmp_path / "state.db"),
                "max_upload_mib": "100",
            },
            headers={"HX-Request": "true"},
        )
        assert missing_key.status_code == 422
        assert "Pinecone API Key is required" in missing_key.text

        pc_key = "pcsk-cloud-secret-777"
        saved = await client.post(
            "/settings",
            data={
                "source_type": "local",
                "local_path": str(docs_dir),
                "parser_type": "auto",
                "chunker_type": "recursive",
                "recursive_chunk_size": "256",
                "recursive_overlap": "32",
                "embedder_type": "openrouter",
                "openrouter_model": "nvidia/nemotron-3.5-embed-1b:free",
                "openrouter_dim": "2048",
                "store_type": "pinecone",
                "pinecone_index_name": "my-docs",
                "pinecone_namespace": "prod",
                "pinecone_cloud": "gcp",
                "pinecone_region": "us-central1",
                "pinecone_api_key": pc_key,
                "pinecone_host": "",
                "state_path": str(tmp_path / "state.db"),
                "max_upload_mib": "100",
            },
            headers={"HX-Request": "true"},
        )
        assert saved.status_code == 200
        assert "Settings validated and applied" in saved.text
        assert pc_key not in saved.text
        assert " hidden" not in _group_tag(saved.text, "store", "pinecone")
        assert " hidden" in _group_tag(saved.text, "store", "qdrant")
        assert "Cloud Serverless" in saved.text

        store = app.state.runtime.settings.pipeline.store
        assert isinstance(store, PineconeStoreConfig)
        assert store.index_name == "my-docs"
        assert store.namespace == "prod"
        assert store.cloud == "gcp"
        assert store.region == "us-central1"
        assert store.host is None
        assert store.api_key.get_secret_value() == pc_key

        # Re-saving with blank pinecone_api_key keeps the stored key intact.
        resaved = await client.post(
            "/settings",
            data={
                "source_type": "local",
                "local_path": str(docs_dir),
                "parser_type": "auto",
                "chunker_type": "recursive",
                "recursive_chunk_size": "256",
                "recursive_overlap": "32",
                "embedder_type": "openrouter",
                "openrouter_model": "nvidia/nemotron-3.5-embed-1b:free",
                "openrouter_dim": "2048",
                "store_type": "pinecone",
                "pinecone_index_name": "my-docs-v2",
                "pinecone_namespace": "prod",
                "pinecone_cloud": "aws",
                "pinecone_region": "us-east-1",
                "pinecone_api_key": "",
                "state_path": str(tmp_path / "state.db"),
                "max_upload_mib": "100",
            },
            headers={"HX-Request": "true"},
        )
        assert resaved.status_code == 200
        store2 = app.state.runtime.settings.pipeline.store
        assert isinstance(store2, PineconeStoreConfig)
        assert store2.index_name == "my-docs-v2"
        assert store2.api_key.get_secret_value() == pc_key


async def test_dashboard_settings_switches_all_chunkers_embedders_and_stores(
    tmp_path: Path,
) -> None:
    """Switching across chunkers, embedders, and vector stores updates settings cleanly."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    settings, _ = _make_settings(tmp_path, source_type="local")
    app = create_app(settings=settings, registry=_make_registry())
    base = {
        "source_type": "local",
        "local_path": str(docs_dir),
        "parser_type": "auto",
        "state_path": str(tmp_path / "state.db"),
        "max_upload_mib": "50",
    }

    combos: list[dict[str, str]] = [
        {
            "chunker_type": "fixed",
            "fixed_chunk_size": "400",
            "fixed_overlap": "40",
            "embedder_type": "ollama",
            "ollama_host": "http://localhost:11434",
            "ollama_model": "nomic-embed-text",
            "ollama_dim": "768",
            "store_type": "chroma",
            "chroma_collection": "openrag",
            "chroma_path": str(tmp_path / "chroma"),
            "chroma_host": "",
            "chroma_port": "8000",
        },
        {
            "chunker_type": "section",
            "section_max_chunk_size": "800",
            "embedder_type": "openai",
            "openai_model": "text-embedding-3-small",
            "openai_dim": "1536",
            "openai_base_url": "",
            "openai_api_key": "sk-test-openai",
            "store_type": "milvus",
            "milvus_uri": str(tmp_path / "milvus.db"),
            "milvus_collection": "openrag",
            "milvus_token": "",
        },
        {
            "chunker_type": "semantic",
            "semantic_provider": "ollama",
            "semantic_embed_model": "nomic-embed-text",
            "semantic_max_chunk_size": "600",
            "semantic_similarity_threshold": "0.7",
            "embedder_type": "openrouter",
            "openrouter_model": "nvidia/nemotron-3.5-embed-1b:free",
            "openrouter_dim": "2048",
            "store_type": "lancedb",
            "lancedb_uri": str(tmp_path / "lancedb"),
            "lancedb_collection": "openrag",
            "lancedb_region": "",
            "lancedb_api_key": "",
        },
    ]

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client,
    ):
        for combo in combos:
            resp = await client.post(
                "/settings",
                data={**base, **combo},
                headers={"HX-Request": "true"},
            )
            assert resp.status_code == 200, resp.text
            p = app.state.runtime.settings.pipeline
            assert p.chunker.type == combo["chunker_type"]
            assert p.embedder.type == combo["embedder_type"]
            assert p.store.type == combo["store_type"]
