"""Offline integration tests for Playground, Evaluation Studio, Clean API, and UI parity."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
from httpx import ASGITransport

from open_rag.api import create_app
from open_rag.config.models import FakeStoreConfig
from open_rag.config.settings import Settings, load_settings
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import FakeVectorStore, register_fakes


def _make_registry(
    shared_points: dict[str, tuple[list[float], dict[str, Any]]] | None = None,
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
    return reg


def _make_settings(tmp_path: Path) -> tuple[Settings, Path]:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "state.db"
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
pipeline:
  source:   {{type: local, path: "{docs_dir}"}}
  parser:   {{type: auto}}
  metadata: {{type: default, tags: ["initial"]}}
  chunker:  {{type: recursive, chunk_size: 128, overlap: 16}}
  embedder: {{type: fake, dim: 4}}
  store:    {{type: fake}}
state:
  path: "{db_path}"
""",
        encoding="utf-8",
    )
    return load_settings(cfg_path), docs_dir


async def _wait_ingest(client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["state"] in ("succeeded", "failed", "cancelled"):
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"ingest job {job_id} did not finish")


async def _wait_eval(client: httpx.AsyncClient, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        resp = await client.get(f"/api/v1/eval/runs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["state"] in ("succeeded", "failed"):
            return data
        await asyncio.sleep(0.05)
    raise AssertionError(f"eval job {job_id} did not finish")


async def test_clean_api_and_dashboard_parity(tmp_path: Path) -> None:
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, docs_dir = _make_settings(tmp_path)
    (docs_dir / "guide.md").write_text(
        "# Guide\n\nIncremental indexing works cleanly.\n", encoding="utf-8"
    )
    app = create_app(settings=settings, registry=_make_registry(points))

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Ingest once
            job = (await client.post("/api/v1/jobs")).json()
            done = await _wait_ingest(client, job["id"])
            assert done["state"] == "succeeded"

            # Inject an orphan vector directly into the fake store
            points["orphan-chunk-id"] = ([0.5, 0.5, 0.5, 0.5], {"doc_id": "missing"})
            clean_resp = await client.post("/api/v1/clean")
            assert clean_resp.status_code == 200
            clean_data = clean_resp.json()
            assert clean_data["ok"] is True
            assert clean_data["orphans_deleted"] == 1
            assert "orphan-chunk-id" not in points

            # Dashboard Overview displays state path, collection, and Run Clean button
            ov = await client.get("/")
            assert ov.status_code == 200
            assert "Run Clean" in ov.text
            assert "/playground" in ov.text
            assert "/eval" in ov.text

            # HTMX clean action from Overview
            ov_clean = await client.post("/clean", headers={"HX-Request": "true"})
            assert ov_clean.status_code == 200
            assert "Janitor clean finished" in ov_clean.text

            # Settings metadata tags round-trip
            s_get = await client.get("/settings")
            assert s_get.status_code == 200
            assert 'value="initial"' in s_get.text


async def test_playground_live_query_and_chunk_sandbox(tmp_path: Path) -> None:
    points: dict[str, tuple[list[float], dict[str, Any]]] = {}
    settings, docs_dir = _make_settings(tmp_path)
    (docs_dir / "architecture.md").write_text(
        "# Architecture\n\nOpenRAG uses two-level SHA-256 hashing for incremental indexing.\n\n"
        "## Tables\n\n| Stage | Plugin |\n|---|---|\n| Store | Qdrant |\n",
        encoding="utf-8",
    )
    app = create_app(settings=settings, registry=_make_registry(points))

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            job = (await client.post("/api/v1/jobs")).json()
            done = await _wait_ingest(client, job["id"])
            assert done["state"] == "succeeded"
            initial_points = dict(points)

            # 1. Live retrieval API query
            q_resp = await client.post(
                "/api/v1/playground/query",
                json={"query": "two-level hashing", "top_k": 3, "token_budget": 256},
            )
            assert q_resp.status_code == 200
            q_data = q_resp.json()
            assert len(q_data["hits"]) >= 1
            assert q_data["hits"][0]["rank"] == 1
            assert 0.0 <= q_data["hits"][0]["score"] <= 1.0
            assert "OpenRAG" in q_data["hits"][0]["text"] or "Stage" in q_data["hits"][0]["text"]

            # 2. In-memory chunking sandbox (text mode + query ranking) — zero side effects
            sample_md = (
                "# Heading\n\nFirst paragraph.\n\n"
                "```python\nprint('hi')\n```\n\n"
                "| A | B |\n|---|---|\n| 1 | 2 |\n"
            )
            ch_resp = await client.post(
                "/api/v1/playground/chunk",
                json={
                    "input_mode": "text",
                    "text": sample_md,
                    "chunkers": ["recursive", "section"],
                    "chunk_sizes": [64],
                    "query": "print hi",
                    "top_k": 2,
                },
            )
            assert ch_resp.status_code == 200
            ch_data = ch_resp.json()
            assert ch_data["parsed_docs"] == 1
            assert len(ch_data["setups"]) == 2
            assert ch_data["setups"][0]["num_chunks"] >= 1
            assert len(ch_data["setups"][0]["rankings"]) == 1
            assert points == initial_points  # zero writes to vector store

            # 3. Source-folder dry-run mode
            src_resp = await client.post(
                "/api/v1/playground/chunk",
                json={"input_mode": "source", "chunkers": ["section"], "chunk_sizes": [128]},
            )
            assert src_resp.status_code == 200
            assert src_resp.json()["parsed_docs"] == 1

            # 4. In-memory file upload chunk test
            up_resp = await client.post(
                "/api/v1/playground/chunk-upload",
                files={
                    "file": ("sample.md", b"# Hello\n\nUploaded test content.\n", "text/markdown")
                },
                data={"chunkers": "recursive", "chunk_sizes": "64"},
            )
            assert up_resp.status_code == 200
            assert up_resp.json()["parsed_docs"] == 1

            # 5. Dashboard Playground pages & HTMX actions
            pg_query_page = await client.get("/playground?tab=query")
            assert pg_query_page.status_code == 200
            assert "Query Indexed Chunks" in pg_query_page.text

            pg_query_post = await client.post(
                "/playground/query",
                data={"query": "incremental indexing", "top_k": "3"},
                headers={"HX-Request": "true"},
            )
            assert pg_query_post.status_code == 200
            assert "Retrieved Chunks" in pg_query_post.text

            pg_chunk_page = await client.get("/playground?tab=chunk")
            assert pg_chunk_page.status_code == 200
            assert "Chunking Sandbox" in pg_chunk_page.text

            pg_chunk_post = await client.post(
                "/playground/chunk",
                data={
                    "input_mode": "text",
                    "text_format": "markdown",
                    "text": "# Demo\n\nTesting chunk boundaries in UI.\n",
                    "chunkers": ["recursive", "section"],
                    "chunk_sizes": "64",
                },
                headers={"HX-Request": "true"},
            )
            assert pg_chunk_post.status_code == 200
            assert "Chunking Comparison Summary" in pg_chunk_post.text
            assert "recursive@64" in pg_chunk_post.text
            assert "section@64" in pg_chunk_post.text


async def test_eval_studio_api_and_dashboard_end_to_end(tmp_path: Path) -> None:
    settings, docs_dir = _make_settings(tmp_path)
    (docs_dir / "policy.md").write_text(
        "# Refund Policy\n\nCustomers may request a full refund within 30 days of purchase.\n\n"
        "## Support Hours\n\nSupport operates Monday through Friday from 9am to 5pm UTC.\n",
        encoding="utf-8",
    )
    app = create_app(settings=settings, registry=_make_registry())

    refund_quote = "Customers may request a full refund within 30 days of purchase."
    golden_lines = "\n".join(
        [
            json.dumps(
                {
                    "id": "q1",
                    "query": "How many days do customers have to request a refund?",
                    "query_class": "factual",
                    "evidence": [{"source": "policy.md", "quote": refund_quote}],
                    "status": "reviewed",
                }
            ),
            json.dumps(
                {
                    "id": "q2",
                    "query": "When does support operate?",
                    "query_class": "factual",
                    "evidence": [
                        {
                            "source": "policy.md",
                            "quote": "Support operates Monday through Friday from 9am to 5pm UTC.",
                        }
                    ],
                    "status": "draft",
                }
            ),
        ]
    )

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Upload golden JSONL dataset
            up = await client.post(
                "/api/v1/eval/datasets/upload",
                files={"file": ("golden.jsonl", golden_lines.encode("utf-8"), "application/jsonl")},
            )
            assert up.status_code == 201
            summary = up.json()
            assert summary["total_cases"] == 2
            assert summary["reviewed_cases"] == 1
            assert summary["draft_cases"] == 1

            # 2. Validate dataset against corpus
            val = await client.post("/api/v1/eval/validate", json={"dataset": "golden.jsonl"})
            assert val.status_code == 200
            assert val.json()["ok"] is True
            assert val.json()["valid_cases"] == 2

            # 3. Approve draft case -> reviewed
            patch = await client.patch(
                "/api/v1/eval/datasets/golden.jsonl/cases/q2",
                json={"status": "reviewed"},
            )
            assert patch.status_code == 200
            assert all(c["status"] == "reviewed" for c in patch.json()["cases"])

            # 4. Run evaluation sweep #1 (recursive)
            r1 = await client.post(
                "/api/v1/eval/runs",
                json={
                    "dataset": "golden.jsonl",
                    "chunkers": ["recursive"],
                    "chunk_sizes": [64],
                    "token_budget": 256,
                    "k_values": [1, 3],
                    "bootstrap_samples": 20,
                },
            )
            assert r1.status_code == 202
            job1 = await _wait_eval(client, r1.json()["id"])
            assert job1["state"] == "succeeded", job1
            rep1_id = job1["report_id"]
            assert rep1_id is not None

            # 5. Run evaluation sweep #2 (section)
            r2 = await client.post(
                "/api/v1/eval/runs",
                json={
                    "dataset": "golden.jsonl",
                    "chunkers": ["section"],
                    "chunk_sizes": [64],
                    "token_budget": 256,
                    "k_values": [1, 3],
                    "bootstrap_samples": 20,
                },
            )
            assert r2.status_code == 202
            job2 = await _wait_eval(client, r2.json()["id"])
            assert job2["state"] == "succeeded", job2
            rep2_id = job2["report_id"]
            assert rep2_id is not None

            # 6. Export Markdown & JSON reports
            md = await client.get(f"/api/v1/eval/reports/{rep1_id}/export?format=markdown")
            assert md.status_code == 200
            assert "recursive@64" in md.text

            js = await client.get(f"/api/v1/eval/reports/{rep1_id}/export?format=json")
            assert js.status_code == 200
            assert js.json()["report_id"] == rep1_id

            # 7. Compare reports A vs B
            cmp = await client.post(
                "/api/v1/eval/compare",
                json={"report_a": rep1_id, "report_b": rep2_id},
            )
            assert cmp.status_code == 200
            assert len(cmp.json()["comparisons"]) >= 1

            # 8. Dashboard /eval tabs render cleanly
            for tab in ("datasets", "run", "reports"):
                page = await client.get(f"/eval?tab={tab}")
                assert page.status_code == 200
                assert "Evaluation Studio" in page.text

            # 9. Dashboard upload + compare HTMX actions
            ds_up_ui = await client.post(
                "/eval/datasets/upload",
                files={
                    "file": ("ui_golden.jsonl", golden_lines.encode("utf-8"), "application/jsonl")
                },
                headers={"HX-Request": "true"},
            )
            assert ds_up_ui.status_code == 200
            assert "Uploaded ui_golden.jsonl" in ds_up_ui.text

            cmp_ui = await client.post(
                "/eval/compare",
                data={"report_a": rep1_id, "report_b": rep2_id},
                headers={"HX-Request": "true"},
            )
            assert cmp_ui.status_code == 200
            assert "Comparing" in cmp_ui.text
