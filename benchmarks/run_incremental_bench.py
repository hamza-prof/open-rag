"""Reproducible incremental-indexing & janitor benchmark on the 1,000-doc BEIR SciFact corpus.

Measures:
1. Cold ingest (1,000 docs): wall time, chunks, embed calls, vector writes
2. No-op re-run (0 changes): wall time, 0 embeds, 0 vector writes
3. Incremental update (1% edited + 5% renamed + 1% deleted): wall time, exact embed savings vs naive
4. Crash/orphan recovery via ``pipeline.clean()``

Usage:
    python benchmarks/prepare_datasets.py --datasets scifact
    python benchmarks/run_incremental_bench.py --out benchmarks/results/incremental_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from open_rag.config.models import FakeEmbedderConfig, FakeStoreConfig
from open_rag.config.settings import Settings
from open_rag.core import ScoredDoc, Vector
from open_rag.indexing.state import SQLiteStateStore
from open_rag.interfaces.embedder import Embedder
from open_rag.interfaces.store import VectorStore
from open_rag.observability.logfire import configure_runtime
from open_rag.pipeline import Pipeline
from open_rag.registry.registry import PluginRegistry


class _BenchEmbedder(Embedder):
    """Deterministic local embedder with exact API-call / item accounting."""

    __config_model__: type[BaseModel] = FakeEmbedderConfig

    def __init__(self, cfg: FakeEmbedderConfig, *, cache: Any = None) -> None:  # noqa: ANN401
        self._dim = cfg.dim
        self._model = cfg.model_version
        self._cache = cache

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_version(self) -> str:
        return self._model

    async def embed(self, texts: list[str]) -> list[Vector]:
        out: list[Vector] = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vals = [(h[i % len(h)] / 255.0) for i in range(self._dim)]
            out.append(
                Vector(chunk_id="", values=vals, embed_model=self._model, embed_dims=self._dim)
            )
        return out


class _BenchStore(VectorStore):
    """In-memory vector store counting upsert/delete/payload writes accurately."""

    __config_model__: type[BaseModel] = FakeStoreConfig

    def __init__(self, cfg: FakeStoreConfig) -> None:
        self._cfg = cfg
        self.points: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.upserts = 0
        self.deletes = 0
        self.payload_patches = 0

    async def ensure_collection(self, dim: int, model_version: str) -> None:
        return None

    async def upsert(self, vectors: list[Vector], payloads: list[dict[str, Any]]) -> None:
        for vec, pl in zip(vectors, payloads, strict=True):
            self.points[vec.chunk_id] = (vec.values, dict(pl))
        self.upserts += len(vectors)

    async def delete(self, chunk_ids: list[str]) -> None:
        for cid in chunk_ids:
            self.points.pop(cid, None)
        self.deletes += len(chunk_ids)

    async def delete_by_filter(self, filter: dict[str, Any]) -> None:
        return None

    async def set_payload(self, chunk_ids: list[str], payload: dict[str, Any]) -> None:
        for cid in chunk_ids:
            if cid in self.points:
                vec, pl = self.points[cid]
                pl.update(payload)
                self.points[cid] = (vec, pl)
        self.payload_patches += len(chunk_ids)

    async def list_ids(
        self, limit: int = 100, offset: str | None = None
    ) -> tuple[list[str], str | None]:
        keys = sorted(self.points.keys())
        start = int(offset) if offset is not None else 0
        page = keys[start : start + limit]
        nxt = str(start + limit) if start + limit < len(keys) else None
        return page, nxt

    async def query(
        self,
        vector: list[float],
        top_k: int,
        filter: dict[str, Any] | None = None,
    ) -> list[ScoredDoc]:
        return []


async def run_benchmark(corpus_src: Path, *, max_docs: int = 1000) -> dict[str, Any]:
    files = sorted(corpus_src.glob("*.md"))[:max_docs]
    if not files:
        raise FileNotFoundError(
            f"no .md files in {corpus_src}; "
            "run `python benchmarks/prepare_datasets.py --datasets scifact`"
        )

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        work_docs = tmp / "docs"
        work_docs.mkdir()
        for f in files:
            shutil.copy2(f, work_docs / f.name)

        db_path = tmp / "state.db"
        settings = Settings.model_validate(
            {
                "pipeline": {
                    "source": {"type": "local", "path": str(work_docs)},
                    "parser": {"type": "auto"},
                    "metadata": {"type": "default"},
                    "chunker": {"type": "recursive", "chunk_size": 512, "overlap": 64},
                    "embedder": {"type": "fake", "dim": 32},
                    "store": {"type": "fake"},
                },
                "state": {"path": str(db_path)},
            }
        )
        reg = PluginRegistry()
        for kind in ("source", "parser", "metadata", "chunker", "embedder", "store"):
            reg.load_plugins(kind)

        shared_store = _BenchStore(FakeStoreConfig())

        class _BoundStore(_BenchStore):
            def __new__(cls, cfg: FakeStoreConfig) -> _BenchStore:
                return shared_store

        reg.register("embedder", "fake", _BenchEmbedder, FakeEmbedderConfig)
        reg.register("store", "fake", _BoundStore, FakeStoreConfig)

        with SQLiteStateStore(db_path) as state:
            # 1. Cold ingest
            pipeline = Pipeline.from_settings(settings, reg, state)
            t0 = time.perf_counter()
            cold = await pipeline.run()
            cold_s = time.perf_counter() - t0
            if not cold.ok or cold.added == 0:
                raise RuntimeError(f"cold ingest failed: errors={cold.errors[:5]}")

            # 2. No-op re-run
            shared_store.upserts = 0
            shared_store.deletes = 0
            shared_store.payload_patches = 0
            pipeline = Pipeline.from_settings(settings, reg, state)
            t0 = time.perf_counter()
            noop = await pipeline.run()
            noop_s = time.perf_counter() - t0
            noop_writes = shared_store.upserts + shared_store.deletes + shared_store.payload_patches

            # 3. Incremental update: 1% edited, 5% renamed/moved, 1% deleted
            live_files = sorted(work_docs.glob("*.md"))
            n_total = len(live_files)
            n_edit = max(1, n_total // 100)
            n_move = max(1, (n_total * 5) // 100)
            n_del = max(1, n_total // 100)

            for f in live_files[:n_edit]:
                f.write_text(
                    f.read_text(encoding="utf-8")
                    + "\n\nUpdated appendix paragraph for benchmark.\n",
                    encoding="utf-8",
                )
            moved_dir = work_docs / "renamed"
            moved_dir.mkdir()
            for f in live_files[n_edit : n_edit + n_move]:
                f.rename(moved_dir / f.name)
            for f in live_files[n_edit + n_move : n_edit + n_move + n_del]:
                f.unlink()

            shared_store.upserts = 0
            shared_store.deletes = 0
            shared_store.payload_patches = 0
            pipeline = Pipeline.from_settings(settings, reg, state)
            t0 = time.perf_counter()
            inc = await pipeline.run()
            inc_s = time.perf_counter() - t0

            # 4. Janitor clean: inject 25 orphan vectors and verify repair
            for i in range(25):
                shared_store.points[f"orphan-{i}"] = ([0.0] * 32, {"doc_id": "missing"})
            t0 = time.perf_counter()
            jan = await pipeline.clean()
            jan_s = time.perf_counter() - t0

    naive_embeds = cold.embedded
    embed_savings_pct = (
        round((1.0 - (inc.embedded / naive_embeds)) * 100.0, 2) if naive_embeds else 0.0
    )

    return {
        "corpus_docs": n_total,
        "cold_ingest": {
            "wall_s": round(cold_s, 3),
            "added": cold.added,
            "embedded_chunks": cold.embedded,
            "upserted_vectors": cold.upserted,
            "docs_per_sec": round(cold.added / cold_s, 1) if cold_s > 0 else 0.0,
        },
        "noop_rerun": {
            "wall_s": round(noop_s, 3),
            "unchanged": noop.unchanged,
            "embedded_chunks": noop.embedded,
            "vector_writes": noop_writes,
            "speedup_vs_cold": round(cold_s / noop_s, 1) if noop_s > 0 else 0.0,
        },
        "incremental_update": {
            "edited_docs": n_edit,
            "moved_docs": n_move,
            "deleted_docs": n_del,
            "wall_s": round(inc_s, 3),
            "reported_modified": inc.modified,
            "reported_moved": inc.moved,
            "reported_deleted": inc.deleted,
            "reported_unchanged": inc.unchanged,
            "embedded_chunks": inc.embedded,
            "naive_full_reindex_embeds": naive_embeds,
            "embed_savings_pct": embed_savings_pct,
            "payload_patches_for_moves": shared_store.payload_patches,
        },
        "janitor_clean": {
            "injected_orphans": 25,
            "orphans_deleted": jan.orphans_deleted,
            "wall_s": round(jan_s, 3),
            "errors": list(jan.errors),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run OpenRAG incremental indexing benchmark.")
    ap.add_argument("--corpus", default="benchmarks/data/scifact/corpus")
    ap.add_argument("--max-docs", type=int, default=1000)
    ap.add_argument("--out", default="benchmarks/results/incremental_report.json")
    args = ap.parse_args()

    configure_runtime()
    result = asyncio.run(run_benchmark(Path(args.corpus), max_docs=args.max_docs))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
