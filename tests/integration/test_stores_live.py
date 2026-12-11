"""Opt-in live integration tests for real VectorStore backends (Stage 2.4).

Exercises the full shared ``StoreContract`` against real local/embedded SDKs (Chroma, LanceDB,
Milvus Lite) and Docker-backed stores (pgvector, Weaviate) when their optional SDKs and services
are available. Every test skips cleanly when its SDK or container is absent.

Run explicitly:
    pytest tests/integration/test_stores_live.py -m live_stores
"""

from __future__ import annotations

import importlib.util
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic import SecretStr

from open_rag.config.models import (
    ChromaStoreConfig,
    LanceDBStoreConfig,
    MilvusStoreConfig,
    PgVectorStoreConfig,
    WeaviateStoreConfig,
)
from open_rag.core import Vector
from open_rag.stores.chroma import ChromaVectorStore
from open_rag.stores.lancedb import LanceDBVectorStore
from open_rag.stores.milvus import MilvusVectorStore
from open_rag.stores.pgvector import PgVectorStore
from open_rag.stores.weaviate import WeaviateVectorStore
from tests.contracts.test_store_contract import StoreContract

pytestmark = [pytest.mark.live_stores, pytest.mark.integration]


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class _LiveStoreContract(StoreContract):
    """Shared live contract base matching ``ensure_collection(4, 'm:0.1')``."""

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


class TestChromaLiveContract(_LiveStoreContract):
    @pytest.fixture
    async def store(self, tmp_path: Path) -> AsyncIterator[ChromaVectorStore]:
        if not _has_module("chromadb"):
            pytest.skip("chromadb not installed")
        cfg = ChromaStoreConfig(
            collection=f"live_{uuid.uuid4().hex[:10]}",
            path=str(tmp_path / "chroma"),
        )
        yield ChromaVectorStore(cfg)


class TestLanceDBLiveContract(_LiveStoreContract):
    @pytest.fixture
    async def store(self, tmp_path: Path) -> AsyncIterator[LanceDBVectorStore]:
        if not (_has_module("lancedb") and _has_module("pyarrow")):
            pytest.skip("lancedb/pyarrow not installed")
        cfg = LanceDBStoreConfig(
            collection=f"live_{uuid.uuid4().hex[:10]}",
            uri=str(tmp_path / "lancedb"),
        )
        yield LanceDBVectorStore(cfg)


class TestMilvusLiteLiveContract(_LiveStoreContract):
    @pytest.fixture
    async def store(self, tmp_path: Path) -> AsyncIterator[MilvusVectorStore]:
        if not _has_module("pymilvus"):
            pytest.skip("pymilvus not installed")
        cfg = MilvusStoreConfig(
            collection=f"live_{uuid.uuid4().hex[:10]}",
            uri=str(tmp_path / "milvus.db"),
        )
        s = MilvusVectorStore(cfg)
        yield s
        if getattr(s, "_client", None) is not None:
            s._client.close()


class TestPgVectorLiveContract(_LiveStoreContract):
    @pytest.fixture
    async def store(self) -> AsyncIterator[PgVectorStore]:
        dsn = os.environ.get("OPENRAG_TEST_PGVECTOR_DSN")
        if not dsn:
            pytest.skip("OPENRAG_TEST_PGVECTOR_DSN not set")
        if not (_has_module("psycopg") and _has_module("pgvector")):
            pytest.skip("psycopg/pgvector not installed")
        cfg = PgVectorStoreConfig(
            dsn=SecretStr(dsn),
            collection=f"live_{uuid.uuid4().hex[:10]}",
        )
        s = PgVectorStore(cfg)
        yield s
        await s.delete_by_filter(None)


class TestWeaviateLiveContract(_LiveStoreContract):
    @pytest.fixture
    async def store(self) -> AsyncIterator[WeaviateVectorStore]:
        url = os.environ.get("OPENRAG_TEST_WEAVIATE_URL")
        if not url:
            pytest.skip("OPENRAG_TEST_WEAVIATE_URL not set")
        if not _has_module("weaviate"):
            pytest.skip("weaviate-client not installed")
        grpc_port = int(os.environ.get("OPENRAG_TEST_WEAVIATE_GRPC_PORT", "50051"))
        cfg = WeaviateStoreConfig(
            url=url,
            grpc_port=grpc_port,
            collection=f"Live{uuid.uuid4().hex[:10]}",
        )
        s = WeaviateVectorStore(cfg)
        yield s
        await s.delete_by_filter(None)
        if getattr(s, "_client", None) is not None:
            await s._client.close()
