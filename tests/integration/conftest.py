"""Integration fixtures (M9) — a real Qdrant in a container, one per session.

The container is **sync** and session-scoped; every async client fixture is
**function-scoped ON PURPOSE**: grpc.aio channels bind to the loop that created them, and
pyproject pins ``asyncio_default_fixture_loop_scope = "function"`` — a session-scoped async
client would hand test 2+ a channel from test 1's ("different") loop. Per-test collection
names keep tests from interfering; CI (no docker) skips cleanly.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Iterator

import pytest
from testcontainers.qdrant import QdrantContainer

from open_rag.config.models import QdrantStoreConfig
from open_rag.stores.qdrant import QdrantVectorStore

_IMAGE = "qdrant/qdrant:v1.16.2"  # matches docker-compose; client 1.18 warns benignly


@pytest.fixture(scope="session")
def qdrant_container() -> Iterator[object]:
    try:
        container = QdrantContainer(_IMAGE)
        container.start()
    except Exception as exc:  # docker unavailable — the CI norm  # pragma: no cover
        pytest.skip(f"Qdrant/docker unavailable: {exc}")
    yield container
    container.stop()


@pytest.fixture
def qdrant_config(qdrant_container) -> QdrantStoreConfig:  # noqa: ANN202
    return QdrantStoreConfig(
        host=qdrant_container.get_container_host_ip(),
        grpc_port=int(qdrant_container.get_exposed_port(6334)),
        collection=f"m9-{uuid.uuid4().hex[:12]}",  # per-test: no cross-test interference
    )


@pytest.fixture
async def qdrant_client(qdrant_container):  # noqa: ANN202
    from qdrant_client import AsyncQdrantClient

    client = qdrant_container.get_async_client(check_compatibility=False)
    yield client
    await client.close()


@pytest.fixture
async def qstore(
    qdrant_container, qdrant_config: QdrantStoreConfig
) -> AsyncIterator[tuple[QdrantVectorStore, object, str]]:
    from qdrant_client import AsyncQdrantClient

    client: AsyncQdrantClient = qdrant_container.get_async_client(check_compatibility=False)
    store = QdrantVectorStore(qdrant_config, client=client)
    yield store, client, qdrant_config.collection
    await client.delete_collection(qdrant_config.collection)
    await client.close()