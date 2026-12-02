"""Unit + ``StoreContract`` tests for ``WeaviateVectorStore`` (offline async stub)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pytest

from open_rag.config.models import WeaviateStoreConfig
from open_rag.core import Vector
from open_rag.stores._errors import StoreDimensionError, StoreMetadataError
from open_rag.stores.weaviate import WeaviateVectorStore, transpile_filter
from tests.contracts.test_store_contract import StoreContract


def _cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return 1.0 - (dot / (na * nb))


class _StubFilter:
    """Minimal Weaviate v4 ``Filter`` algebra for offline testing."""

    def __init__(self, pred: Any) -> None:
        self._pred = pred

    def __call__(self, props: dict[str, Any]) -> bool:
        return bool(self._pred(props))

    def __and__(self, other: _StubFilter) -> _StubFilter:
        return _StubFilter(lambda p: self(p) and other(p))

    def __or__(self, other: _StubFilter) -> _StubFilter:
        return _StubFilter(lambda p: self(p) or other(p))

    @classmethod
    def all_of(cls, filters: list[_StubFilter]) -> _StubFilter:
        return cls(lambda p: all(f(p) for f in filters))

    @classmethod
    def any_of(cls, filters: list[_StubFilter]) -> _StubFilter:
        return cls(lambda p: any(f(p) for f in filters))

    @classmethod
    def not_(cls, flt: _StubFilter) -> _StubFilter:
        return cls(lambda p: not flt(p))

    @classmethod
    def by_property(cls, name: str) -> _StubProp:
        return _StubProp(name)


class _StubProp:
    def __init__(self, name: str) -> None:
        self.name = name

    def equal(self, val: Any) -> _StubFilter:
        return _StubFilter(lambda p: self.name in p and p[self.name] == val)

    def not_equal(self, val: Any) -> _StubFilter:
        return _StubFilter(lambda p: self.name not in p or p[self.name] != val)

    def contains_any(self, vals: list[Any]) -> _StubFilter:
        return _StubFilter(lambda p: self.name in p and p[self.name] in vals)

    def greater_than(self, val: Any) -> _StubFilter:
        return _StubFilter(
            lambda p: self.name in p and p[self.name] is not None and p[self.name] > val
        )

    def greater_or_equal(self, val: Any) -> _StubFilter:
        return _StubFilter(
            lambda p: self.name in p and p[self.name] is not None and p[self.name] >= val
        )

    def less_than(self, val: Any) -> _StubFilter:
        return _StubFilter(
            lambda p: self.name in p and p[self.name] is not None and p[self.name] < val
        )

    def less_or_equal(self, val: Any) -> _StubFilter:
        return _StubFilter(
            lambda p: self.name in p and p[self.name] is not None and p[self.name] <= val
        )


@dataclass
class _StubMeta:
    distance: float


@dataclass
class _StubObj:
    uuid: str
    properties: dict[str, Any]
    metadata: _StubMeta | None = None


@dataclass
class _StubQueryResp:
    objects: list[_StubObj]


@dataclass
class _StubDeleteResp:
    successful: int


@dataclass
class _StubColConfig:
    description: str | None


class _StubWeaviateCollection:
    def __init__(self, name: str, description: str | None) -> None:
        self.name = name
        self.description = description
        self.items: dict[str, tuple[list[float], dict[str, Any]]] = {}
        self.fail_next = 0
        self.config = self._ConfigAPI(self)
        self.data = self._DataAPI(self)
        self.query = self._QueryAPI(self)

    def _tick(self) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise TimeoutError("stub weaviate timeout")

    class _ConfigAPI:
        def __init__(self, parent: _StubWeaviateCollection) -> None:
            self._p = parent

        async def get(self) -> _StubColConfig:
            self._p._tick()
            return _StubColConfig(description=self._p.description)

        async def update(self, *, description: str) -> None:
            self._p._tick()
            self._p.description = description

    class _DataAPI:
        def __init__(self, parent: _StubWeaviateCollection) -> None:
            self._p = parent

        async def exists(self, uuid: str) -> bool:
            self._p._tick()
            return uuid in self._p.items

        async def insert(
            self, *, properties: dict[str, Any], vector: list[float], uuid: str
        ) -> None:
            self._p._tick()
            self._p.items[uuid] = (list(vector), dict(properties))

        async def replace(
            self, *, uuid: str, properties: dict[str, Any], vector: list[float]
        ) -> None:
            self._p._tick()
            self._p.items[uuid] = (list(vector), dict(properties))

        async def update(self, *, uuid: str, properties: dict[str, Any]) -> None:
            self._p._tick()
            vec, old = self._p.items[uuid]
            self._p.items[uuid] = (vec, {**old, **properties})

        async def delete_by_id(self, uuid: str) -> bool:
            self._p._tick()
            return self._p.items.pop(uuid, None) is not None

        async def delete_many(self, *, where: _StubFilter | None) -> _StubDeleteResp:
            self._p._tick()
            doomed = [
                uid for uid, (_, props) in self._p.items.items() if where is None or where(props)
            ]
            for uid in doomed:
                del self._p.items[uid]
            return _StubDeleteResp(successful=len(doomed))

    class _QueryAPI:
        def __init__(self, parent: _StubWeaviateCollection) -> None:
            self._p = parent

        async def fetch_object_by_id(self, uuid: str) -> _StubObj | None:
            self._p._tick()
            rec = self._p.items.get(uuid)
            if rec is None:
                return None
            return _StubObj(uuid=uuid, properties=dict(rec[1]))

        async def fetch_objects(
            self,
            *,
            limit: int,
            after: str | None = None,
            return_properties: list[str] | None = None,
        ) -> _StubQueryResp:
            self._p._tick()
            ordered = sorted(self._p.items)
            if after is not None and after in ordered:
                ordered = ordered[ordered.index(after) + 1 :]
            page = ordered[:limit]
            objs = [_StubObj(uuid=u, properties=dict(self._p.items[u][1])) for u in page]
            return _StubQueryResp(objects=objs)

        async def near_vector(
            self,
            *,
            near_vector: list[float],
            limit: int,
            filters: _StubFilter | None = None,
            return_metadata: Any = None,
        ) -> _StubQueryResp:
            self._p._tick()
            scored = [
                (_cosine_distance(near_vector, vec), uid, props)
                for uid, (vec, props) in self._p.items.items()
                if filters is None or filters(props)
            ]
            scored.sort(key=lambda item: item[0])
            objs = [
                _StubObj(uuid=uid, properties=dict(props), metadata=_StubMeta(distance=dist))
                for dist, uid, props in scored[:limit]
            ]
            return _StubQueryResp(objects=objs)


class _StubWeaviateClient:
    def __init__(self) -> None:
        self._cols: dict[str, _StubWeaviateCollection] = {}
        self.collections = self._CollectionsAPI(self)

    class _CollectionsAPI:
        def __init__(self, parent: _StubWeaviateClient) -> None:
            self._p = parent

        async def exists(self, name: str) -> bool:
            return name in self._p._cols

        async def create(self, *, name: str, description: str | None = None, **kwargs: Any) -> Any:
            col = _StubWeaviateCollection(name, description)
            self._p._cols[name] = col
            return col

        def get(self, name: str) -> _StubWeaviateCollection:
            return self._p._cols[name]


@pytest.mark.contract
class TestWeaviateStoreContract(StoreContract):
    @pytest.fixture
    def store(self) -> WeaviateVectorStore:
        return WeaviateVectorStore(
            WeaviateStoreConfig(collection="Contract"),
            client=_StubWeaviateClient(),
            filter_cls=_StubFilter,
        )

    @pytest.fixture
    def make_vector(self):
        def _make(chunk_id: str, dim: int = 4, model: str = "m:0.1") -> Vector:
            return Vector(chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model)

        return _make


def test_weaviate_transpile_filter():
    assert transpile_filter(None, filter_cls=_StubFilter) is None
    f = transpile_filter(
        {
            "must": [
                {"field": "doc_id", "match": "d1"},
                {"field": "page", "range": {"gte": 2, "lte": 5}},
            ],
            "must_not": [{"field": "status", "match": "deleted"}],
            "should": [{"field": "section", "match": ["intro", "body"]}],
        },
        filter_cls=_StubFilter,
    )
    assert f is not None
    assert f({"doc_id": "d1", "page": 3, "status": "committed", "section": "intro"}) is True
    assert f({"doc_id": "d1", "page": 3, "status": "deleted", "section": "intro"}) is False
    assert f({"doc_id": "d1", "page": 9, "status": "committed", "section": "intro"}) is False


async def test_weaviate_gates_and_retry():
    client = _StubWeaviateClient()
    store = WeaviateVectorStore(
        WeaviateStoreConfig(collection="Docs"), client=client, filter_cls=_StubFilter
    )
    await store.ensure_collection(4, "m:1")
    with pytest.raises(StoreDimensionError):
        await store.ensure_collection(8, "m:1")
    with pytest.raises(StoreMetadataError):
        await store.ensure_collection(4, "m:2")

    client.collections.get("Docs").fail_next = 1
    v = Vector(chunk_id="c1", values=[1.0, 0.0, 0.0, 0.0], embed_dims=4, embed_model="m:1")
    await store.upsert([v], [{"chunk_id": "c1", "doc_id": "d1"}])
    hits = await store.query([1.0, 0.0, 0.0, 0.0], top_k=1)
    assert len(hits) == 1 and hits[0].score == pytest.approx(1.0)
