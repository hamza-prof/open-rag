"""``StoreContract`` against real Qdrant (M9, Task 5) — the same base ``FakeVectorStore``
passes. Skips cleanly without docker/containers (the CI norm); the offline CI-equivalent
count is unaffected because these carry the ``integration`` marker.
"""

from __future__ import annotations

import pytest

from open_rag.core import Vector
from tests.contracts.test_store_contract import StoreContract

pytestmark = [pytest.mark.integration]

_MODEL = "m:0.1"  # the model string the contract suite ensures with


class TestQdrantStoreContract(StoreContract):
    @pytest.fixture
    def store(self, qstore):  # noqa: ANN202
        store_inst, _client, _name = qstore
        return store_inst

    @pytest.fixture
    def make_vector(self):
        """Vectors stamped with the same model the contract ensures with — Qdrant's
        cached upsert gate (D6) must agree with what collection metadata records."""

        def _make(chunk_id: str, dim: int = 4, model: str = _MODEL) -> Vector:
            return Vector(
                chunk_id=chunk_id, values=[0.1] * dim, embed_dims=dim, embed_model=model
            )

        return _make