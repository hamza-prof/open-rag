"""Embedder contract suite (M3). Every embedder plugin must pass ``EmbedderContract``."""

from __future__ import annotations

import pytest

from open_rag.interfaces.embedder import EmbedderProtocol


class EmbedderContract:
    """Shared assertions for any ``Embedder``. Subclass + override ``embedder`` to run it."""

    @pytest.fixture
    def embedder(self):  # noqa: ANN202
        raise NotImplementedError

    def test_satisfies_protocol(self, embedder):
        assert isinstance(embedder, EmbedderProtocol)

    async def test_empty_input_returns_empty(self, embedder):
        assert await embedder.embed([]) == []

    async def test_output_length_matches_input(self, embedder):
        out = await embedder.embed(["a", "b", "c"])
        assert len(out) == 3

    async def test_dims_and_model_stamp_match(self, embedder):
        out = await embedder.embed(["a"])
        for v in out:
            assert v.embed_dims == embedder.dim
            assert v.embed_model == embedder.model_version

    async def test_deterministic_within_run(self, embedder):
        a = await embedder.embed(["hello", "world"])
        b = await embedder.embed(["hello", "world"])
        assert [v.values for v in a] == [v.values for v in b]


@pytest.mark.contract
class TestFakeEmbedderContract(EmbedderContract):
    @pytest.fixture
    def embedder(self):
        from tests.contracts.fakes import FakeEmbedder, FakeEmbedderConfig

        return FakeEmbedder(FakeEmbedderConfig())
