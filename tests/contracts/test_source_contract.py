"""DocumentSource contract suite (M3). Every source plugin must pass ``SourceContract``.

Includes the safety invariant (impl-plan §9.1/§10.6): if ``list_documents`` raises (auth /
permission / 503), the error must *propagate* — a source must never silently truncate the document
set, or the indexer would mistake a permission failure for a wave of deletions.
"""

from __future__ import annotations

import pytest

from tests.contracts.fakes import FakeSource, FakeSourceConfig, fake_doc


class _FailingSource(FakeSource):
    """A ``FakeSource`` whose enumeration always raises — proves failures propagate."""

    async def list_documents(self):  # noqa: ANN202
        raise PermissionError("simulated auth/permission failure")
        yield  # makes this an async generator function (unreachable)


class SourceContract:
    """Shared assertions for any ``DocumentSource``. Subclass + override the fixtures."""

    @pytest.fixture
    def source(self):  # noqa: ANN202  -- a source with >=1 document
        raise NotImplementedError

    @pytest.fixture
    def empty_source(self):  # noqa: ANN202
        raise NotImplementedError

    @pytest.fixture
    def failing_source(self):  # noqa: ANN202
        raise NotImplementedError

    def test_connector_type_nonempty(self, source):
        assert source.connector_type

    async def test_empty_source_yields_nothing(self, empty_source):
        ids = [ref.doc_id async for ref in empty_source.list_documents()]
        assert ids == []

    async def test_read_returns_bytes(self, source):
        async for ref in source.list_documents():
            data = source.read(ref)
            assert isinstance(data, bytes)
            break

    async def test_enumeration_failure_propagates(self, failing_source):
        with pytest.raises(Exception):  # noqa: B017  -- provider-specific error type varies
            async for _ in failing_source.list_documents():
                pass


@pytest.mark.contract
class TestFakeSourceContract(SourceContract):
    @pytest.fixture
    def source(self):
        return FakeSource(FakeSourceConfig(docs=[fake_doc()]))

    @pytest.fixture
    def empty_source(self):
        return FakeSource(FakeSourceConfig(docs=[]))

    @pytest.fixture
    def failing_source(self):
        return _FailingSource(FakeSourceConfig(docs=[fake_doc()]))
