"""The concrete SQLite ``StateStore`` (M10) runs the shared contract suite.

The contract base overrides ``state`` with ``NotImplementedError``; this module supplies the
fixture (real SQLite file in ``tmp_path``, closed in teardown).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from open_rag.indexing.state import SQLiteStateStore
from tests.contracts.test_state_store_contract import StateStoreContract


@pytest.mark.contract
class TestSQLiteStateStore(StateStoreContract):
    @pytest.fixture
    def state(self, tmp_path) -> Iterator[SQLiteStateStore]:
        store = SQLiteStateStore(tmp_path / "state.db")
        try:
            yield store
        finally:
            store.close()
