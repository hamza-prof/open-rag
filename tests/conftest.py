"""Root conftest for the OpenRAG test suite.

A session-scoped autouse fixture configures logfire for offline/local use so importing
logfire-instrumented modules (registry, future pipeline) never emits "not configured" warnings
during tests. ``configure_offline`` is idempotent, so this composes cleanly with the same fixture
in ``tests/contracts/conftest.py`` (the closer one wins there; this one covers
``tests/unit`` and ``tests/integration``).
"""

from __future__ import annotations

import pytest

from open_rag.observability.logfire import configure_offline


@pytest.fixture(scope="session", autouse=True)
def _offline_logfire() -> None:
    configure_offline()
