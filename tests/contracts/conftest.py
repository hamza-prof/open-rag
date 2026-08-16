"""Shared fixtures for the per-interface contract suites (M3).

- A session-scoped autouse fixture calls ``configure_offline()`` once so importing
  logfire-instrumented modules doesn't emit "not configured" warnings.
- A ``registry`` fixture returns a fresh ``PluginRegistry`` with the six ``Fake*`` plugins
  registered (and **only** those — ``load_plugins`` is NOT called here: the installed package's
  entry points target not-yet-existing modules and would log noise every run; ``load_plugins`` is
  exercised by ``tests/unit/test_registry.py`` with a monkeypatched ``entry_points``).
"""

from __future__ import annotations

import pytest

from open_rag.observability.logfire import configure_offline
from open_rag.registry.registry import PluginRegistry
from tests.contracts.fakes import register_fakes


@pytest.fixture(scope="session", autouse=True)
def _offline_logfire() -> None:
    configure_offline()


@pytest.fixture
def registry() -> PluginRegistry:
    reg = PluginRegistry()
    register_fakes(reg)
    return reg
