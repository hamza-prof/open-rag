"""Provider swap (M8, edge 5.10): any registered embedder type satisfies the same protocol.

The plugin promise: swapping ``embedder.type: ollama → openai`` in config is a config-only
change — both plugins build from defaults-only raw dicts (edges 8.3/8.6) and satisfy
``EmbedderProtocol``. Same ``EmbedderContract`` suite runs over both in tests/contracts/.
"""

from __future__ import annotations

from open_rag.interfaces.embedder import EmbedderProtocol
from open_rag.registry.registry import default_registry
from tests.contracts.fakes import register_fakes  # wires the "fake" embedder

register_fakes(default_registry)


def test_embedder_names_superset() -> None:
    assert {"ollama", "openai", "fake"} <= set(default_registry.names("embedder"))


def test_defaults_only_builds_satisfy_protocol() -> None:
    for name in ("ollama", "openai"):
        plugin = default_registry.build("embedder", name, {"type": name})
        assert isinstance(plugin, EmbedderProtocol), name
        assert plugin.model_version.startswith(f"{name}:")
