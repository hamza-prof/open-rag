"""Exit-gate 1A: a fake-only pipeline assembles from config and runs end-to-end (M3).

This is the wiring proof — NOT the M11 orchestrator. ``assemble_pipeline`` builds the six stages
from a ``Settings`` + registry; ``run_assembled`` lists docs → parses → metadata → chunks → embeds
→ upserts, returning the chunk count. With ``Fake*`` providers a single doc flows through and lands
in the in-memory store.
"""

from __future__ import annotations

_YAML = """
pipeline:
  source:
    type: fake
    docs:
      - {doc_id: doc-1, path: /d1.txt, content: "hello world"}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
"""


async def test_assemble_pipeline_fake_end_to_end(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from open_rag.config.settings import load_settings
    from open_rag.pipeline.assembly import assemble_pipeline, run_assembled
    from open_rag.registry.registry import PluginRegistry
    from tests.contracts.fakes import FakeVectorStore, register_fakes

    cfg = tmp_path / "config.yaml"
    cfg.write_text(_YAML, encoding="utf-8")
    settings = load_settings(cfg)

    reg = PluginRegistry()
    register_fakes(reg)
    stages = assemble_pipeline(settings, reg)
    assert set(stages) == {"source", "parser", "metadata", "chunker", "embedder", "store"}

    n = await run_assembled(stages)
    assert n == 1  # one doc -> one element -> one chunk

    store = stages["store"]
    assert isinstance(store, FakeVectorStore)
    assert len(store._points) == 1
    _cid, (_vals, payload) = next(iter(store._points.items()))
    assert payload["text"] == "hello world"
    assert payload["doc_id"] == "doc-1"


async def test_assemble_pipeline_empty_source_runs_clean(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from open_rag.config.settings import load_settings
    from open_rag.pipeline.assembly import assemble_pipeline, run_assembled
    from open_rag.registry.registry import PluginRegistry
    from tests.contracts.fakes import register_fakes

    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        """
pipeline:
  source:   {type: fake, docs: []}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
""",
        encoding="utf-8",
    )
    settings = load_settings(cfg)
    reg = PluginRegistry()
    register_fakes(reg)
    stages = assemble_pipeline(settings, reg)
    assert await run_assembled(stages) == 0
    assert stages["store"]._points == {}  # type: ignore[attr-defined]
