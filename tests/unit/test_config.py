"""Unit tests for OpenRAG config + pytest infrastructure (M3).

Covers the pydantic-settings config layer, discriminated-union validation, and the pytest marker
infrastructure that the contract suites depend on. Cross-ref edge-cases.md §8.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from open_rag.config.models import OpenAIEmbedderConfig
from open_rag.config.settings import load_settings

# ---------------------------------------------------------------------------
# pytest marker infrastructure (Step 1)
# ---------------------------------------------------------------------------


def test_contract_marker_registered(pytestconfig) -> None:  # type: ignore[no-untyped-def]
    """The `contract` marker must be registered in pyproject so `@pytest.mark.contract`
    works under `--strict-markers` (a typo'd/unknown marker would otherwise error)."""
    markers = pytestconfig.getini("markers") or []
    assert any(str(m).startswith("contract:") for m in markers), (
        f"'contract' marker not registered; got markers={markers!r}"
    )


def test_strict_markers_enabled(pytestconfig) -> None:  # type: ignore[no-untyped-def]
    """`--strict-markers` must be in addopts so unregistered markers fail collection."""
    addopts = pytestconfig.getini("addopts") or ""
    assert "--strict-markers" in str(addopts), f"--strict-markers missing from addopts={addopts!r}"


# ---------------------------------------------------------------------------
# Config happy path (Step 3) — cross-ref edge-cases.md §8 happy path
# ---------------------------------------------------------------------------

_FAKE_YAML = """
pipeline:
  source:   {type: fake, docs: []}
  parser:   {type: fake}
  metadata: {type: fake}
  chunker:  {type: fake}
  embedder: {type: fake, dim: 4}
  store:    {type: fake}
"""


def test_config_loads_fake_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A fake-only YAML loads into a `Settings` whose discriminated unions resolve to the
    `fake` members, with per-provider fields preserved."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML, encoding="utf-8")
    settings = load_settings(cfg)
    assert settings.pipeline.source.type == "fake"
    assert settings.pipeline.parser.type == "fake"
    assert settings.pipeline.metadata.type == "fake"
    assert settings.pipeline.chunker.type == "fake"
    assert settings.pipeline.embedder.type == "fake"
    assert settings.pipeline.embedder.dim == 4
    assert settings.pipeline.store.type == "fake"


# ---------------------------------------------------------------------------
# Edge 8.1 — unknown `type` value is rejected with a friendly message
# ---------------------------------------------------------------------------


def test_config_unknown_type_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    bad = _FAKE_YAML.replace("embedder: {type: fake, dim: 4}", "embedder: {type: bogus}")
    cfg.write_text(bad, encoding="utf-8")
    with pytest.raises(Exception) as excinfo:  # noqa: PT011
        load_settings(cfg)
    msg = str(excinfo.value)
    # the wrapper must name the valid embedder types so a user can self-correct
    assert "fake" in msg and "ollama" in msg and "openai" in msg


# ---------------------------------------------------------------------------
# Edge 8.2 — missing discriminator field `type`
# ---------------------------------------------------------------------------


def test_config_missing_discriminator(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        _FAKE_YAML.replace("embedder: {type: fake, dim: 4}", "embedder: {dim: 4}"),
        encoding="utf-8",
    )
    with pytest.raises(Exception) as excinfo:  # noqa: PT011
        load_settings(cfg)
    assert "type" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Edge 8.3 — env var overrides YAML (env > YAML precedence)
# ---------------------------------------------------------------------------


def test_config_env_override(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    """An env var (`OPENRAG_PIPELINE__EMBEDDER__TYPE`) must override the YAML discriminator,
    proving env > YAML precedence for nested union fields."""
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML, encoding="utf-8")
    monkeypatch.setenv("OPENRAG_PIPELINE__EMBEDDER__TYPE", "ollama")
    settings = load_settings(cfg)
    assert settings.pipeline.embedder.type == "ollama"


# ---------------------------------------------------------------------------
# Edge 8.5 — secrets never leak through dumps/repr
# ---------------------------------------------------------------------------


def test_config_no_secret_leak() -> None:
    """`OpenAIEmbedderConfig.api_key` is a `SecretStr`; no dump/repr exposes the plaintext."""
    cfg = OpenAIEmbedderConfig(api_key="sk-xxxx")
    assert isinstance(cfg.api_key, SecretStr)
    assert "sk-xxxx" not in cfg.model_dump_json()
    assert "sk-xxxx" not in repr(cfg)
    dumped = cfg.model_dump()
    assert "sk-xxxx" not in str(dumped)


# ---------------------------------------------------------------------------
# PdfParserConfig (M5b)
# ---------------------------------------------------------------------------


def test_pdf_parser_config_defaults() -> None:
    from open_rag.config.models import PdfParserConfig

    cfg = PdfParserConfig()
    assert cfg.type == "pdf"
    assert cfg.ocr_enabled is True
    assert cfg.page_numbers is None
    assert cfg.table_structure is True
    assert cfg.table_mode == "accurate"


def test_pdf_parser_config_table_mode_validated() -> None:
    from pydantic import ValidationError

    from open_rag.config.models import PdfParserConfig

    PdfParserConfig(table_mode="fast", table_structure=False)  # valid
    with pytest.raises(ValidationError):
        PdfParserConfig(table_mode="precise")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Chunker config validation (M7) — cross-ref edge-cases.md §4 rows 4.1–4.3
# ---------------------------------------------------------------------------


def test_recursive_chunker_config_defaults() -> None:
    from open_rag.config.models import RecursiveChunkerConfig

    cfg = RecursiveChunkerConfig()
    assert cfg.type == "recursive"
    assert cfg.chunk_size == 1024
    assert cfg.overlap == 128
    assert cfg.tokenizer == "cl100k_base"


def test_chunker_invalid_size_rejected() -> None:  # edge 4.1
    from pydantic import ValidationError

    from open_rag.config.models import (
        FixedChunkerConfig,
        RecursiveChunkerConfig,
        SectionChunkerConfig,
    )

    for bad_size in (0, -1):
        with pytest.raises(ValidationError):
            RecursiveChunkerConfig(chunk_size=bad_size)
        with pytest.raises(ValidationError):
            FixedChunkerConfig(chunk_size=bad_size)
        with pytest.raises(ValidationError):
            SectionChunkerConfig(max_chunk_size=bad_size)

    # boundary sanity: the smallest legal size constructs (overlap 0 — size 1 leaves no room)
    RecursiveChunkerConfig(chunk_size=1, overlap=0)
    FixedChunkerConfig(chunk_size=1)
    SectionChunkerConfig(max_chunk_size=1)


def test_chunker_overlap_ge_size_rejected() -> None:  # edge 4.2
    from pydantic import ValidationError

    from open_rag.config.models import FixedChunkerConfig, RecursiveChunkerConfig

    for cls in (RecursiveChunkerConfig, FixedChunkerConfig):
        with pytest.raises(ValidationError):
            cls(chunk_size=64, overlap=64)  # overlap == size
        with pytest.raises(ValidationError):
            cls(chunk_size=64, overlap=65)  # overlap > size

    # boundary sanity: overlap just under the size is legal (0 is Fixed's default)
    RecursiveChunkerConfig(chunk_size=64, overlap=63)
    FixedChunkerConfig(chunk_size=64, overlap=63)


def test_chunker_negative_overlap_rejected() -> None:  # edge 4.3
    from pydantic import ValidationError

    from open_rag.config.models import FixedChunkerConfig, RecursiveChunkerConfig

    for cls in (RecursiveChunkerConfig, FixedChunkerConfig):
        with pytest.raises(ValidationError):
            cls(chunk_size=64, overlap=-1)


# ---------------------------------------------------------------------------
# CLI milestone — state database path + `type: auto` parser
# ---------------------------------------------------------------------------


def test_state_path_defaults_when_omitted(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML, encoding="utf-8")
    assert load_settings(cfg).state.path == ".openrag/state.db"


def test_state_path_read_from_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML + "state:\n  path: /var/lib/openrag/s.db\n", encoding="utf-8")
    assert load_settings(cfg).state.path == "/var/lib/openrag/s.db"


def test_state_path_env_override(monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML + "state:\n  path: from-yaml.db\n", encoding="utf-8")
    monkeypatch.setenv("OPENRAG_STATE__PATH", "from-env.db")
    assert load_settings(cfg).state.path == "from-env.db"


def test_state_unknown_key_rejected(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML + "state:\n  pth: typo.db\n", encoding="utf-8")
    with pytest.raises(Exception, match="pth"):  # noqa: PT011
        load_settings(cfg)


def test_auto_parser_type_loads_with_default_routes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML.replace("parser:   {type: fake}", "parser:   {type: auto}"))
    parser = load_settings(cfg).pipeline.parser
    assert parser.type == "auto"
    assert parser.by_extension["pdf"] == "pdf"


def test_repo_config_yaml_uses_auto_parser_and_state_path() -> None:
    """The shipped config.yaml picks parsers per file and sets the state database path."""
    settings = load_settings("config.yaml")
    assert settings.pipeline.parser.type == "auto"
    assert settings.state.path


# ---------------------------------------------------------------------------
# Multi-vector-store config models + SecretStr masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("store_yaml", "expected_type", "expected_collection"),
    [
        ("{type: chroma}", "chroma", "openrag"),
        ("{type: chroma, collection: docs, ephemeral: true}", "chroma", "docs"),
        (
            "{type: pgvector, dsn: 'postgresql://u:s3cr3t@localhost/db', collection: docs}",
            "pgvector",
            "docs",
        ),
        ("{type: weaviate, collection: Docs}", "weaviate", "Docs"),
        ("{type: milvus, collection: docs}", "milvus", "docs"),
        ("{type: lancedb, collection: docs}", "lancedb", "docs"),
        (
            "{type: pinecone, api_key: 'pc-secret', index_name: my-idx, namespace: prod}",
            "pinecone",
            "my-idx:prod",
        ),
    ],
)
def test_store_configs_load_via_discriminated_union(
    tmp_path, store_yaml, expected_type, expected_collection
) -> None:  # type: ignore[no-untyped-def]
    from open_rag.pipeline.pipeline import collection_name

    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML.replace("store:    {type: fake}", f"store:    {store_yaml}"))
    settings = load_settings(cfg)
    assert settings.pipeline.store.type == expected_type
    assert collection_name(settings) == expected_collection


def test_store_config_secrets_never_leak() -> None:
    from open_rag.config.models import (
        LanceDBStoreConfig,
        MilvusStoreConfig,
        PgVectorStoreConfig,
        PineconeStoreConfig,
        WeaviateStoreConfig,
    )

    secret = "super-secret-token-99"
    configs = [
        PgVectorStoreConfig(dsn=SecretStr(f"postgresql://u:{secret}@localhost/db")),
        WeaviateStoreConfig(api_key=SecretStr(secret)),
        MilvusStoreConfig(token=SecretStr(secret)),
        LanceDBStoreConfig(api_key=SecretStr(secret)),
        PineconeStoreConfig(api_key=SecretStr(secret), index_name="idx"),
    ]
    for c in configs:
        assert secret not in repr(c)
        assert secret not in c.model_dump_json()
        assert secret not in str(c.model_dump())


# ---------------------------------------------------------------------------
# ApiConfig (M12)
# ---------------------------------------------------------------------------


def test_api_config_defaults_and_env_override(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from open_rag.config.models import ApiConfig

    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML, encoding="utf-8")
    settings = load_settings(cfg)
    assert isinstance(settings.api, ApiConfig)
    assert settings.api.max_upload_bytes == 100 * 1024 * 1024

    monkeypatch.setenv("OPENRAG_API__MAX_UPLOAD_BYTES", "2048")
    overridden = load_settings(cfg)
    assert overridden.api.max_upload_bytes == 2048


def test_api_config_rejects_nonpositive_and_unknown_keys(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from pydantic import ValidationError

    from open_rag.config.models import ApiConfig

    with pytest.raises(ValidationError):
        ApiConfig(max_upload_bytes=0)
    with pytest.raises(ValidationError):
        ApiConfig(max_upload_bytes=-5)

    cfg = tmp_path / "config.yaml"
    cfg.write_text(_FAKE_YAML + "\napi:\n  bogus_key: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_settings(cfg)
