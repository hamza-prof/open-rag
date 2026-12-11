"""``Settings`` — pydantic-settings root config (env > YAML > defaults) + ``load_settings`` loader.

Precedence (highest first): init kwargs > environment > dotenv > YAML > file secrets > defaults.
The env namespace is ``OPENRAG_`` with ``__`` as the nested delimiter, so
``OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama`` overrides ``pipeline.embedder.type`` (edge 8.3).

``load_settings(config_path=None)`` accepts an explicit YAML path (tests pass a tmp file). When a
path is given it is injected into a freshly-built ``Settings`` subclass's
``settings_customise_sources`` — the YAML *must* enter via the yaml source (below env in
precedence), never as init kwargs, or env could not override it. With no path the default
``config.yaml`` is used.

Edges 8.1/8.2: a bad or missing ``type`` discriminator raises a pydantic ``ValidationError``;
``load_settings`` wraps it into a ``ValueError`` that names the valid `type` values for the
offending stage so a user can self-correct.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, ValidationError
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from open_rag.config.models import ApiConfig, PipelineConfig, StateConfig

__all__ = ["Settings", "load_settings"]


# stage -> valid discriminator `type` literals (kept in sync with config.models unions)
_VALID_TYPES: dict[str, list[str]] = {
    "source": ["local", "upload", "fake"],
    "parser": ["auto", "markdown", "pdf", "html", "docx", "txt", "fake"],
    "metadata": ["default", "fake"],
    "chunker": ["recursive", "fixed", "section", "semantic", "fake"],
    "embedder": ["ollama", "openai", "openrouter", "fake"],
    "store": ["qdrant", "chroma", "pgvector", "weaviate", "milvus", "lancedb", "pinecone", "fake"],
}


class Settings(BaseSettings):
    """Root application settings. Assembled from env > YAML > defaults."""

    model_config = SettingsConfigDict(
        env_prefix="OPENRAG_",
        env_nested_delimiter="__",
        extra="forbid",
        case_sensitive=False,
    )

    pipeline: PipelineConfig
    state: StateConfig = Field(default_factory=StateConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_src = YamlConfigSettingsSource(
            settings_cls,
            yaml_file=Path("config.yaml"),
            yaml_file_encoding="utf-8",
        )
        # precedence: init > env > dotenv > yaml > file_secret
        return (init_settings, env_settings, dotenv_settings, yaml_src, file_secret_settings)


def _friendly_error(exc: Exception) -> Exception:
    """Turn a discriminated-union ``ValidationError`` into a ``ValueError`` naming valid types."""
    if not isinstance(exc, ValidationError):
        return exc
    valid: set[str] = set()
    discriminator_issue = False
    for err in exc.errors():
        if err.get("type") in ("missing_discriminator", "union_tag_invalid"):
            discriminator_issue = True
            loc = err.get("loc", ())
            # loc is like ("pipeline", "embedder", ...) — the stage is element 1
            stage = loc[1] if len(loc) > 1 else None
            if isinstance(stage, str) and stage in _VALID_TYPES:
                valid.update(_VALID_TYPES[stage])
    if not discriminator_issue:
        return exc
    if not valid:
        valid = {t for types in _VALID_TYPES.values() for t in types}
    all_valid = sorted(valid)
    return ValueError(
        f"invalid or missing `type` discriminator on a pipeline stage config; "
        f"valid types by stage: {_VALID_TYPES}. "
        f"Relevant valid types: {all_valid}. (Underlying error: {exc})"
    )


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load ``Settings`` from env + YAML. When ``config_path`` is given, that YAML file is used
    (via a per-call ``Settings`` subclass so env still overrides it)."""
    path = Path(config_path) if config_path is not None else Path("config.yaml")

    class _Settings(Settings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            yaml_src = YamlConfigSettingsSource(
                settings_cls,
                yaml_file=path,
                yaml_file_encoding="utf-8",
            )
            return (init_settings, env_settings, dotenv_settings, yaml_src, file_secret_settings)

    try:
        return _Settings()  # type: ignore[call-arg]
    except ValidationError as exc:
        raise _friendly_error(exc) from exc


def _valid_types() -> dict[str, list[str]]:
    """Exposed for tests/registry fail-fast messaging (not part of the public config API)."""
    return {k: list(v) for k, v in _VALID_TYPES.items()}
