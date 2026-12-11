"""Per-provider Pydantic config models + discriminated-union aliases + ``PipelineConfig``.

All models here are plain ``BaseModel`` (NOT ``BaseSettings`` — pydantic-settings pitfall). Each
stage's config is a discriminated union keyed on the ``type`` Literal; the union aliases
(``SourceConfig``, ``ParserConfig``, …) are what ``PipelineConfig`` and ``Settings`` reference.

M3 defines the **config data models only**. The ``fake`` members resolve now (their plugins are
registered in ``tests/contracts/fakes.py``); every real-provider config (``local``, ``markdown``,
``ollama``, ``qdrant``, …) is pure data that parses today but resolves to a plugin only once its
milestone ``@register``s it (M4–M9). ``SemanticChunkerConfig`` is defined here so ``type: semantic``
is a valid, parseable discriminator even though the *implementation* is deferred (Phase 1+/3) — the
registry fail-fasts with "not registered" until then. This mirrors ``ollama``/``qdrant`` existing
before their plugins.

Field shapes come from the implementation plan §7. Secrets (edge 8.5):
``OpenAIEmbedderConfig.api_key`` is a ``SecretStr`` so no dump/repr leaks
the plaintext.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

__all__ = [
    # source
    "LocalSourceConfig",
    "UploadSourceConfig",
    "FakeSourceConfig",
    "SourceConfig",
    # parser
    "MarkdownParserConfig",
    "PdfParserConfig",
    "HtmlParserConfig",
    "DocxParserConfig",
    "TxtParserConfig",
    "FakeParserConfig",
    "AutoParserConfig",
    "ParserConfig",
    # metadata
    "DefaultMetadataConfig",
    "FakeMetadataConfig",
    "MetadataConfig",
    # chunker
    "RecursiveChunkerConfig",
    "FixedChunkerConfig",
    "SectionChunkerConfig",
    "SemanticChunkerConfig",
    "FakeChunkerConfig",
    "ChunkerConfig",
    # embedder
    "OllamaEmbedderConfig",
    "OpenAIEmbedderConfig",
    "OpenRouterEmbedderConfig",
    "FakeEmbedderConfig",
    "EmbedderConfig",
    # store
    "QdrantStoreConfig",
    "ChromaStoreConfig",
    "PgVectorStoreConfig",
    "WeaviateStoreConfig",
    "MilvusStoreConfig",
    "LanceDBStoreConfig",
    "PineconeStoreConfig",
    "FakeStoreConfig",
    "StoreConfig",
    # generator
    "OllamaGeneratorConfig",
    "OpenAIGeneratorConfig",
    "OpenRouterGeneratorConfig",
    "FakeGeneratorConfig",
    "GeneratorConfig",
    # evaluator
    "RetrievalEvaluatorConfig",
    "FakeEvaluatorConfig",
    "EvaluatorConfig",
    # state
    "StateConfig",
    # api
    "ApiConfig",
    # top-level
    "PipelineConfig",
]


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


class LocalSourceConfig(BaseModel):
    type: Literal["local"] = "local"
    path: str
    extensions: list[str] = Field(default_factory=list)
    follow_symlinks: bool = False


class UploadSourceConfig(BaseModel):
    type: Literal["upload"] = "upload"
    upload_dir: str


class FakeSourceConfig(BaseModel):
    type: Literal["fake"] = "fake"
    docs: list[dict[str, Any]] = Field(default_factory=list)


SourceConfig = Annotated[
    LocalSourceConfig | UploadSourceConfig | FakeSourceConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class MarkdownParserConfig(BaseModel):
    type: Literal["markdown"] = "markdown"
    frontmatter: bool = True


class PdfParserConfig(BaseModel):
    """PDF (Docling) parser config. ``table_structure``/``table_mode`` map to docling's
    ``PdfPipelineOptions.do_table_structure`` / ``TableFormerMode`` (M5b); ``ocr_enabled``
    gates ``do_ocr`` for scanned pages (edge 2.7)."""

    type: Literal["pdf"] = "pdf"
    ocr_enabled: bool = True
    page_numbers: list[int] | None = None
    table_structure: bool = True
    table_mode: Literal["fast", "accurate"] = "accurate"


class HtmlParserConfig(BaseModel):
    type: Literal["html"] = "html"
    include_boilerplate: bool = False


class DocxParserConfig(BaseModel):
    type: Literal["docx"] = "docx"
    include_tables: bool = True


class TxtParserConfig(BaseModel):
    type: Literal["txt"] = "txt"


class FakeParserConfig(BaseModel):
    type: Literal["fake"] = "fake"
    parser_version: str = "fake:0.1"


# Default file-extension -> parser routes for ``type: auto`` (one entry per built-in format).
_DEFAULT_PARSER_ROUTES: dict[str, str] = {
    "md": "markdown",
    "markdown": "markdown",
    "pdf": "pdf",
    "html": "html",
    "htm": "html",
    "docx": "docx",
    "txt": "txt",
}


class AutoParserConfig(BaseModel):
    """Pick the parser per document from its file extension (``by_extension``: ext -> parser
    ``type``). Routed parsers run with their default config."""

    # ponytail: routed parsers use default configs; add per-format options when someone needs one
    type: Literal["auto"] = "auto"
    by_extension: dict[str, str] = Field(default_factory=lambda: dict(_DEFAULT_PARSER_ROUTES))


ParserConfig = Annotated[
    AutoParserConfig
    | MarkdownParserConfig
    | PdfParserConfig
    | HtmlParserConfig
    | DocxParserConfig
    | TxtParserConfig
    | FakeParserConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


class DefaultMetadataConfig(BaseModel):
    type: Literal["default"] = "default"
    tags: list[str] = Field(default_factory=list)


class FakeMetadataConfig(BaseModel):
    type: Literal["fake"] = "fake"


MetadataConfig = Annotated[
    DefaultMetadataConfig | FakeMetadataConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------


class _ChunkerSizeValidation(BaseModel):
    """Shared invariant for token-budgeted chunker configs (edges 4.1–4.3): a positive
    budget and ``0 <= overlap < chunk_size``. Checked at Settings load and at
    ``registry.build`` — the config layer owns validation (M3 decision)."""

    @model_validator(mode="after")
    def _check_sizes(self) -> Self:
        size = getattr(self, "chunk_size", None)
        if size is None:
            size = getattr(self, "max_chunk_size", None)
        if size is not None and size <= 0:
            raise ValueError("chunk_size/max_chunk_size must be > 0")
        overlap = getattr(self, "overlap", 0)
        if overlap < 0:
            raise ValueError("overlap must be >= 0")
        if size is not None and overlap >= size:
            raise ValueError("overlap must be < chunk_size")
        return self


class RecursiveChunkerConfig(_ChunkerSizeValidation):
    type: Literal["recursive"] = "recursive"
    chunk_size: int = 1024
    overlap: int = 128
    tokenizer: str = "cl100k_base"


class FixedChunkerConfig(_ChunkerSizeValidation):
    type: Literal["fixed"] = "fixed"
    chunk_size: int
    overlap: int = 0


class SectionChunkerConfig(_ChunkerSizeValidation):
    type: Literal["section"] = "section"
    max_chunk_size: int = 1024


class SemanticChunkerConfig(_ChunkerSizeValidation):
    """Embedding-based semantic chunker that splits when adjacent sentence similarity drops."""

    type: Literal["semantic"] = "semantic"
    embed_model: str = "nvidia/nemotron-3.5-embed-1b:free"
    provider: Literal["openrouter", "ollama", "openai"] = "openrouter"
    max_chunk_size: int = 1024
    similarity_threshold: float = 0.5
    tokenizer: str = "cl100k_base"
    base_url: str | None = None
    api_key: SecretStr | None = None
    strategy_version: str = "semantic:0.1"

    @model_validator(mode="after")
    def _check_threshold(self) -> Self:
        if not (0.0 <= self.similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        return self


class FakeChunkerConfig(BaseModel):
    type: Literal["fake"] = "fake"
    strategy_version: str = "fake-chunk:0.1"


ChunkerConfig = Annotated[
    RecursiveChunkerConfig
    | FixedChunkerConfig
    | SectionChunkerConfig
    | SemanticChunkerConfig
    | FakeChunkerConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Embedder
# ---------------------------------------------------------------------------


class OllamaEmbedderConfig(BaseModel):
    """Ollama embedder config. Defaults (host/model/dim) are required so a config with ``type:
    ollama`` alone loads — this is what makes edges 8.3 (env override) and 8.6 (fail-fast on an
    unregistered-but-valid type) exercisable without extra fields."""

    type: Literal["ollama"] = "ollama"
    host: str = "http://localhost:11434"
    model: str = "nomic-embed-text"
    dim: int = 768
    normalized: bool = True
    max_inputs_per_request: int = 64


class OpenAIEmbedderConfig(BaseModel):
    type: Literal["openai"] = "openai"
    model: str = "text-embedding-3-small"
    dim: int = 1536
    api_key: SecretStr | None = None
    base_url: str | None = None
    max_inputs_per_request: int = 512


class OpenRouterEmbedderConfig(BaseModel):
    """OpenAI-compatible embedder targeting OpenRouter (defaults to nemotron-3.5-embed-1b:free)."""

    type: Literal["openrouter"] = "openrouter"
    model: str = "nvidia/nemotron-3.5-embed-1b:free"
    dim: int = 2048
    api_key: SecretStr | None = None
    base_url: str = "https://openrouter.ai/api/v1"
    site_url: str | None = None
    app_name: str = "OpenRAG"
    max_inputs_per_request: int = 512


class FakeEmbedderConfig(BaseModel):
    type: Literal["fake"] = "fake"
    dim: int = 8
    model_version: str = "fake-embed:0.1"


EmbedderConfig = Annotated[
    OllamaEmbedderConfig | OpenAIEmbedderConfig | OpenRouterEmbedderConfig | FakeEmbedderConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class QdrantStoreConfig(BaseModel):
    type: Literal["qdrant"] = "qdrant"
    host: str
    grpc_port: int = 6334
    prefer_grpc: bool = True
    collection: str
    distance: Literal["cosine"] = "cosine"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 200
    hnsw_ef_search: int = 128
    quantization: Literal["scalar", "none"] = "scalar"


class ChromaStoreConfig(BaseModel):
    """Chroma store config — persistent local folder (default), ephemeral, or HTTP server."""

    type: Literal["chroma"] = "chroma"
    collection: str = "openrag"
    path: str | None = ".openrag/chroma"
    host: str | None = None
    port: int = 8000
    ssl: bool = False
    ephemeral: bool = False


class PgVectorStoreConfig(BaseModel):
    """PostgreSQL + pgvector store config. ``dsn`` is a ``SecretStr`` (never leaks passwords)."""

    type: Literal["pgvector"] = "pgvector"
    dsn: SecretStr
    collection: str = "openrag"
    schema_name: str = "public"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64


class WeaviateStoreConfig(BaseModel):
    """Weaviate v4 store config (local or Weaviate Cloud)."""

    type: Literal["weaviate"] = "weaviate"
    url: str = "http://localhost:8080"
    grpc_port: int = 50051
    api_key: SecretStr | None = None
    collection: str = "Openrag"


class MilvusStoreConfig(BaseModel):
    """Milvus / Milvus Lite store config (local ``.db`` file or remote URI)."""

    type: Literal["milvus"] = "milvus"
    uri: str = ".openrag/milvus.db"
    token: SecretStr | None = None
    collection: str = "openrag"
    consistency_level: Literal["Strong", "Session", "Bounded", "Eventually"] = "Strong"


class LanceDBStoreConfig(BaseModel):
    """LanceDB store config (embedded local directory or LanceDB Cloud URI)."""

    type: Literal["lancedb"] = "lancedb"
    uri: str = ".openrag/lancedb"
    api_key: SecretStr | None = None
    region: str | None = None
    collection: str = "openrag"


class PineconeStoreConfig(BaseModel):
    """Pinecone serverless store config. Exposes ``collection`` as ``{index_name}:{namespace}``."""

    type: Literal["pinecone"] = "pinecone"
    api_key: SecretStr
    index_name: str
    namespace: str = "default"
    host: str | None = None
    cloud: str = "aws"
    region: str = "us-east-1"

    @property
    def collection(self) -> str:
        return f"{self.index_name}:{self.namespace}"


class FakeStoreConfig(BaseModel):
    type: Literal["fake"] = "fake"


StoreConfig = Annotated[
    QdrantStoreConfig
    | ChromaStoreConfig
    | PgVectorStoreConfig
    | WeaviateStoreConfig
    | MilvusStoreConfig
    | LanceDBStoreConfig
    | PineconeStoreConfig
    | FakeStoreConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Top-level pipeline
# ---------------------------------------------------------------------------


class PipelineConfig(BaseModel):
    source: SourceConfig
    parser: ParserConfig
    metadata: MetadataConfig = Field(default_factory=lambda: DefaultMetadataConfig())
    chunker: ChunkerConfig
    embedder: EmbedderConfig
    store: StoreConfig


# ---------------------------------------------------------------------------
# State (incremental-indexing manifest)
# ---------------------------------------------------------------------------


class StateConfig(BaseModel):
    """Where the SQLite state database (manifest, chunk index, locks) lives."""

    model_config = ConfigDict(extra="forbid")  # a typo'd key must not silently move the db

    path: str = ".openrag/state.db"


class ApiConfig(BaseModel):
    """HTTP API limits and settings (M12)."""

    model_config = ConfigDict(extra="forbid")

    max_upload_bytes: int = Field(default=100 * 1024 * 1024, gt=0)


# ---------------------------------------------------------------------------
# Generator (Phase 2A drafting + Phase 2B playground/judge)
# ---------------------------------------------------------------------------


class OllamaGeneratorConfig(BaseModel):
    type: Literal["ollama"] = "ollama"
    host: str = "http://localhost:11434"
    model: str = "llama3.2"
    temperature: float = 0.0
    max_tokens: int | None = None


class OpenAIGeneratorConfig(BaseModel):
    type: Literal["openai"] = "openai"
    model: str = "gpt-4o-mini"
    api_key: SecretStr | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None


class OpenRouterGeneratorConfig(BaseModel):
    """OpenAI-compatible generator targeting OpenRouter (free or paid models)."""

    type: Literal["openrouter"] = "openrouter"
    model: str = "openrouter/free"
    api_key: SecretStr | None = None
    base_url: str = "https://openrouter.ai/api/v1"
    site_url: str | None = None
    app_name: str = "OpenRAG"
    temperature: float = 0.0
    max_tokens: int | None = None


class FakeGeneratorConfig(BaseModel):
    type: Literal["fake"] = "fake"
    model_version: str = "fake-gen:0.1"
    response: str = "fake generated text"


GeneratorConfig = Annotated[
    OllamaGeneratorConfig | OpenAIGeneratorConfig | OpenRouterGeneratorConfig | FakeGeneratorConfig,
    Field(discriminator="type"),
]


# ---------------------------------------------------------------------------
# Evaluator (Phase 2A retrieval + Phase 2B generation)
# ---------------------------------------------------------------------------


class RetrievalEvaluatorConfig(BaseModel):
    """Configuration for deterministic retrieval and chunk-quality evaluation."""

    type: Literal["retrieval"] = "retrieval"
    token_budget: int = 2048
    k_values: list[int] = Field(default_factory=lambda: [5])
    hit_threshold: float = 0.5
    bootstrap_samples: int = 1000
    seed: int = 42

    @model_validator(mode="after")
    def _validate_params(self) -> Self:
        if self.token_budget <= 0:
            raise ValueError("token_budget must be > 0")
        if not self.k_values or any(k <= 0 for k in self.k_values):
            raise ValueError("k_values must be non-empty positive integers")
        if not (0.0 < self.hit_threshold <= 1.0):
            raise ValueError("hit_threshold must be in (0, 1]")
        if self.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples must be >= 0")
        return self


class FakeEvaluatorConfig(BaseModel):
    type: Literal["fake"] = "fake"
    evaluator_version: str = "fake-eval:0.1"


EvaluatorConfig = Annotated[
    RetrievalEvaluatorConfig | FakeEvaluatorConfig,
    Field(discriminator="type"),
]
