# Changelog

All notable changes to OpenRAG are documented in this file.

## [0.1.0] - 2026-12-11

Initial public open-source release of the **OpenRAG** deterministic RAG ingestion and retrieval-evaluation platform.

### Added
- **Plugin Architecture & Config Engine:** ABC + Protocol interfaces, hybrid decorator + `entry_points` `PluginRegistry`, and discriminated-union Pydantic v2 `Settings` (`OPENRAG_` env overrides > YAML > defaults).
- **Document Sources & Parsers:** `LocalFolderSource`, `UploadSource`, and `AutoParser` routing across `MarkdownParser` (`markdown-it-py`), `PDFParser` (Docling, layout + tables), `HTMLParser` (Trafilatura + BeautifulSoup fallback), `DocxParser` (`python-docx`), and `TxtParser` (`charset-normalizer`).
- **Element-Aware Chunkers:** `RecursiveChunker`, `FixedChunker`, `SectionChunker`, and `SemanticChunker` (cosine similarity drops across sentence embeddings) with deterministic chunk IDs and atomic table/code preservation.
- **Embedders & Generators:** `OllamaEmbedder`, `OpenAIEmbedder`, `OpenRouterEmbedder` (with deduplication, SQLite embedding cache, client-side token truncation, and `Retry-After` backoff), plus `OllamaGenerator`, `OpenAIGenerator`, and `OpenRouterGenerator`.
- **7 Swappable Vector Stores:** `QdrantVectorStore` (gRPC, INT8 scalar quantization), `ChromaVectorStore`, `LanceDBVectorStore`, `MilvusVectorStore`, `PgVectorStore`, `WeaviateVectorStore`, and `PineconeVectorStore` behind a shared contract suite with dimension/model gates and normalized `[0, 1]` cosine scores.
- **Crash-Safe Incremental Indexing:** SQLite WAL manifest + chunk index + embedding cache, two-level hash diffs (document + chunk), move detection (0 re-embeds), manifest-first saga, per-collection single-writer lock, large-deletion wipe guard, and self-healing janitor (`openrag clean`).
- **Phase 2A Retrieval Evaluation (`openrag eval`):** Golden JSONL dataset validator (`validate`), LLM-assisted verbatim-quote drafter (`draft`), cached parameter sweeps & live-store scoring (`run`, equal-token-budget Hit/Recall/Precision/MRR/NDCG + chunk `evidence_split_rate` + 95% bootstrap CIs), paired A/B comparison (`compare`), and pure-Python pytest regression gate (`assert_eval_passes`).
- **CLI, FastAPI Web API & Offline Web Dashboard:** `openrag ingest | status | clean | dry-run | serve | eval`, FastAPI endpoints (`/health`, `/metrics`, `/api/v1/*`, `/api/v1/clean`, `/api/v1/playground/*`, `/api/v1/eval/*`, SSE `/api/v1/logs`), and a zero-CDN Jinja2 + HTMX Web Dashboard (`/`, `/playground`, `/eval`, `/upload`, `/jobs`, `/documents`, `/settings`, `/config`, `/plugins`, `/logs`).
- **Reproducible Public Benchmarks & Eval Performance:** Reproducible benchmark suite (`benchmarks/`) on BEIR SciFact (1,000 docs / 300 queries), AllenAI QASPER v0.3 (60 papers / 177 verbatim queries), and 1,000-doc incremental indexing, plus vectorized `InMemoryRetriever` scoring and O(N) anchor-window span matching.
- **Observability, Packaging & Docker Deployment:** PEP 561 `py.typed`, `CODE_OF_CONDUCT.md`, GitHub Release / PyPI workflow, offline-safe Pydantic Logfire spans/metrics with low-cardinality label gating, Prometheus `GET /metrics`, multi-stage non-root `Dockerfile`, and `docker-compose.yml`.
