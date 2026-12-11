# Contributing to OpenRAG

Thank you for your interest in contributing to **OpenRAG**!

## Development Setup

OpenRAG requires **Python 3.11+**.

```bash
git clone https://github.com/hamza-prof/open-rag.git
cd open-rag
python -m venv .venv
source .venv/bin/activate

# Core + dev tools (fast)
pip install -e ".[dev]"

# Optional: heavy document parsers (PDF via Docling, HTML, DOCX, TXT)
pip install -e ".[dev,parsers]"

# Optional: additional vector store SDKs (chroma, pgvector, weaviate, milvus, lancedb, pinecone)
pip install -e ".[dev,stores]"
```

## Quality Gates

Every pull request must pass all three checks cleanly:

```bash
ruff check .
ruff format --check .
mypy src/open_rag
LOGFIRE_SEND_TO_LOGFIRE=false pytest -q -m "not ollama and not openai and not openrouter and not live_stores"
```

## Adding a New Plugin

Every stage (`DocumentSource`, `Parser`, `MetadataExtractor`, `Chunker`, `Embedder`, `VectorStore`, `Generator`, `Evaluator`) is a plugin behind an ABC + Protocol in `src/open_rag/interfaces/`:

1. Implement the interface in a new module (or external package) with a Pydantic config model (`type: Literal["your_name"]`).
2. Register it with `@register("<kind>", "<name>", config_model=...)` and add an entry point in `pyproject.toml`.
3. Add a contract test file in `tests/contracts/` subclassing the interface's shared contract suite — **zero edits to pipeline core code should be needed**.
4. Keep external SDK imports lazy (`require_sdk` / inside methods) so base installs stay lightweight.
5. Never put high-cardinality IDs (`doc_id`, `run_id`, `chunk_id`) in metric labels — only span/log attributes.

## Running Optional Live Integration Tests

Live tests are opt-in and skipped automatically when services or API keys are absent:

```bash
# Local Qdrant container + Ollama
pytest tests/integration/ -m "integration"

# Real vector store backends (local/Docker)
pytest tests/integration/test_stores_live.py -m "live_stores"

# Opt-in cloud provider checks (uses real API credits — set billing limits!)
OPENAI_API_KEY=sk-... pytest tests/integration/test_openai_live.py -m "openai"
```

## Pull Request Guidelines

- Keep PRs focused on a single feature, plugin, or bug fix.
- Write failing tests first (TDD) and verify existing contract tests still pass.
- Never commit `.env`, API keys, or local `.openrag/` state files.
- Participation in this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
