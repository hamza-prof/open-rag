# OpenRAG Ingestion Platform

A production-grade, open-source **RAG ingestion** framework — the part of a RAG system that turns
raw documents into searchable vector indexes. The initial objective is the best open-source
ingestion framework before introducing AI agents. Phase 1 is deterministic and reproducible;
agents arrive in Phase 3.

> **Status:** scaffolding. See `PROGRESS.md` for what's implemented and `docs/implementation-plan.md`
> for the milestone plan.

## Pipeline

```
DocumentSource → Parser → MetadataExtractor → Chunker → Embedder → VectorStore
                                        ↑
                          IncrementalIndexer (add/modify/delete diffs)
```

Every stage is a plugin behind an interface (`Parser`, `Chunker`, `Embedder`, `VectorStore`,
`MetadataExtractor`, `DocumentSource`). New providers are added by configuration, without editing
existing code. See `ARCHITECTURE.md`.

## Command line

```bash
uv pip install -e ".[dev,parsers]"   # installs the `openrag` command
docker compose up -d qdrant          # vector store; Ollama must be running for embeddings

openrag ingest                       # index the folder in config.yaml, live progress per file (re-runs only touch changes)
openrag ingest --quiet               # same, summary only
openrag ingest --force               # allow a run that deletes most/all of the index
openrag status                       # what is indexed
openrag clean                        # repair: orphan vectors, missing vectors, crashed runs

# try setups on your documents without writing anything
openrag dry-run --chunker recursive,section --chunk-size 256,512,1024
openrag dry-run --chunk-size 256,1024 --query "how do refunds work?" \
                --model nomic-embed-text,bge-m3-cpu@1024
```

`parser: {type: auto}` in `config.yaml` picks the parser per file (`.md .pdf .html .docx .txt`);
`state.path` sets where the incremental-indexing database lives.

## Quickstart (planned)

```bash
docker compose up -d                 # app + Qdrant
uvicorn open_rag.api.main:app --reload
```

## Documentation

- `CLAUDE.md` — engineering contract & working methodology.
- `ARCHITECTURE.md` — complete architecture.
- `PROJECT-STRUCTURE.md` — directory/file layout.
- `PROGRESS.md` — implementation + bug/fix log.
- `STUDY.md` — learning notes for new tools/concepts.
- `docs/implementation-plan.md` — detailed, research-backed Phase 1 build plan.
- `docs/architecture-diagram.md` — Mermaid + ASCII architecture diagrams.
- `docs/phase-wise-implementation-plans.md` — long-term roadmap.

## Roadmap (summary)

1. Production ingestion platform (current)
2. Evaluation framework
3. Agentic ingestion
4. Enterprise features
5. Complete agentic RAG platform

See `docs/phase-wise-implementation-plans.md` for detail.