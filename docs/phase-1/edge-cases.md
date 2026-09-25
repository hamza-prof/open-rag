# Phase 1 — Edge-Case Registry (the test registry)

Every edge case that Phase 1 must handle, mapped to the **milestone** and **interface** that owns
it and the **test** that must cover it. An edge case with no owning test is a plan gap — fix it
before the milestone is declared done.

> **Conventions**
> - `Status`: `planned` (test not yet written) · `test-written` · `passing` · `gap` (no owner yet).
> - Test names are *intended* names; create them during the milestone's TDD cycle (write the test
>   first). Adjust names as needed but keep coverage.
> - Source catalog: `docs/implementation-plan.md` §18 (consolidated) + per-stage edge cases in §9/§10.

Legend: M-id = milestone (see `progress.md`); Interface = the contract the test belongs to.

---

## 1. DocumentSource (M4) — `DocumentSource` contract

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 1.1 | Empty directory | `list_documents()` returns `[]` (no error) | `test_local_source_empty_dir` | passing (M4) |
| 1.2 | Nested subdirectories | walks recursively, returns all supported files | `test_local_source_nested` | passing (M4) |
| 1.3 | Unsupported file types | skipped (or raised per config), never crashes | `test_local_source_unsupported_types_skipped` | passing (M4) |
| 1.4 | Symlinks | followed or skipped per policy; no infinite loop (cycle detection) | `test_local_source_symlink_cycle_no_infinite_loop` | passing (M4) |
| 1.5 | Permission error on a file/dir | **raises**, does not silently truncate the set | `test_local_source_permission_error_raises` | passing (M4) |
| 1.6 | Huge directory | streams/lazy-iterates; bounded memory | `test_local_source_large_dir_streaming` | passing (M4) |
| 1.7 | Empty file (0 bytes) | listed but flagged; parser decides | `test_local_source_empty_file_listed` | passing (M4) |
| 1.8 | Duplicate content at two paths | both listed; de-dup is the indexer's job (refcounting) | `test_local_source_same_content_two_paths` | passing (M4) |

## 2. Parser (M5a/b/c) — `Parser` contract

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 2.1 | Empty file | `ParsedDocument` with zero elements (not an error) | `test_parser_empty_file` | passing (M5a; M5c: html/txt whitespace-only → valid empty doc — `test_empty_html_is_valid_empty_document`, `test_whitespace_only_is_valid_empty_document`) |
| 2.2 | Malformed/corrupt input | raises a typed `ParseError`, no partial silent output | `test_parser_corrupt_input_raises` | passing (M5b: `CorruptDocumentError`; M5a markdown unchanged — 2.1 stays valid) |
| 2.3 | Huge file (streaming + memory) | bounded peak memory (<150MB for large PDF) | `test_parser_large_pdf_memory` | passing (M5b, budget recalibrated 600MB marginal — see progress.md Issues) |
| 2.4 | Binary blob mislabeled as text | detected + raised, not decoded as garbage | `test_parser_binary_as_text_raises` | passing for PDF (M5b) + HTML/DOCX/TXT (M5c: NUL sniff / `BadZipFile` → `CorruptDocumentError`); tests `test_binary_blob_raises_corrupt` (encoding/html/txt) + `test_garbage_bytes_raise_corrupt`/`test_zip_but_not_docx_raises_corrupt` (docx) |
| 2.5 | Non-UTF-8 / BOM / CJK / RTL | encoding detected (chardet/charset-normalizer); text preserved | `test_parser_non_utf8_encoding` | passing (M5c: charset-normalizer via `parsers/_encoding.py`; latin-1/cp1250 ambiguity accepted — see notes). RTL text extraction deferred (see notes below) |
| 2.6 | Password-protected PDF | typed `ParseError` (not a hang/crash) | `test_pdf_password_protected` | passing (M5b: `PasswordProtectedError` via `/Encrypt` sniff) |
| 2.7 | Scanned PDF (image-only) | OCR path via Docling produces text (or flagged unsupported) | `test_pdf_scanned_ocr` | passing (M5b: RapidOCR, `slow`-marked) |
| 2.8 | Multi-column layout | reading order preserved (Docling) | `test_pdf_multi_column` | xfail (M5b: docling layout model merges synthetic 2-col page; custom column detection deferred) |
| 2.9 | Tables (image, multi-page, merged cells) | extracted as `TableData` with spans | `test_pdf_tables` / `test_md_tables` | `test_md_tables` passing (M5a); `test_pdf_tables` passing (M5b: TableFormer, grid + spans) |
| 2.10 | Footnotes / form fields | preserved or flagged, not dropped silently | `test_pdf_footnotes_preserved` | footnotes passing (M5b); AcroForm detection deferred (see notes below) |
| 2.11 | No headings (flat doc) | empty heading hierarchy, not an error | `test_md_no_headings` | passing (M5a) |
| 2.12 | Frontmatter only (no body) | metadata captured, zero elements | `test_md_frontmatter_only` | passing (M5a) |
| 2.13 | Code blocks / inline code | preserved verbatim in element text | `test_md_code_blocks` | passing (M5a) |
| 2.14 | Unicode/emoji in text | preserved exactly | `test_parser_unicode_emoji` + `test_parser_strips_bom` | passing (M5a/M5b; M5c: html/txt/docx unicode+emoji+CJK+RTL preserved — `test_unicode_emoji_cjk_preserved`, `test_unicode_emoji_cjk_rtl_preserved`) |
| 2.15 | Determinism | same input + same `parser_version` → identical elements + order | `test_parser_deterministic` | passing (M5a; M5b: double-parse `to_json` equality; M5c: html/txt/docx inherit the double-parse contract via their `ParserContract` suites) |

**M5b notes (2026-09-01):**
- **2.8 xfail (strict=False):** docling's layout model merges the synthetic two-column fixture page
  into a single text block, so reading order follows draw order. Reading order is delegated to
  docling (Decision A1 — no second layout library); a custom column-detection pass is deferred. If
  docling starts splitting the fixture, the xfail flips to a real pass automatically.
- **pikepdf repair-retry (2.2 enhancement):** deferred — would add a non-MIT dependency
  (contradicts Decision A1's MIT-only licensing); docling's own error surface is typed-mapped.
- **AcroForm detection (2.10 second half):** deferred — form fields are rare in corpus documents;
  footnote preservation is covered.
- **RTL text (2.5 partial):** RTL text is now *preserved exactly* through the M5c decode path
  (2.5 passing); RTL-aware *extraction* (base direction detection, bidi handling) remains deferred.
- **2.3 budget recalibration:** the plan's <150MB estimate was unmeetable with docling 2.123.1
  (measured marginal peak ~3.7-4 MB/page; no documented option reduces it). Recalibrated to 600MB
  marginal post-warm-up per plan step 14 ("calibrate against real run, keep headroom") — full
  evidence in progress.md Issues log. Also: docling's default threaded backend was found flaky
  (page loss + segfault) → parser pins `DoclingParseDocumentBackend`.

**M5c notes (2026-09-02):**
- **2.5 latin-1-family ambiguity:** charset-normalizer's coherence scoring needs realistic text
  length — a short phrase can match an unrelated encoding (e.g. cp1006, mojibake); at sentence
  length it answers cp1250/cp1252/latin-1 with identical `é` mapping. Accepted as inherent to
  detection; documented in `parsers/_encoding.py`.
- **2.4 vs 2.5 conflict (UTF-16/32 BOM text):** UTF-16/32 text contains NUL bytes, so the NUL
  binary-sniff would refuse it — BOM-prefixed input skips the sniff and goes straight to detection.
- **HTML hybrid (user-approved deviation):** trafilatura metadata + bs4/lxml structural walk —
  trafilatura-only flattens headings/tables into plain text.
- **DOCX synthetic pages:** `page_number` increments at explicit `w:br[@w:type="page"]` only;
  python-docx cannot see Word's rendered pagination — approximate by construction. Page breaks
  inside table cells are not counted (body paragraphs only — reviewed limitation, accepted).
- **HTML pruning vs headings (review fix, 2026-09-02):** boilerplate containers that contain real
  headings (e.g. `<header><h1>`) are unwrapped, not decomposed — `<header>` wrapping the article's
  `<h1>` is a common pattern; pruning must not delete the main heading. Deeply nested HTML
  (recursion-limit) is mapped to `CorruptDocumentError`, never an escaping `RecursionError`.

## 3. MetadataExtractor (M6) — `MetadataExtractor` contract

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 3.1 | Missing fields (no frontmatter/tags) | returns defaults/None, no error | `test_metadata_missing_fields` | planned |
| 3.2 | Duplicate doc_ids | detected; deterministic resolution (not silent overwrite) | `test_metadata_duplicate_ids` | planned |
| 3.3 | None / empty values | handled, no crash | `test_metadata_none_values` | planned |
| 3.4 | Idempotency | extract twice → same result | `test_metadata_idempotent` | planned |

## 4. Chunker (M7) — `Chunker` contract

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 4.1 | `chunk_size <= 0` | raises `ConfigError` (not silent zero/negative) | `test_chunker_invalid_size` | planned |
| 4.2 | `overlap >= chunk_size` | raises `ConfigError` | `test_chunker_overlap_ge_size` | planned |
| 4.3 | `overlap < 0` | raises `ConfigError` | `test_chunker_negative_overlap` | planned |
| 4.4 | Doc smaller than `chunk_size` | single chunk, no padding error | `test_chunker_doc_smaller_than_size` | planned |
| 4.5 | Empty document → `[]` | returns empty list (no empty chunks) | `test_chunker_empty_doc` | planned |
| 4.6 | Single huge paragraph | split at token boundary, no oversize chunk | `test_chunker_huge_paragraph` | planned |
| 4.7 | Unicode/emoji token boundaries | no split mid-codepoint/emoji | `test_chunker_unicode_boundaries` | planned |
| 4.8 | Chunk crossing a heading | section chunker respects heading boundary | `test_chunker_no_heading_cross` | planned |
| 4.9 | Code blocks | kept intact (not split mid-block) where possible | `test_chunker_code_block_intact` | planned |
| 4.10 | Tables | chunked as a unit or with explicit handling | `test_chunker_table_unit` | planned |
| 4.11 | Stable chunk IDs across re-runs | same input+strategy_version → identical IDs + order | `test_chunker_stable_ids` | planned |
| 4.12 | Chunk_id collision across docs | namespaced by doc_id → no collision | `test_chunk_id_namespaced_by_doc` | passing (M2) |

## 5. Embedder (M8) — `Embedder` contract

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 5.1 | `[]` input → `[]` output | no API call made; returns `[]` | `test_embedder_empty_list` | planned |
| 5.2 | Empty string input | returns a vector (or defined sentinel), no error | `test_embedder_empty_string` | planned |
| 5.3 | Oversize input | truncate/chunk per policy, no error | `test_embedder_oversize` | planned |
| 5.4 | Mid-batch failure | failed items retried; successful items not re-billed/lost | `test_embedder_mid_batch_failure` | planned |
| 5.5 | 429 / rate limit | tenacity backoff, eventual success or typed error | `test_embedder_rate_limit_retry` | planned |
| 5.6 | Dim mismatch (model vs collection) | detected; refuses to serve mismatched index | `test_embedder_dim_mismatch` | planned |
| 5.7 | Dim drift across calls | hosted non-determinism within cosine tolerance (Decision C) | `test_embedder_cosine_tolerance` | planned |
| 5.8 | Cache hit by `model_version+content_hash` | no repeat API call; returns cached vector | `test_embedder_cache_hit` | planned |
| 5.9 | Ollama deterministic across runs | same input → identical vectors (local) | `test_ollama_deterministic` | planned |
| 5.10 | Provider swap = zero code changes | switch `embedder.type` in config; both pass same suite | `test_embedder_provider_swap` | planned |

## 6. VectorStore (M9) — `VectorStore` contract (testcontainers)

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 6.1 | Missing collection → auto-create | creates with configured dim/distance/quant | `test_vs_auto_create_collection` | planned |
| 6.2 | Dim mismatch on upsert | typed error, no partial write | `test_vs_dim_mismatch` | planned |
| 6.3 | Empty batch upsert | no-op, no error | `test_vs_empty_batch_noop` | planned |
| 6.4 | Delete missing ids | no-op, no error | `test_vs_delete_missing_noop` | planned |
| 6.5 | Concurrent upsert same id | last-write-wins; no corruption (idempotent overwrite) | `test_vs_concurrent_upsert_same_id` | planned |
| 6.6 | Huge batch | chunked internally; bounded memory | `test_vs_huge_batch_chunking` | planned |
| 6.7 | Connection drop mid-op | retry; idempotent op resumes cleanly | `test_vs_connection_drop_retry` | planned |
| 6.8 | Score normalization 0..1 | cosine scores returned in [0,1] | `test_vs_score_normalization` | planned |
| 6.9 | Filter DSL → Qdrant | canonical filter transpiled correctly | `test_vs_filter_translation` | planned |
| 6.10 | Collection metadata gates model/dim | refuses mismatched embed model | `test_vs_collection_metadata_gate` | planned |

## 7. Incremental indexing (M10) — integration

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 7.1 | **Re-ingest unchanged = no-op** | `num_unchanged==N`, **zero embed calls, zero vector writes** | `test_incremental_unchanged_noop` (defining test) | planned |
| 7.2 | Modified doc → fewer chunks | orphans deleted; only changed chunks re-embedded | `test_incremental_modified_fewer_chunks` | planned |
| 7.3 | Modified doc → more chunks | new chunks embedded + upserted; existing unchanged skipped | `test_incremental_modified_more_chunks` | planned |
| 7.4 | Deleted doc | vectors + manifest row gone | `test_incremental_deleted_doc` | planned |
| 7.5 | Moved doc (same content, new path) | path mapping updated; **zero embedding** | `test_incremental_moved_doc` | planned |
| 7.6 | Same content at two paths (refcounting) | both kept; deleting one does not remove vectors | `test_incremental_refcount_two_paths` | planned |
| 7.7 | mtime changed but content identical | no-op (content hash is the gate, not mtime) | `test_incremental_mtime_only_noop` | planned |
| 7.8 | Concurrent ingestion same doc | serialized via lock; no duplicate/corruption | `test_incremental_concurrent_same_doc` | planned |
| 7.9 | Permission error on source → abort | **deletes nothing**; permission error ≠ deletion | `test_incremental_permission_error_aborts` | planned |
| 7.10 | Manifest corruption / stale `in_progress` | janitor reconciles; no orphan vectors | `test_incremental_janitor_reconcile` | planned |
| 7.11 | Vector-store data loss (backfill) | janitor backfills missing vectors from manifest | `test_incremental_backfill_after_loss` | planned |
| 7.12 | Crash mid-upsert (saga) | row stays `in_progress`; restart re-upserts (idempotent) or marks failed | `test_incremental_crash_recovery` | planned |
| 7.13 | Empty incoming list (would wipe) | **refuse to sync**; guard large deletion counts | `test_incremental_refuse_empty_wipe` | planned |

## 8. Config / registry (M3) — `PluginRegistry` + config

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 8.1 | Unknown `type` string | validation rejects with a helpful error naming valid types | `test_config_unknown_type_rejected` | passing (M3) |
| 8.2 | Missing discriminator (`type`) | validation error pointing at the missing field | `test_config_missing_discriminator` | passing (M3) |
| 8.3 | Env override of nested field | `OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama` applied | `test_config_env_override` | passing (M3) |
| 8.4 | Bad plugin `ImportError` | isolated; can't kill registry discovery | `test_registry_bad_plugin_isolated` | passing (M3) |
| 8.5 | Secret leakage in serialized config | secrets redacted (SecretStr) | `test_config_no_secret_leak` | passing (M3) |
| 8.6 | Registry validation at startup | unknown provider fails fast, not at first use | `test_registry_unknown_raises_with_available` + `test_registry_fail_fast_at_startup` | passing (M3) |

## 9. Pipeline / orchestration (M11) — integration

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 9.1 | Per-doc failure doesn't abort whole run | failed doc logged; run continues (configurable) | `test_pipeline_per_doc_continue` | planned |
| 9.2 | Re-run unchanged corpus = no-op | end-to-end: zero embed calls, zero writes | `test_pipeline_rerun_noop` | planned |
| 9.3 | Index queryable after ingest | `search` returns ingested doc in top-k (smoke) | `test_pipeline_search_returns_doc` | planned |
| 9.4 | `RunReport` correct counts | added/modified/unchanged/deleted/failed tally | `test_run_report_counts` | planned |

## 10. API (M12) — endpoint tests

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 10.1 | Large upload streaming | streamed to disk; bounded memory | `test_api_large_upload_streaming` | planned |
| 10.2 | Upload idempotency | same file twice → one doc, no duplicate ingest | `test_api_upload_idempotent` | planned |
| 10.3 | Job status lifecycle | pending→running→done/failed transitions correct | `test_api_job_status` | planned |
| 10.4 | Invalid job request | 4xx with helpful error | `test_api_invalid_job_request` | planned |

## 11. Observability (M14)

| # | Edge case | Expected behavior | Test | Status |
|---|---|---|---|---|
| 11.1 | Tests run offline (no network sink) | Logfire `send_to_logfire=False` in tests; no network | `test_observability_offline` | planned |
| 11.2 | Low-cardinality metric labels | `doc_id`/`run_id` are log fields, not labels | `test_logfire_forbidden_label_rejected` | passing (M3) |

---

## Summary counts

| Section | Edge cases | Status planned | test-written | passing | gap |
|---|---|---|---|---|---|
| 1 DocumentSource | 8 | 0 | 0 | 8 | 0 |
| 2 Parser | 15 | 8 | 0 | 7 | 0 |
| 3 Metadata | 4 | 4 | 0 | 0 | 0 |
| 4 Chunker | 12 | 11 | 0 | 1 | 0 |
| 5 Embedder | 10 | 10 | 0 | 0 | 0 |
| 6 VectorStore | 10 | 10 | 0 | 0 | 0 |
| 7 Incremental | 13 | 13 | 0 | 0 | 0 |
| 8 Config/registry | 6 | 0 | 0 | 6 | 0 |
| 9 Pipeline | 4 | 4 | 0 | 0 | 0 |
| 10 API | 4 | 4 | 0 | 0 | 0 |
| 11 Observability | 2 | 1 | 0 | 1 | 0 |
| **Total** | **88** | **65** | **0** | **23** | **0** |

> Update the counts as tests move from `planned` → `test-written` → `passing`. The total (88) is the
> Phase 1 edge-case coverage target — every row must reach `passing` before Phase 1's exit gate.