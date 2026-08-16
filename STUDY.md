# STUDY.md

A running log of new tools, concepts, and techniques encountered while building OpenRAG — so the
human developer learns alongside the build. Add an entry whenever you touch something new.

## How to use this file

When implementation introduces a topic the developer may not know deeply, add a short entry:
- What it is (one paragraph).
- Why we're using it here.
- A reference link (docs/article) to learn more.
- Any gotchas learned in practice.

## Entries

> Newest on top.

### Pydantic Logfire metric API (no `logfire.metrics` namespace) — M3

**What:** Pydantic Logfire (v4.39.0) does **not** expose a `logfire.metrics` sub-namespace. Metrics are
created as top-level functions: `logfire.metric_counter(name, *, unit=..., description=...)`,
`logfire.metric_gauge(...)`, `logfire.metric_histogram(...)`, `logfire.metric_up_down_counter(...)`.
Each returns an OpenTelemetry **proxy instrument** (`_ProxyCounter` / `_ProxyGauge` / `_ProxyHistogram`
/ `_ProxyUpDownCounter`) — Logfire lazily wires these to the real OTel meter only once
`logfire.configure(...)` runs. You record values with `.add(value, attributes={...})` (counters,
histograms, up-down) or `.set(value, attributes={...})` (gauges). `logfire.span("name")` returns a
`logfire.LogfireSpan` (importable as `from logfire import LogfireSpan`) used as a context manager.

**Why here:** M3's `observability/logfire.py` needed a low-cardinality label gate + offline config and
an idea of how span/metric wrappers would later type. The proxy-instrument detail mattered because the
return types are private (`_Proxy*`) and `Gauge` is **not** importable from `opentelemetry.metrics`,
which makes annotating wrapper return types under `mypy --strict` awkward.

**Gotcha learned in practice:** Because the proxies are lazily wired, calling `.add(...)` before
`logfire.configure(...)` is a no-op (no error, no telemetry) — fine for tests, but a footgun if you
expect metrics before config. Also: `logfire.configure(send_to_logfire=False, console=False)` is the
offline/test mode — no network sink, no console handler, so tests stay hermetic.

**Reference:** https://logfire.pydantic.dev/docs/metrics/ · https://logfire.pydantic.dev/docs/spans/

### pydantic-settings YAML + env source ordering — M3

**What:** `pydantic-settings` (v2.14.2) merges multiple "settings sources"; the **order** returned by
`settings_customise_sources(...)` is the **precedence order** (earlier = wins). The built-in sources
are: `init_settings` (constructor kwargs), `env_settings` (environment vars), `dotenv_settings`,
`YamlConfigSettingsSource`, `file_secret_settings`. To load from a YAML file you construct
`YamlConfigSettingsSource(settings_cls, yaml_file=<PATH>, yaml_file_encoding="utf-8")` and return it
from `settings_customise_sources`. **Two sharp edges:** (1) `YamlConfigSettingsSource`'s default
`yaml_file` is `PosixPath('.')` (the *current directory*) — always pass an explicit path or it tries to
read `.` as a YAML file. (2) To let env vars **override** YAML, YAML must enter as the `YamlConfigSource`
in the source tuple (below `env_settings` in order), **not** as init kwargs — if you shove the YAML
through `init_settings`, it sits at the highest precedence and env can no longer win.

**Why here:** `Settings` must load a caller-supplied `config.yaml` in tests while keeping
`OPENRAG_*` env vars able to override it (edge 8.3). `load_settings(config_path)` builds a per-call
dynamic `_Settings(Settings)` subclass that injects the given path into `settings_customise_sources`,
returning `(init, env, dotenv, yaml, file_secret)` — env above yaml. `env_prefix="OPENRAG_"` +
`env_nested_delimiter="__"` lets `OPENRAG_PIPELINE__EMBEDDER__TYPE=ollama` reach the nested
`pipeline.embedder.type` discriminator field.

**Gotcha learned in practice:** Overriding a discriminated-union's `type` tag via env (fake→ollama)
leaves the other union members' leftover fields in the raw env/YAML merge — but Pydantic re-
discriminates to the new member (`OllamaEmbedderConfig`), and since per-provider configs don't set
`extra="forbid"`, the stale fake fields (`dim`, `model_version`) are silently ignored. So env override
of `type` works as long as the target config tolerates the source's extra fields. Use `extra="forbid"`
on `Settings` itself (not the per-provider models) to catch top-level typos without breaking this.

**Reference:** https://docs.pydantic.dev/latest/concepts/pydantic_settings/#merging-config-sources
· https://docs.pydantic.dev/latest/concepts/pydantic_settings/#yaml-settings-source

## Suggested learning tracks (to fill as work progresses)

- **RAG ingestion fundamentals**: chunking strategies (fixed/recursive/semantic/section), trade-offs,
  overlap, why chunking quality dominates retrieval quality.
- **Incremental indexing**: content-addressed identity, chunk stability, idempotent upsert/delete.
- **Embeddings**: embedding models, dimensions, normalization, batching, cost vs. latency.
- **Vector databases**: HNSW/IVF/indexing, distance metrics (cosine/dot), collection management.
- **Plugin architecture**: ABCs, registry patterns, Python entry points.
- **Observability**: structured logging, metrics, tracing for pipelines.
- **Docker Compose**: multi-service orchestration for local-first install.

## Reference: project skills & philosophy

- Superpowers skills (see CLAUDE.md table) — the working methodology.
- Andrej Karpathy skill — first-principles, "build it to truly understand it", verify-by-running-it.