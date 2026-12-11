# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in OpenRAG, please **do not** open a public GitHub issue.

Instead, report it privately via GitHub Security Advisories on this repository (or contact the maintainer directly via the GitHub profile). Please include:
- A clear description of the vulnerability and potential impact
- Steps to reproduce or a minimal proof of concept
- Any suggested mitigation or patch

We aim to acknowledge reports within 72 hours and provide a fix or mitigation plan promptly.

## Deployment Security Notes (v0.1.0)

> **Important:** OpenRAG `v0.1.0` does **not** include built-in authentication or RBAC on its FastAPI HTTP API (`/api/v1/*`) or Web Dashboard (`/`).

To run OpenRAG safely:
1. **Keep the server bound to localhost** (`openrag serve` defaults to `127.0.0.1:8000`, and `docker-compose.yml` binds `127.0.0.1:8000:8000`).
2. **Never expose port `8000` directly to the public internet.** If remote access is required, place OpenRAG behind an authenticated reverse proxy (e.g., Nginx, Caddy, Traefik, or Tailscale) with TLS and access controls.
3. **Protect API keys:** Store provider secrets (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, Pinecone/Weaviate/Postgres credentials) in environment variables or a gitignored `.env` file. OpenRAG redacts `SecretStr` fields as `**********` in `/api/v1/config` and the Web Dashboard, and never writes secrets back to `config.yaml`.
4. **Upload limits:** `POST /api/v1/docs/upload` streams uploads in 1 MiB chunks, sanitizes filenames against path traversal, validates file extensions against configured parsers, and enforces `api.max_upload_bytes` (default `100 MiB`, configurable via `OPENRAG_API__MAX_UPLOAD_BYTES`).
