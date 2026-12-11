# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

WORKDIR /build

# Optional extras, e.g. --build-arg EXTRAS="[parsers]" or --build-arg EXTRAS="[chroma]"
ARG EXTRAS=""

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir --prefix=/install ".${EXTRAS}"


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENRAG_STATE__PATH=/var/lib/openrag/state.db

WORKDIR /app

COPY --from=builder /install /usr/local
COPY config.yaml ./config.yaml

RUN useradd --create-home --uid 1000 openrag \
    && mkdir -p /data /var/lib/openrag \
    && chown -R openrag:openrag /app /data /var/lib/openrag

USER openrag

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "open_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
