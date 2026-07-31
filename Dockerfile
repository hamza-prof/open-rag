FROM python:3.11-slim AS base

WORKDIR /app

# Install the package (core deps only; use .[dev] locally, .[parsers] at M5).
COPY pyproject.toml ./
COPY src ./src
COPY README.md LICENSE ./

RUN pip install --no-cache-dir -e "."

COPY . .

CMD ["uvicorn", "open_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]