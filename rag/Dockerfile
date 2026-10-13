
FROM python:3.11-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency definitions first
COPY pyproject.toml uv.lock ./

# Install dependencies using the lock file
RUN uv sync --frozen --no-install-project

# Copy application code
COPY . .

# Use the container's virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Temporary command to verify the environment
CMD ["python", "-c", "import fitz, chromadb, fastapi; print('RAG container ready')"]
