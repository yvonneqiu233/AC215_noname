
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

# --------------------------------------------------
# Run the complete RAG indexing pipeline
# The pipeline reads DVC-tracked PDFs from a bind mount.
# --------------------------------------------------

CMD ["python", "run_pipeline.py"]