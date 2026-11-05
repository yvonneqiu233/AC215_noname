
FROM python:3.11-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies
RUN uv sync --frozen --no-dev

# Copy backend source
COPY main.py llm.py ./

# Create runtime directory
RUN mkdir -p /app/runtime

# Default container port
ENV PORT=8080

EXPOSE 8080

# Start FastAPI using the port provided by Cloud Run
CMD ["sh", "-c", "exec uv run --no-sync uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
