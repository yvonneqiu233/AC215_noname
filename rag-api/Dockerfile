# Use a lightweight Python 3.11 image as the base environment.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-install-project

# Copy the API entry point and retrieval logic into the container.
COPY main.py retrieve.py ./

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8001

# Start the FastAPI application using Uvicorn.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]