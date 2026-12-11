# Online retrieval image: the Chroma index is restored by a separate service.
# The sentence encoder is loaded when the API starts and may download its weights.
# Use a lightweight Python 3.11 image as the base environment.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-install-project --no-dev

# Copy the API entry point and retrieval logic into the container.
COPY main.py retrieve.py ./

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8001

# Start the FastAPI application using Uvicorn.
# main:app refers to the FastAPI instance named "app" in main.py.
# 0.0.0.0 allows requests from other containers through the Docker network.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
