# Online retrieval image: the Chroma index is restored by a separate service.
# The sentence encoder is loaded when the API starts and may download its weights.
# Use a lightweight Python 3.11 image as the base environment.
FROM python:3.11-slim

# Copy uv and uvx from the official uv image for dependency management.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set /app as the working directory inside the container.
WORKDIR /app

# Copy dependency definitions before the source code to improve Docker build caching.
COPY pyproject.toml uv.lock ./

# Install locked dependencies into the virtual environment.
# --frozen uses the existing lock file without updating it.
# --no-install-project skips installing the local project itself.
RUN uv sync --frozen --no-install-project

# Copy the API entry point and retrieval logic into the container.
COPY main.py retrieve.py ./

# Make the virtual environment's executables available by default.
ENV PATH="/app/.venv/bin:$PATH"

# Document that the API listens on port 8001 inside the container.
# Actual host port mapping is configured separately in docker-compose.yaml.
EXPOSE 8001

# Start the FastAPI application using Uvicorn.
# main:app refers to the FastAPI instance named "app" in main.py.
# 0.0.0.0 allows requests from other containers through the Docker network.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
