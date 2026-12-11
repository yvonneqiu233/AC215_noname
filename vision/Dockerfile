# Shared locked environment for offline preparation and online inference.
FROM python:3.11-slim AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Install dependencies before source code so code edits can reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
# Offline job: no API, checkpoint or cloud credentials required.
FROM dependencies AS preparation
COPY vision.py resnet.py prepare_pipeline.py ./
ENTRYPOINT ["uv", "run", "--no-sync", "python", "prepare_pipeline.py"]

# Keep inference last so existing builds still select the API by default.
FROM dependencies AS inference
# Compose mounts best.pt read-only at runtime rather than baking it into the image.
COPY main.py model.py resnet.py ./
EXPOSE 8003
CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003"]
