# Package online inference only; training and dataset preparation run separately.
FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# Install dependencies before source code so code edits can reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
# Compose mounts best.pt read-only at runtime rather than baking it into the image.
COPY main.py model.py resnet.py ./
EXPOSE 8003
CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8003"]
