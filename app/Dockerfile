# Streamlit calls the backend over HTTP; no dataset or model is needed here.
FROM python:3.13-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /uvx /bin/

WORKDIR /app

# Copy dependency files first so source-only edits can reuse the install layer.
COPY pyproject.toml uv.lock ./

# Install Python dependencies
RUN uv sync --frozen --no-dev

# Copy Streamlit application
COPY main.py puppy_profiles.py ./
COPY assets/ ./assets/
COPY .streamlit/ ./.streamlit/

# Expose Streamlit port
EXPOSE 8501

# Run Streamlit
CMD ["uv", "run", "--no-sync", "streamlit", "run", "main.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
