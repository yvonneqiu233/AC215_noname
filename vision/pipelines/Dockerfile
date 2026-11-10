# Reuse the exact environment/source snapshot from the successful training run.
FROM us-central1-docker.pkg.dev/new-acp-workspace/pawguide-vision/training@sha256:1d948a585293337d10c8f7fe9889a0b9c3a2876aec2e25ae7ada7e9db0704b6b
COPY pipelines/steps.py /app/pipeline_steps.py
ENTRYPOINT ["/app/.venv/bin/python", "/app/pipeline_steps.py"]
