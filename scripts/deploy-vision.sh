
#!/usr/bin/env bash
set -euo pipefail

# PawGuide MS3 Vision API deployment
PROJECT="new-acp-workspace"
REGION="us-east1"
SERVICE="pawguide-vision-api"

MODEL="resnet18-grouped-noaug-vertex-v2"
MODEL_DIR="artifacts/vision/${MODEL}"

# Run from the repository root.
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

# Restore the DVC-tracked model.
uvx --from 'dvc[gs]' dvc pull \
  "${MODEL_DIR}.dvc" \
  -r pawguide-storage

test -f "${MODEL_DIR}/best.pt" || {
  echo "Missing checkpoint: ${MODEL_DIR}/best.pt"
  exit 1
}

# Create a clean, temporary Docker build context.
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT

cp vision/Dockerfile "$BUILD_DIR/Dockerfile"
cp vision/main.py vision/model.py vision/resnet.py "$BUILD_DIR/"
cp vision/pyproject.toml vision/uv.lock "$BUILD_DIR/"

mkdir -p "$BUILD_DIR/checkpoint"
cp "${MODEL_DIR}/best.pt" "$BUILD_DIR/checkpoint/best.pt"

# Extend the inference image with the selected checkpoint.
cat >> "$BUILD_DIR/Dockerfile" <<'EOF'

COPY checkpoint/best.pt /app/checkpoint/best.pt
EOF

echo "Deploying ${MODEL} to ${SERVICE}..."

gcloud run deploy "$SERVICE" \
  --source "$BUILD_DIR" \
  --project="$PROJECT" \
  --region="$REGION" \
  --port=8003 \
  --memory=2Gi \
  --cpu=2 \
  --timeout=120 \
  --concurrency=4 \
  --set-env-vars="VISION_MODE=resnet18,VISION_DEVICE=cpu,VISION_CHECKPOINT=/app/checkpoint/best.pt" \
  --no-allow-unauthenticated

echo "Deployment completed."
