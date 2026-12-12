#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${1:?Usage: build-vision-image.sh IMAGE_URI}"
MODEL="${VISION_MODEL:-resnet18-grouped-noaug-vertex-v2}"
MODEL_DIR="artifacts/vision/${MODEL}"

# An MS5 deployment supplies the approval receipt. Standalone MS3 builds retain
# the existing DVC restore path when called with an image argument alone.
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
mkdir -p "$BUILD_DIR/checkpoint"
checkpoint="$BUILD_DIR/checkpoint/best.pt"
if [[ $# -ge 2 ]]; then
  uri=$(jq -er '.checkpoint_uri' "$2")
  expected=$(jq -er '.model_sha256' "$2")
  gcloud storage cp "$uri" "$checkpoint"
  printf '%s  %s\n' "$expected" "$checkpoint" | sha256sum --check --status
else
  uvx --from 'dvc[gs]' dvc pull "${MODEL_DIR}.dvc" -r pawguide-storage
  cp "${MODEL_DIR}/best.pt" "$checkpoint"
fi
test -s "$checkpoint"

cp vision/Dockerfile "$BUILD_DIR/Dockerfile"
cp vision/main.py vision/model.py vision/resnet.py "$BUILD_DIR/"
cp vision/pyproject.toml vision/uv.lock "$BUILD_DIR/"

cat >> "$BUILD_DIR/Dockerfile" <<'DOCKERFILE'

COPY checkpoint/best.pt /app/checkpoint/best.pt

DOCKERFILE

# Build and publish production image.
docker build --target inference -t "$IMAGE" "$BUILD_DIR"
docker push "$IMAGE"
