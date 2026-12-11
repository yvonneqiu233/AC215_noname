#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE="${1:?Usage: build-vision-image.sh IMAGE_URI}"
MODEL="${VISION_MODEL:-resnet18-grouped-noaug-vertex-v2}"
MODEL_DIR="artifacts/vision/${MODEL}"

# Restore the versioned model checkpoint.
uvx --from 'dvc[gs]' dvc pull \
  "${MODEL_DIR}.dvc" \
  -r pawguide-storage

test -s "${MODEL_DIR}/best.pt"

# Prepare production build context.
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT

cp vision/Dockerfile "$BUILD_DIR/Dockerfile"
cp vision/main.py vision/model.py vision/resnet.py "$BUILD_DIR/"
cp vision/pyproject.toml vision/uv.lock "$BUILD_DIR/"

mkdir -p "$BUILD_DIR/checkpoint"
cp "${MODEL_DIR}/best.pt" "$BUILD_DIR/checkpoint/best.pt"

cat >> "$BUILD_DIR/Dockerfile" <<'DOCKERFILE'

COPY checkpoint/best.pt /app/checkpoint/best.pt

DOCKERFILE

# Build and publish production image.
docker build --target inference -t "$IMAGE" "$BUILD_DIR"
docker push "$IMAGE"
