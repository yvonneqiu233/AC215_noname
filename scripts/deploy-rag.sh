#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PROJECT="new-acp-workspace"
REGION="us-east1"
SERVICE="pawguide-rag-api"
SERVICE_ACCOUNT="214105608631-compute@developer.gserviceaccount.com"

gcloud run deploy "$SERVICE" \
  --source "$ROOT/rag-api" \
  --project "$PROJECT" \
  --region "$REGION" \
  --port 8001 \
  --cpu 2 \
  --memory 2Gi \
  --service-account "$SERVICE_ACCOUNT" \
  --network default \
  --subnet default \
  --vpc-egress private-ranges-only \
  --set-env-vars "CHROMA_HOST=10.142.0.2,CHROMA_PORT=8000" \
  --no-allow-unauthenticated

echo "RAG API deployment completed."
