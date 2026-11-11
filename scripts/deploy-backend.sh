#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PROJECT="new-acp-workspace"
REGION="us-east1"
SERVICE="pawguide-backend"
SERVICE_ACCOUNT="214105608631-compute@developer.gserviceaccount.com"

RAG_URL="https://pawguide-rag-api-n5druodlpq-ue.a.run.app"
VISION_URL="https://pawguide-vision-api-n5druodlpq-ue.a.run.app"

gcloud run deploy "$SERVICE" \
  --source "$ROOT/backend" \
  --project "$PROJECT" \
  --region "$REGION" \
  --port 8000 \
  --cpu 1 \
  --memory 512Mi \
  --service-account "$SERVICE_ACCOUNT" \
  --set-env-vars "RAG_API_URL=$RAG_URL,VISION_API_URL=$VISION_URL,RAG_AUTH_ENABLED=true,VISION_AUTH_ENABLED=true,GCP_PROJECT=$PROJECT,GCP_LOCATION=global,GEMINI_MODEL=gemini-3.5-flash-lite"

echo "Backend deployment completed."
