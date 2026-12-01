#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

PROJECT="new-acp-workspace"
REGION="us-east1"
SERVICE="pawguide-backend"

SERVICE_ACCOUNT="214105608631-compute@developer.gserviceaccount.com"

RAG_URL="https://pawguide-rag-api-n5druodlpq-ue.a.run.app"
VISION_URL="https://pawguide-vision-api-n5druodlpq-ue.a.run.app"

# Cloud SQL configuration
INSTANCE_CONNECTION_NAME="${PROJECT}:${REGION}:pawguide-db"
DB_NAME="pawguide"
DB_USER="pawguide_app"

# GCS configuration
UPLOAD_BUCKET="new-acp-workspace-pawguide-uploads"

# Secret Manager
SECRET_VERSION=1

gcloud run deploy "$SERVICE" \
  --source "$ROOT/backend" \
  --project "$PROJECT" \
  --region "$REGION" \
  --port 8000 \
  --cpu 1 \
  --memory 512Mi \
  --service-account "$SERVICE_ACCOUNT" \
  --update-env-vars "RAG_API_URL=$RAG_URL,VISION_API_URL=$VISION_URL,RAG_AUTH_ENABLED=true,VISION_AUTH_ENABLED=true,GCP_PROJECT=$PROJECT,GCP_LOCATION=global,GEMINI_MODEL=gemini-3.5-flash-lite,ENABLE_RAG_EVAL_LOGGING=false,DATABASE_BACKEND=postgresql,IMAGE_STORAGE_BACKEND=gcs,INSTANCE_CONNECTION_NAME=$INSTANCE_CONNECTION_NAME,DB_NAME=$DB_NAME,DB_USER=$DB_USER,UPLOAD_BUCKET=$UPLOAD_BUCKET" \
  --update-secrets "DB_PASSWORD=pawguide-db-password:$SECRET_VERSION"