
#!/usr/bin/env bash

set -euo pipefail

# Resolve the repository root directory.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Google Cloud deployment configuration.
PROJECT="new-acp-workspace"
REGION="us-east1"
SERVICE="pawguide-backend"

# Runtime identity for accessing private services and Vertex AI.
SERVICE_ACCOUNT="214105608631-compute@developer.gserviceaccount.com"

# Existing private Cloud Run service endpoints.
RAG_URL="https://pawguide-rag-api-n5druodlpq-ue.a.run.app"
VISION_URL="https://pawguide-vision-api-n5druodlpq-ue.a.run.app"

# Build the backend image from source and deploy a new revision.
# Preserve existing environment variables during deployment.
# Disable local JSONL evaluation logging in production.
# Structured RAG quality logs are automatically collected from stdout.
gcloud run deploy "$SERVICE" \
  --source "$ROOT/backend" \
  --project "$PROJECT" \
  --region "$REGION" \
  --port 8000 \
  --cpu 1 \
  --memory 512Mi \
  --service-account "$SERVICE_ACCOUNT" \
  --update-env-vars "RAG_API_URL=$RAG_URL,VISION_API_URL=$VISION_URL,RAG_AUTH_ENABLED=true,VISION_AUTH_ENABLED=true,GCP_PROJECT=$PROJECT,GCP_LOCATION=global,GEMINI_MODEL=gemini-3.5-flash-lite,ENABLE_RAG_EVAL_LOGGING=false"

echo "Backend deployment completed."
