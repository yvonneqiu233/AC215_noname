#!/usr/bin/env bash
# Supplement the existing training account for Vertex Pipelines.
# Run as a new-acp-workspace/bucket administrator. No job is started here.
# The default metadata store is initialized separately by the submitting user.
set -euo pipefail
PIPELINE_ACCOUNT=pawguide-vision-train@new-acp-workspace.iam.gserviceaccount.com
gcloud projects add-iam-policy-binding new-acp-workspace \
  --member="serviceAccount:$PIPELINE_ACCOUNT" \
  --role=roles/aiplatform.viewer --condition=None --quiet
gcloud storage buckets add-iam-policy-binding gs://pawguide-dvc-yvonneqiu \
  --project=new-acp-workspace --member="serviceAccount:$PIPELINE_ACCOUNT" \
  --role=roles/storage.legacyBucketReader --condition=None
