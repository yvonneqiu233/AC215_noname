#!/usr/bin/env bash
# Run by the bucket administrator after reviewing the scope below.
# Vertex Pipeline root validation rejected the existing object-prefix conditions.
# These bindings grant read/list and create access across this whole bucket.
# They do not grant deletion, overwrite of existing objects, or IAM administration.
# For stricter isolation, use a dedicated pipeline-root bucket with these roles
# and pass its URI via submit_pipeline.py --pipeline-root instead.
set -euo pipefail
PIPELINE_ACCOUNT=pawguide-vision-train@new-acp-workspace.iam.gserviceaccount.com
gcloud storage buckets add-iam-policy-binding gs://pawguide-dvc-yvonneqiu \
  --project=new-acp-workspace --member="serviceAccount:$PIPELINE_ACCOUNT" \
  --role=roles/storage.objectViewer --condition=None
gcloud storage buckets add-iam-policy-binding gs://pawguide-dvc-yvonneqiu \
  --project=new-acp-workspace --member="serviceAccount:$PIPELINE_ACCOUNT" \
  --role=roles/storage.objectCreator --condition=None
