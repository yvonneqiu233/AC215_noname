#!/usr/bin/env bash
# Run once as an administrator of new-acp-workspace (for example in Cloud Shell).
# Creates training resources and scoped access; does not start a paid training job.
# Contains no credentials. The W&B key is uploaded separately by Cindy afterward.
set -euo pipefail

TRAIN_PROJECT=new-acp-workspace
TRAIN_PROJECT_NUMBER=214105608631
TRAIN_REGION=us-central1
TRAIN_BUCKET=pawguide-dvc-yvonneqiu
TRAIN_ACCOUNT="pawguide-vision-train@${TRAIN_PROJECT}.iam.gserviceaccount.com"
TRAIN_USER=user:baymincindy200@gmail.com
TRAIN_AGENT="service-${TRAIN_PROJECT_NUMBER}@gcp-sa-aiplatform.iam.gserviceaccount.com"

gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com storage.googleapis.com \
  logging.googleapis.com --project="$TRAIN_PROJECT" --quiet

if ! gcloud iam service-accounts describe "$TRAIN_ACCOUNT" --project="$TRAIN_PROJECT" >/dev/null 2>&1; then
  gcloud iam service-accounts create pawguide-vision-train \
    --display-name='PawGuide vision training' --project="$TRAIN_PROJECT"
fi
if ! gcloud artifacts repositories describe pawguide-vision --location="$TRAIN_REGION" --project="$TRAIN_PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create pawguide-vision --repository-format=docker \
    --location="$TRAIN_REGION" --project="$TRAIN_PROJECT"
fi
if ! gcloud secrets describe pawguide-wandb-api-key --project="$TRAIN_PROJECT" >/dev/null 2>&1; then
  gcloud secrets create pawguide-wandb-api-key --replication-policy=automatic --project="$TRAIN_PROJECT"
fi

# Initialize the managed Vertex identity without requiring gcloud beta components.
python3 - <<'PY'
import json, subprocess, urllib.request
token = subprocess.check_output(['gcloud', 'auth', 'print-access-token'], text=True).strip()
request = urllib.request.Request(
    'https://serviceusage.googleapis.com/v1beta1/projects/214105608631/services/aiplatform.googleapis.com:generateServiceIdentity',
    data=b'{}', headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
with urllib.request.urlopen(request) as response:
    operation = json.load(response)
if operation.get('error'):
    raise RuntimeError(operation['error'])
if not operation.get('done'):
    raise RuntimeError('Service identity is still provisioning; rerun this script shortly.')
print('Vertex managed identity initialized.')
PY

gcloud projects add-iam-policy-binding "$TRAIN_PROJECT" \
  --member="serviceAccount:$TRAIN_AGENT" --role=roles/aiplatform.serviceAgent --condition=None --quiet

# Cindy can submit/monitor jobs and attach only this dedicated runtime identity.
for TRAIN_ROLE in roles/aiplatform.user roles/logging.viewer roles/serviceusage.serviceUsageConsumer; do
  gcloud projects add-iam-policy-binding "$TRAIN_PROJECT" \
    --member="$TRAIN_USER" --role="$TRAIN_ROLE" --condition=None --quiet
done
gcloud iam service-accounts add-iam-policy-binding "$TRAIN_ACCOUNT" \
  --member="$TRAIN_USER" --role=roles/iam.serviceAccountUser --project="$TRAIN_PROJECT" --quiet
gcloud artifacts repositories add-iam-policy-binding pawguide-vision \
  --location="$TRAIN_REGION" --project="$TRAIN_PROJECT" \
  --member="$TRAIN_USER" --role=roles/artifactregistry.writer --quiet
gcloud artifacts repositories add-iam-policy-binding pawguide-vision \
  --location="$TRAIN_REGION" --project="$TRAIN_PROJECT" \
  --member="serviceAccount:$TRAIN_ACCOUNT" --role=roles/artifactregistry.reader --quiet

# No deletion or overwrite permission; runtime access is limited to vision-ms3/.
for TRAIN_ROLE in roles/storage.objectViewer roles/storage.objectCreator; do
  gcloud storage buckets add-iam-policy-binding "gs://$TRAIN_BUCKET" \
    --project="$TRAIN_PROJECT" --member="serviceAccount:$TRAIN_ACCOUNT" --role="$TRAIN_ROLE" \
    --condition="expression=resource.name.startsWith('projects/_/buckets/$TRAIN_BUCKET/objects/vision-ms3/'),title=pawguide-vision-ms3"
done
gcloud secrets add-iam-policy-binding pawguide-wandb-api-key --project="$TRAIN_PROJECT" \
  --member="$TRAIN_USER" --role=roles/secretmanager.secretVersionAdder --quiet
gcloud secrets add-iam-policy-binding pawguide-wandb-api-key --project="$TRAIN_PROJECT" \
  --member="serviceAccount:$TRAIN_ACCOUNT" --role=roles/secretmanager.secretAccessor --quiet

echo 'Training resources are configured. Cindy can now push the image, add the W&B secret version, and submit training.'
