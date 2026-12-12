#!/usr/bin/env bash
# Resolve an approved release for these training inputs, or train and evaluate one.
set -euo pipefail

project=new-acp-workspace
region=us-central1
registry="$region-docker.pkg.dev/$project/pawguide-vision/training"
bucket=gs://pawguide-dvc-yvonneqiu/vision-ms5
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
root=$(pwd)
release_file="${1:?Pass an output path for the approved release JSON}"

# Compare committed inputs with the last approved result for precisely those inputs.
inputs=$(git ls-tree -r HEAD -- data/vision/raw-v1.dvc vision/reports/ms3-grouped/data-audit/groups.csv \
  vision/{Dockerfile.training,pyproject.toml,uv.lock,vision.py,train.py,resnet.py,model.py,main.py,cloud_train.py,package_training_data.py,vertex_job.py,release.py} \
  scripts/resolve-vision-model.sh | sha256sum | cut -d' ' -f1)
receipt="$bucket/approved/$inputs.json"

# Only an actual missing object starts training. Authentication and network failures stop the job.
uv run --no-project --with google-cloud-storage python - "$receipt" "$work/approved.json" <<'PY'
import sys
from pathlib import Path
from google.api_core.exceptions import NotFound
from google.cloud import storage

bucket, name = sys.argv[1][5:].split("/", 1)
try:
    data = storage.Client().bucket(bucket).blob(name).download_as_bytes()
except NotFound:
    print("No approved model for these inputs")
else:
    Path(sys.argv[2]).write_bytes(data)
PY
if [[ -f "$work/approved.json" ]]; then
  cp "$work/approved.json" "$release_file"
  echo "Reusing the approved model for $inputs"
  exit 0
fi

version="ms5-${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}"
prefix="$bucket/runs/$version"
uvx --from 'dvc[gs]' dvc pull data/vision/raw-v1.dvc -r pawguide-storage
gcloud auth configure-docker "$region-docker.pkg.dev" --quiet
docker build -f vision/Dockerfile.training -t "$registry:$version" vision
docker push "$registry:$version"
image=$(docker image inspect "$registry:$version" --format '{{index .RepoDigests 0}}')

# Prepare with the same locked environment used by Vertex.
docker run --rm --user "$(id -u):$(id -g)" --entrypoint /app/.venv/bin/python \
  -v "$root/data/vision/raw-v1:/raw:ro" \
  -v "$root/vision/reports/ms3-grouped/data-audit/groups.csv:/groups.csv:ro" \
  -v "$work:/out" "$image" vision.py prepare --data /raw --output /out/prepared \
  --groups /groups.csv --exclude-conflicting-labels --seed 42
docker run --rm --user "$(id -u):$(id -g)" --entrypoint /app/.venv/bin/python \
  -v "$root/data/vision/raw-v1:/raw:ro" -v "$work:/out" "$image" \
  package_training_data.py --data /raw --prepared /out/prepared --output /out/data.tar
gcloud storage cp --if-generation-match=0 "$work/data.tar" "$prefix/data.tar"

python3 vision/vertex_job.py --image "$image" --augmentation none --wandb-mode offline \
  --service-account "pawguide-vision-train@$project.iam.gserviceaccount.com" \
  --bundle-uri "$prefix/data.tar" --bundle-metadata "$work/data.json" \
  --output-uri "$prefix/model" --model-version "$version" --output "$work/spec.json"
job=$(gcloud ai custom-jobs create --project="$project" --region="$region" \
  --display-name="$version" --config="$work/spec.json" --format='value(name)')
test -n "$job"
echo "Submitted $job"
while true; do
  state=$(gcloud ai custom-jobs describe "${job##*/}" --project="$project" --region="$region" --format='value(state)')
  case "$state" in
    JOB_STATE_SUCCEEDED) break ;;
    JOB_STATE_QUEUED|JOB_STATE_PENDING|JOB_STATE_RUNNING|JOB_STATE_UPDATING) sleep 30 ;;
    *) echo "Vertex job $job ended in $state" >&2; exit 1 ;;
  esac
done

gcloud storage cp "$prefix/model/completion.json" "$work/completion.json"
gcloud storage cp "$prefix/model/best.pt" "$work/best.pt"
python3 vision/release.py approve "$work/completion.json" "$work/best.pt" "$version" \
  "$(jq -er .manifest_sha256 "$work/data.json")" "$prefix/model" > "$work/approved.json"
gcloud storage cp --if-generation-match=0 "$work/approved.json" "$receipt"
cp "$work/approved.json" "$release_file"
