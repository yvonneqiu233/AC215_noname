
#!/usr/bin/env bash

set -euo pipefail

# Resolve the repository root directory.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Google Cloud dashboard configuration.
PROJECT="new-acp-workspace"
DASHBOARD_NAME="PawGuide - RAG Quality Monitoring"
CONFIG_FILE="$ROOT/monitoring/dashboard.json"

# Ensure the dashboard configuration exists.
if [[ ! -f "$CONFIG_FILE" ]]; then
    echo "Dashboard configuration not found: $CONFIG_FILE"
    exit 1
fi

# Find the existing dashboard by its exact display name.
EXISTING_DASHBOARD="$(gcloud monitoring dashboards list \
    --project "$PROJECT" \
    --format=json | python -c '
import json
import sys

dashboards = json.load(sys.stdin)
target = sys.argv[1]

matches = [
    dashboard["name"]
    for dashboard in dashboards
    if dashboard.get("displayName") == target
]

if len(matches) > 1:
    sys.exit("Multiple dashboards have the same display name.")

print(matches[0] if matches else "")
' "$DASHBOARD_NAME")"
# Create or update the dashboard instead of creating duplicates.
if [[ -n "$EXISTING_DASHBOARD" ]]; then

    echo "Updating existing PawGuide dashboard..."

    ETAG="$(gcloud monitoring dashboards describe "$EXISTING_DASHBOARD" \
        --project "$PROJECT" \
        --format="value(etag)")"

    if [[ -z "$ETAG" ]]; then
        echo "Failed to retrieve dashboard etag."
        exit 1
    fi

    TEMP_CONFIG="$(mktemp)"
    trap 'rm -f "$TEMP_CONFIG"' EXIT

    python - "$CONFIG_FILE" "$TEMP_CONFIG" "$ETAG" "$EXISTING_DASHBOARD" <<'PYTHON'
import json
import sys

source, target, etag, name = sys.argv[1:]

with open(source) as f:
    config = json.load(f)

config["etag"] = etag
config["name"] = name

with open(target, "w") as f:
    json.dump(config, f, indent=2)
PYTHON

    gcloud monitoring dashboards update "$EXISTING_DASHBOARD" \
        --project "$PROJECT" \
        --config-from-file="$TEMP_CONFIG"
else

    echo "Creating PawGuide RAG quality dashboard..."

    gcloud monitoring dashboards create \
        --project "$PROJECT" \
        --config-from-file="$CONFIG_FILE"

fi

echo ""
echo "PawGuide dashboard setup completed."

# Display the available monitoring dashboards.
gcloud monitoring dashboards list \
    --project "$PROJECT"
