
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

# Check whether the dashboard already exists.
EXISTING_DASHBOARD="$(gcloud monitoring dashboards list \
    --project "$PROJECT" \
    --filter="displayName='$DASHBOARD_NAME'" \
    --format="value(name)")"

# Create or update the dashboard instead of creating duplicates.
if [[ -n "$EXISTING_DASHBOARD" ]]; then

    echo "Updating existing PawGuide dashboard..."

    gcloud monitoring dashboards update "$EXISTING_DASHBOARD" \
        --project "$PROJECT" \
        --config-from-file="$CONFIG_FILE"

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
