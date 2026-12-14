
#!/usr/bin/env bash

set -euo pipefail

# Google Cloud project configuration.
PROJECT="new-acp-workspace"

# Restrict all metrics to structured RAG quality events
# emitted by the PawGuide backend service.
BASE_FILTER='(
  (
    resource.type="cloud_run_revision"
    AND resource.labels.service_name="pawguide-backend"
  )
  OR
  (
    resource.type="k8s_container"
    AND resource.labels.cluster_name="pawguide-cluster"
    AND resource.labels.namespace_name="pawguide"
    AND resource.labels.container_name="backend"
  )
)
AND jsonPayload.event="rag_quality"'


create_metric() {
    # Create or update a metric using the current configuration.
    # This allows the setup script to be run repeatedly.
    local name="$1"
    local description="$2"
    local condition="${3:-}"
    local filter="$BASE_FILTER"

    # Append scenario-specific filtering conditions.
    if [[ -n "$condition" ]]; then
        filter="$filter AND ($condition)"
    fi

    if gcloud logging metrics describe "$name" \
        --project "$PROJECT" \
        >/dev/null 2>&1; then

        echo "Updating metric: $name"
        gcloud logging metrics update "$name" \
            --project "$PROJECT" \
            --description="$description" \
            --log-filter="$filter"

    else

        echo "Creating metric: $name"

        gcloud logging metrics create "$name" \
            --project "$PROJECT" \
            --description="$description" \
            --log-filter="$filter"
    fi
}


# 1. Overall RAG request volume.
create_metric \
    "rag_total_requests" \
    "Total RAG quality events emitted by PawGuide backend"


# 2. Initial evidence sufficiency monitoring.
# Include only requests with a known initial gate outcome.
create_metric \
    "rag_initial_evaluated" \
    "RAG requests with a completed initial evidence gate" \
    'jsonPayload.initial_evidence_sufficient=true OR jsonPayload.initial_evidence_sufficient=false'

create_metric \
    "rag_initial_insufficient" \
    "RAG requests that failed the initial evidence gate" \
    'jsonPayload.initial_evidence_sufficient=false'


# 3. Final evidence sufficiency monitoring.
# Exclude requests whose final gate could not be completed.
create_metric \
    "rag_final_evaluated" \
    "RAG requests with a completed final evidence gate" \
    'jsonPayload.final_evidence_sufficient=true OR jsonPayload.final_evidence_sufficient=false'

create_metric \
    "rag_final_insufficient" \
    "RAG requests that failed the final evidence gate" \
    'jsonPayload.final_evidence_sufficient=false'


# 4. Faithfulness monitoring.
# Only include requests for which faithfulness was evaluated.
create_metric \
    "rag_faithfulness_evaluated" \
    "RAG requests with a completed faithfulness evaluation" \
    'jsonPayload.faithful=true OR jsonPayload.faithful=false'

create_metric \
    "rag_faithfulness_failed" \
    "RAG requests that failed the faithfulness gate" \
    'jsonPayload.faithful=false'


# 5. Retry monitoring.
create_metric \
    "rag_retries" \
    "RAG requests that attempted retrieval retry" \
    'jsonPayload.retry_performed=true'

# Count retries that reached a final evidence judgment.
create_metric \
    "rag_retry_completed" \
    "RAG retries with a completed final evidence gate" \
    'jsonPayload.retry_performed=true AND (jsonPayload.final_evidence_sufficient=true OR jsonPayload.final_evidence_sufficient=false)'

# Count retries that recovered sufficient evidence.
create_metric \
    "rag_retry_recovered" \
    "RAG retries that recovered sufficient evidence" \
    'jsonPayload.retry_performed=true AND jsonPayload.final_evidence_sufficient=true'


# 6. Fallback monitoring.
create_metric \
    "rag_fallbacks" \
    "RAG requests that returned a safe fallback response" \
    'jsonPayload.fallback_used=true'

# Successful HTTP responses provide the denominator
# for calculating the fallback rate.
create_metric \
    "rag_http_success" \
    "RAG requests that returned HTTP 200" \
    'jsonPayload.http_status=200'


# 7. Service reliability monitoring.
create_metric \
    "rag_service_errors" \
    "RAG requests that encountered HTTP 5xx errors" \
    'jsonPayload.http_status>=500 AND jsonPayload.http_status<600'


echo ""
echo "PawGuide RAG monitoring metrics setup completed."
echo ""

# Display the available project-level log-based metrics.
gcloud logging metrics list \
    --project "$PROJECT"
