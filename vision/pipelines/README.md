# Automated vision evaluation on Vertex AI Pipelines

This KFP v2 workflow covers data preprocessing and model evaluation for MS3
Objective 3. Training is a separate, already successful Vertex CustomJob; the
assignment permits preprocessing, training **and/or** evaluation in the workflow.
The pipeline does not train, select, or deploy a model.

## Execution status

**Completed for the final deployment checkpoint:** `pawguide-vision-noaug-eval-20261110-v1`
finished with `PIPELINE_STATE_SUCCEEDED` on November 10, 2026 at 06:48:10 PM ET.
All three components succeeded with caching disabled. Total duration was
13 minutes 9 seconds including resource provisioning.
The evaluated model is `resnet18-grouped-noaug-vertex-v2`.

- [Open the successful run](https://console.cloud.google.com/agent-platform/pipelines/locations/us-central1/runs/pawguide-vision-noaug-eval-20261110-v1?project=new-acp-workspace).
- [Final job and task states](../reports/ms3-grouped/pipeline/attempt-noaug-v1/final-job.json).
- [Published report](../reports/ms3-grouped/pipeline/attempt-noaug-v1/results/REPORT.md).
- [Verification of all 648 per-image predictions](../reports/ms3-grouped/pipeline/attempt-noaug-v1/results/prediction-verification.json): labels and probabilities exactly matched the no-augmentation cloud training outputs.
- [Summary and artifact checks](../reports/ms3-grouped/pipeline/status.json).

Validation macro-F1 is 0.7836 and test macro-F1 is 0.7148. The receipt chain,
metrics/prediction hashes and final report hash were verified. This is repeatable
evaluation of a fixed checkpoint on the same holdouts, not additional training
or independent test evidence.

![All three components succeeded for the no-augmentation model](../reports/ms3-grouped/evidence/vertex-noaug-pipeline-succeeded.jpg)

The earlier light-augmentation Pipeline `pawguide-vision-eval-20261110-v4` also succeeded;
its [job](../reports/ms3-grouped/pipeline/attempt-v4/final-job.json),
[report](../reports/ms3-grouped/pipeline/attempt-v4/results/REPORT.md) and
[screenshot](../reports/ms3-grouped/evidence/vertex-pipeline-succeeded.jpg) are
preserved as historical evidence. Attempts v1/v2 failed on metadata-store access
and v3 on bucket access before the administrator fixed permissions. Those earlier
failures remain under `pipeline/attempt-v1/` through `attempt-v3/`.

The administrator ran `bootstrap_pipeline_permissions.sh` to grant Vertex read
access (including the metadata store) and bucket metadata/list access. The default
metadata store exists in `new-acp-workspace`, `us-central1`.

`bootstrap_pipeline_bucket_permissions.sh` documents the supplemental bucket
bindings requested from the administrator: object read/list and create across the
shared bucket, without delete/overwrite permission. The successful run verifies
effective runtime access; the submitting account still cannot inspect the bucket
IAM policy, so the exact administrator-applied bindings were not independently
verified. For another environment, review that scope before granting it.
Alternatively, use a dedicated bucket for the pipeline root with those permissions
and pass `--pipeline-root`; the data and model can remain in the old bucket.
The underlying requirement is described in the [PipelineJob runtime configuration
API](https://googleapis.github.io/google-api-python-client/docs/dyn/aiplatform_v1beta1.projects.locations.pipelineJobs.html).

## Where the three steps are implemented

| DAG component | Implementation in `steps.py` | Inputs and output |
| --- | --- | --- |
| `preprocess-data` | `preprocess()` | Verify the frozen bundle and all 1,617 image hashes/split assignments; deterministically preprocess 324 validation and 324 test images; upload tensors and a checksum receipt. |
| `evaluate-model` | `evaluate_checkpoint()` | Consume the tensor receipt, load the explicit checksum-pinned cloud checkpoint, evaluate both holdouts, verify aggregate metrics/confusion matrices against the fixed reference, and upload metrics/per-image predictions. |
| `publish-report` | `publish()` | Verify the evaluation receipt, then publish `REPORT.md` and finally `completion.json`. This publishes evaluation artifacts to GCS, not an API deployment. |

`compile_pipeline.py` connects output parameters to the next component's inputs:
`preprocess-data -> evaluate-model -> publish-report`. Each runs in its own
container task; downstream tasks require upstream success. Caching is disabled.
The container reuses the immutable successful training image and its locked
dependencies. The compiler has a separate `pyproject.toml` / `uv.lock`.

Input checksums, reference metrics and the explicit checkpoint are parameters.
Neither the data split nor the checkpoint is selected using test results.
Validation/test transforms are resize 256, center crop 224, and ImageNet
normalization; no random augmentation is used here.

## Reproduce from the repository root

1. Use `uv sync --project vision/pipelines --frozen` for the compiler environment.
2. For unchanged code, reuse the immutable image recorded in the compiled spec.
   For changes to `steps.py`, rebuild/push `vision/pipelines/Dockerfile` for
   `linux/amd64`, then compile using the new image digest:

   ```bash
   uv run --project vision/pipelines --frozen python vision/pipelines/compile_pipeline.py \
     --image 'us-central1-docker.pkg.dev/new-acp-workspace/pawguide-vision/pipeline@sha256:YOUR_DIGEST' \
     --output /tmp/vision-pipeline.json
   ```

3. Copy `vision/reports/ms3-grouped/pipeline/parameters.json` to a new file. Keep
   the fixed input URIs/hashes and change `output_prefix` to a fresh directory
   beneath `gs://pawguide-dvc-yvonneqiu/vision-ms3/pipelines/runs/`. Existing objects
   are deliberately not overwritten.
4. Submit with a fresh lowercase job ID and a new local evidence directory:

   ```bash
   python3 vision/pipelines/submit_pipeline.py \
     --spec vision/reports/ms3-grouped/pipeline/pipeline.json \
     --parameters /tmp/vision-parameters.json \
     --job-id pawguide-vision-eval-your-unique-id \
     --output /tmp/vision-pipeline-evidence --submit
   ```

   If you recompiled changed code in step 2, use its new spec path for `--spec`.
   Omit `--submit` to prepare a reviewable request only. The defaults explicitly
   select `new-acp-workspace`, `us-central1`, and the dedicated training service
   account. An access token is used in memory and never saved in the request.
5. In the project's Vertex AI Pipelines console, open the submitted job and each
   component to inspect status/logs. A submitted job is not proof of success:
   verify `PIPELINE_STATE_SUCCEEDED`, all three task states, and GCS
   `completion.json`, `REPORT.md`, `evaluation/metrics.json` and
   `evaluation/predictions.json`. Preserve the final job JSON and a graph screenshot.

The evaluated checkpoint `resnet18-grouped-noaug-vertex-v2` is the final MS3
deployment choice. It has higher validation macro-F1 among the two cloud runs;
the earlier three-run ranking and supplemental comparison remain documented in
`../reports/ms3-grouped/RESULTS.md` and `CLOUD_COMPARISON.md`. Cloud training,
this evaluation and the planned Cloud Run deployment now refer to the same
checkpoint hash. Christina performs the actual service update.

## Logs and output locations

Outputs are in
`gs://pawguide-dvc-yvonneqiu/vision-ms3/pipelines/runs/pawguide-vision-noaug-eval-20261110-v1/`.
The large `preprocessing/evaluation-tensors.pt` stays in GCS. Small reports,
receipts and predictions are copied into the evidence folder above.

Each component has a managed CustomJob (the API name does not imply that its
command trains a model): preprocessing `8638379426507128832`, evaluation
`1332696405982052352`, and report publication `8158746066192171008`.
Open a node in the Pipeline console for its task details/logs, or read Cloud Logging:

```bash
gcloud logging read \
  'resource.type="ml_job" AND resource.labels.job_id="1332696405982052352"' \
  --project=new-acp-workspace --limit=30 --order=desc
```

Logs include platform lifecycle events and the component's structured success
record; a component exception fails its task and stops dependent steps. Task
status/timing, hashes, counts and evaluation metrics provide the workflow evidence.
