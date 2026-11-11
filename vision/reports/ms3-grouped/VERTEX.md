# Direct Vertex AI training and W&B tracking

## Current state

**Final deployment handoff:** `resnet18-grouped-noaug-vertex-v2`, trained by
Vertex CustomJob `3793350652386607104` and tracked in W&B `9t57na4u`.
Its dedicated Pipeline `pawguide-vision-noaug-eval-20261110-v1` succeeded;
all 648 predictions/probabilities matched its training outputs. See the
[current model handoff](#current-deployment-handoff) and
[canonical model record](vertex/recommended-model.json). Cloud Run now serves
this checkpoint on revision `pawguide-vision-api-00005-nij`, verified on November 10, 2026.
Christina maintains and separately submits the deployment configuration and evidence.
The original light-run history follows below.

### Original light-augmentation training run

**Completed cloud training:** `projects/214105608631/locations/us-central1/customJobs/3837577408102268928`,
in `new-acp-workspace`. The administrator completed resource/IAM setup; the image
was pushed with the same immutable digest and the W&B secret was stored in this
project. It finished with `JOB_STATE_SUCCEEDED` on November 10, 2026 at 4:16:17 PM ET.
The job ran for 22 minutes 38 seconds (excluding initial provisioning); training
early-stopped after epoch 8 and selected epoch 5 by validation macro-F1.
GCS completion, checkpoint integrity, all eight W&B epoch records, final metrics,
and local API loading/prediction have been verified. The current vision test suite
passes all 33 tests, including five pipeline artifact-integrity checks.
W&B run: [ssev7a2y](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/ssev7a2y). See `vertex/migration.json`,
`vertex/job-spec-new-acp.json`, and `vertex/submitted-job-new-acp.json`.
Input: `gs://pawguide-dvc-yvonneqiu/vision-ms3/datasets/grouped-v2/dfml-grouped-v2.tar`.
Output: `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-light-vertex-v2-20261110`.

## Resources and credentials

- Project: `new-acp-workspace` (214105608631), region `us-central1`.
- Bucket: `gs://pawguide-dvc-yvonneqiu`, using only `vision-ms3/` for this job.
- Image: `us-central1-docker.pkg.dev/new-acp-workspace/pawguide-vision/training@sha256:1d948a585293337d10c8f7fe9889a0b9c3a2876aec2e25ae7ada7e9db0704b6b`.
- Runtime identity: `pawguide-vision-train@new-acp-workspace.iam.gserviceaccount.com`.
- W&B: `baymincindy200-harvard-university/pawguide-vision`.
- Secret version: `projects/214105608631/secrets/pawguide-wandb-api-key/versions/1`.

The project administrator ran `vision/bootstrap_training_project.sh` to create
resources and grant scoped permissions. The runtime can read/create objects under
`vision-ms3/`, read the training image, and access its dedicated secret. Cindy can
submit jobs, use the runtime identity, push images, and add secret versions. The
W&B key was transferred directly from the SDK credential store to Secret Manager
without printing or committing it. The job receives only the secret resource name.
The existing `dvc_store/` directory is unchanged. All cloud commands specify the
project explicitly; the unrelated local gcloud default was not changed.

## Inspect the active cloud job

Run from the repository root:

```bash
gcloud ai custom-jobs describe 3837577408102268928 \
  --project new-acp-workspace --region us-central1
gcloud logging read \
  'resource.type="ml_job" AND resource.labels.job_id="3837577408102268928"' \
  --project new-acp-workspace --limit=30 --order=desc
```

The observed resource type for these logs is `ml_job`. The service initially
reported that it was provisioning the job framework for first-time use. A
`JOB_STATE_PENDING` status and a start timestamp do not establish that training
epochs have executed.

To reproduce the cloud run, copy `vertex/job-spec-new-acp.json`, change
`--output-uri` to a fresh path under `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/`
and use a distinct `--model-version`. Then submit the copy:

```bash
gcloud ai custom-jobs create --project new-acp-workspace --region us-central1 \
  --display-name pawguide-vision-reproduction --config /path/to/copied-job-spec.json
```

The recorded spec pins the immutable image and bundle checksum. Never reuse an
existing output prefix: the entrypoint intentionally refuses to overwrite it.
W&B access uses the existing dedicated secret; no API key goes into the spec.

## Prepared components

- `vision/Dockerfile.training`: separate Linux amd64 CPU training image, using the
  locked training/cloud dependencies and a cached ImageNet initialization.
- `vision/package_training_data.py`: verifies and packages 1,617 retained original
  images plus the frozen manifest. It does not change labels, resize source files,
  regenerate the split, or train a model.
- `vision/cloud_train.py`: downloads the bundle, checks its SHA-256, safely
  extracts it, runs the existing trainer, then uploads weights, metrics, predictions,
  W&B files, and logs to a unique GCS output prefix. Completion is recorded last.
- `vision/vertex_job.py`: produces a reviewable CustomJobSpec using an immutable
  container digest, one `n1-standard-8` CPU machine, and a one-hour running timeout.
  It does not itself submit a job.

The local bundle is `output/vertex-training/dfml-grouped-v2.tar` outside the repository.
It contains 1,967,728,640 bytes and has SHA-256
`4afb51d9b740e31c1be58e3a2055feae9ba66f5cbdc344c47ca634ff6db0b3d3`.
The manifest SHA-256 is
`2f16f02522d49a38ea87a71ee51dbacbb9934759d4dd9f8301e473bed03610e4`.

## Execution steps

1. Select the course/team GCP project and region. Use explicit project flags so
   another project's local default does not receive resources or charges.
2. Create a regional private GCS bucket and an Artifact Registry repository if
   suitable team resources do not already exist. Upload the verified bundle and
   push the training image. Resolve the image digest for the job configuration.
3. Configure a dedicated runtime service account with access to the input bundle,
   its output prefix, and the W&B secret. Use the service account's attached cloud
   identity; do not create or bake a JSON service-account key into the image.
4. Authenticate W&B locally and select the intended entity/project. Store the
   API key in Secret Manager. The job receives only the secret's resource name and
   fetches its value at runtime. Neither source code nor job arguments contain
   the secret value.
5. Generate the job specification. Run the layer4 + light augmentation experiment
   from ImageNet using the frozen grouped manifest, head LR 0.001, layer4 LR 1e-5,
   seed 42, batch size 32, at most 10 epochs, patience 3, and validation macro-F1
   checkpoint selection. Four loader workers parallelize image augmentation.
6. Submit the CustomJob with `gcloud ai custom-jobs create`, recording its project,
   region, resource name, exact specification, container digest and console link.
   This starts actual cloud training; uploading local results is not cloud training.
7. Monitor the CustomJob and Cloud Logging while W&B records the live run. Confirm
   successful job status and GCS `completion.json`; download and verify the saved
   checkpoint, then perform local API loading/prediction checks (no local retraining).
8. Give Christina the verified model URI/hash, version, class order and preprocessing
   requirements. Christina deploys the Cloud Run service; Yvonne tests integration.

## What W&B will show

The existing trainer logs epoch train/validation loss, accuracy, macro-F1, and
per-class F1/recall, plus selected validation/test metrics, configuration, dataset
hash and model hash. The actual checkpoint is persisted to GCS. W&B online runs
record metrics while Vertex trains; the two completed local offline runs have been synced
separately and are labeled `local-control` (see their `wandb-sync.json` files). Syncing them does not make them Vertex jobs.

CPU cloud and local MPS runs may differ numerically even with the same seed. Record
hardware and library versions; do not promise bit-identical scores or interpret a
cross-hardware comparison as a strictly isolated augmentation ablation.

## Design choices to explain in the TF presentation

- **Why macro-F1?** It weights the four classes equally and reflects both
  precision and recall. Accuracy alone can hide weak SoftPoop performance.
  Log per-class F1/recall and the confusion matrix to explain which mistakes remain.
- **Why fresh ImageNet weights?** The grouped split differs from the historical
  split. Continuing from a checkpoint trained on the old split could expose the
  new holdout through earlier training. The grouped controls use the same fresh
  initialization policy.
- **Why layer4 only?** It allows high-level features to adapt while retaining
  earlier features. The backbone learning rate is 1e-5 versus 1e-3 for the head;
  BatchNorm running statistics stay frozen on this small dataset.
- **Why CPU?** The chosen run uses an 8-vCPU machine and CPU-only Torch wheels.
  This avoids a GPU dependency and keeps the infrastructure simple for a small
  experiment, at the cost of slower training. No claim of optimal cost is made.
- **What makes it reproducible?** Frozen data manifest and bundle checksum,
  immutable image digest, locked packages, recorded seed/configuration, and
  validation-only checkpoint selection. Cross-device floating-point differences
  remain possible.
- **What happens if code changes?** Rebuild the training image and submit its new
  digest. Docker may reuse earlier unchanged layers, but copied code is part of
  the image; editing a local file does not modify an already running cloud job.
- **What is saved where?** W&B tracks experiments, GCS stores weights and run
  files, Cloud Logging stores runtime messages, and Vertex manages the training
  machine/job lifecycle. A successful training job does not deploy an API.

## Remaining milestone boundary

The assignment's “at least one training run logged and reproducible” criterion is
supported by the successful CustomJob, finished W&B run with eight epoch records,
frozen data/checksums, pinned image, recorded job configuration/seed, and rerun
instructions above. This is a reproducible procedure; a second cloud rerun has
not been performed to establish bit-for-bit repeatability.

Multi-GPU/distributed training is **not applicable to this experiment** under the
assignment's “if applicable” wording. It fine-tunes only ResNet-18 layer4 and the
head on 969 training images (1,617 retained images total), fits a single machine,
and completed its cloud job in 22 minutes 38 seconds excluding provisioning.
There is no demonstrated memory or turnaround requirement that needs multiple
devices. Distributed training adds configuration and gradient-communication
overhead ([Google documentation](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/training/distributed-training));
we have not benchmarked it and do not claim a measured cost/speed advantage for
either setup. The job uses one 8-vCPU machine, zero GPUs, and no distributed
training framework. Loader workers are data-loading processes, not training nodes.

A CustomJob is serverless training, not by itself a Vertex AI Pipelines DAG.
The separate [three-component workflow](../../pipelines/README.md) now implements
frozen-data validation/preprocessing, fixed-checkpoint evaluation, and report
publication. These cover the assignment's preprocessing/evaluation options without
another training run. `pawguide-vision-eval-20261110-v4` completed successfully
on November 10, 2026, 5:22:47 PM ET; all three components succeeded in 12 minutes
9 seconds including provisioning. It validated 1,617 images and evaluated the
648 held-out images. All image-level labels and probabilities matched the
original cloud run exactly in this execution. Receipts/artifact hashes and the
published report were verified. [Final status](pipeline/status.json),
[report](pipeline/attempt-v4/results/REPORT.md), and reproduction/log instructions
in the workflow README provide Objective 3 evidence.

Earlier metadata-store and bucket permission failures are preserved under
`pipeline/attempt-v1/` through `attempt-v3/`. The administrator corrected access;
the successful execution establishes effective permissions, although the local
account still cannot inspect the bucket's exact IAM policy. This workflow remains
separate from Christina's Cloud Run deployment.

![Successful three-step pipeline](evidence/vertex-pipeline-succeeded.jpg)

Official references: [custom training jobs](https://docs.cloud.google.com/vertex-ai/docs/training/create-custom-job),
[training code requirements](https://docs.cloud.google.com/vertex-ai/docs/training/code-requirements),
[custom training in Vertex Pipelines](https://codelabs.developers.google.com/vertex-pipelines-custom-model).

## Course notebook reference

The user supplied [this course notebook](https://colab.research.google.com/drive/1aAE5vR9r6Syh4heZboDbQNZS048VToxS).
Its 67 cells were read as a reference, not executed. It demonstrates Keras training
in Colab, W&B experiment configuration/logging, and uploading experiment files to
Cloud Storage. It does not contain a Vertex CustomJob or PipelineJob submission.
The current workflow uses the same experiment-recording/archiving pattern while
retaining PyTorch, the audited grouped split, and actual Vertex execution. Colab
`userdata` secrets and interactive Google login are replaced with Secret Manager
and the attached runtime service account in the cloud container.

## Execution history

Local head and layer4 controls completed; two local light-augmentation attempts
were interrupted and are excluded from the completed results. The user then
requested direct cloud training. The first submission in `ac215-project-507518`
(`671828345037520896`) was cancelled when the user selected the existing bucket's
project instead. Its specification, resource record, submission, and cancellation
are retained under `vertex/` as history. `migration.json` and files with
`new-acp` in their names describe the replacement submission. Cloud Billing API
metadata was unavailable, but the replacement Vertex submission was accepted.

## Results and evidence

Cloud validation macro-F1: **0.7743**; test macro-F1: **0.7341**;
test accuracy: **73.15%**; test SoftPoop F1: **0.7402**. The final checkpoint hash is
`ee43126eca86d4891bde24239e300759c8da6625ac736fdb078eaafe047ad3ab`.
The checkpoint and metrics passed local API and integrity checks; the 28 existing
tests also pass. The full comparison and selection decision are in [RESULTS.md](RESULTS.md).

[Finished cloud job](https://console.cloud.google.com/agent-platform/locations/us-central1/training/3837577408102268928/cpu?project=new-acp-workspace)
and [finished W&B run](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/ssev7a2y).

![Finished W&B training](evidence/wandb-training-finished.jpg)
![Finished Vertex job](evidence/vertex-training-finished.jpg)

The hashes in `config.json` describe the immutable training image. The current
workspace has later comments in `train.py`, `model.py`, and `vision.py` (their
Python ASTs are unchanged), plus structured inference logging in `main.py`.
All original source hashes were verified against the image, and the current API
successfully loaded the cloud checkpoint. These later workspace edits were
preserved; they did not modify the running cloud job. See
`resnet18-grouped-light-vertex-v2/wandb-verification.json`.

## Model locations for deployment handoff

### Supplemental no-augmentation cloud run

CustomJob `3793350652386607104` succeeded with model version
`resnet18-grouped-noaug-vertex-v2`, W&B run
[9t57na4u](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/9t57na4u).
The job reused the exact light-run container and configuration, changing only
augmentation to `none` and unique output/model identifiers. It completed ten
epochs and selected epoch nine by validation macro-F1 (0.7836); test macro-F1
is 0.7148. See [the comparison report](CLOUD_COMPARISON.md),
[submitted spec](vertex/noaug/job-spec.json), and [final job](vertex/noaug/final-job.json).

Outputs: `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-noaug-vertex-v2-20261110/`.
Checkpoint SHA-256: `88a4fab1ee22fa1dc24c68bf416e898534d3273b34495c22a5b6a3fc1adf5f82`.
Archive pointer: `artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc`;
[fresh-cache restore verification](vertex/noaug/dvc-verification.json).
Cindy selected this checkpoint for the final deployment handoff below. Its dedicated
Pipeline `pawguide-vision-noaug-eval-20261110-v1` succeeded with all three steps;
all 648 predictions/probabilities exactly matched the training outputs. See the
[workflow evidence](../../pipelines/README.md).

### Current deployment handoff

- Final MS3 deployment choice (November 10): `resnet18-grouped-noaug-vertex-v2`, at
  `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-noaug-vertex-v2-20261110/best.pt`.
  SHA-256: `88a4fab1ee22fa1dc24c68bf416e898534d3273b34495c22a5b6a3fc1adf5f82`.
  Trained by Vertex CustomJob `3793350652386607104`, tracked in W&B `9t57na4u`,
  and evaluated by successful Pipeline `pawguide-vision-noaug-eval-20261110-v1`.
  This supersedes the earlier light-augmentation handoff and has the higher
  validation macro-F1 among the two cloud runs; test ranking is not the criterion.
- Original three-run winner under the predeclared validation rule: `resnet18-grouped-layer4-v2`,
  originally trained locally and uploaded under
  `gs://pawguide-dvc-yvonneqiu/vision-ms3/models/resnet18-grouped-layer4-v2/`.
  Its SHA-256 is `33117ddf2cb62c71b68cf9a11f992957559d4f10213d141a5c7d50d156a0a40c`.
  This upload is not another cloud training run.
- DVC deployment package: `artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc`, using
  remote `pawguide-storage` (`gs://pawguide-dvc-yvonneqiu/dvc_store`). Pull this
  pointer to restore the cloud checkpoint and its provenance/evaluation files.
  W&B caches are excluded. The local control's pointer
  `artifacts/vision/resnet18-grouped-layer4-v2.dvc` and the MS2 pointer remain
  unchanged. The light-augmentation control is retained through
  `artifacts/vision/resnet18-grouped-light-vertex-v2.dvc`.
- The local head-only control is archived through
  `artifacts/vision/resnet18-grouped-head-v2.dvc` in the same GCS-backed DVC remote.
  Its checkpoint SHA-256 is `1da912b69f66b242dcf9312071715b7014e65ada044f92a0b6164ccde177d6fc`.
  All four experiment packages are retained; it is not another
  Vertex training run or a deployment candidate replacing the chosen cloud model.
  See [fresh-cache verification](vertex/dvc-head-verification.json).
- Class order is `Diarrhoea`, `LackOfWater`, `Normal`, `SoftPoop`.
  Serving uses deterministic resize 256, center crop 224 and ImageNet normalization;
  training-only random augmentation must not run during serving.
- Cloud Run was updated to revision `pawguide-vision-api-00005-nij`, with 100% traffic.
  Authenticated health/prediction, version/hash, invalid/empty image errors and
  private access were verified. The service URL, runtime settings and IAM bindings
  were unchanged during that update. Local Compose remains pinned to MS2;
  Yvonne verifies backend/frontend integration.
- For subsequent deployments, Christina packages
  `artifacts/vision/resnet18-grouped-noaug-vertex-v2/best.pt` at the serving path
  `/app/checkpoint/best.pt` (`VISION_CHECKPOINT`). A baked-in checkpoint change
  requires an image rebuild and redeployment. Christina submits her Dockerfile
  or deployment-script changes and deployment evidence separately.

## Team branch review (November 10, 2026)

Reviewed the team's integration code at fetched `origin/milestone3` revision
`70a00f5f7b413b8b940b275e552c03cc2909b827`. The findings below describe that
revision and the artifact handoff required for this vision update.

- Christina's commits already add private Vision API ID-token authentication in
  `backend/main.py` and structured prediction timing/version logs in `vision/main.py`.
  She needs the chosen `best.pt` URI/hash above, the compatible serving source, and
  the model version. The existing Dockerfile does not include/download weights;
  its Compose runtime mount still points to MS2 `resnet18-v1`. Her Cloud Run
  configuration must make the new checkpoint available and set `VISION_MODE`,
  `VISION_CHECKPOINT`, and the listening port (the current image listens on 8003).
  A successful `/predict` response should identify the intended version/hash.
- Yvonne can reuse the existing backend routes: `/vision/predict` forwards an
  image, and `/records/{record_id}/image` saves the image and classification.
  She needs Christina's deployed service URL and caller identity/Invoker access,
  plus the expected model version/hash and four-class response contract. Configure
  `VISION_API_URL` and `VISION_AUTH_ENABLED=true` for the private service. Verify
  a prediction through the backend, check-in/history display, empty/invalid and
  oversized uploads, service/auth failures, and the corresponding service logs.
  The backend already stores `model_version`; the response includes `model_sha256`.
  No response-schema change is required solely because layer4 was fine-tuned.
- Yvonne does not need W&B credentials or the training image to call the deployed
  model, and the application does not consume the pipeline evaluation report.
  Team members use metrics, comparison figures, W&B/Vertex evidence and pipeline
  reports for the README, slides and TF questions. End-to-end deployment tests
  are separate from offline model evaluation and the 33 local vision tests.

This review establishes repository state only. The fetched branch contains no
checked-in Cloud Run Vision deployment manifest/commands or GitHub Actions
workflows; it does not establish which model is currently running in the cloud.
