# Grouped-split experiment plan

The original experiment plan was recorded before training or inspecting the new
holdout predictions. Later execution amendments are explicitly noted below.

## Data and limitations

Use the existing raw DFML snapshot only. Infer visual connected components using
`vision/audit_groups.py`, including mirrored-feature matching, and inspect contact
sheets. Preserve the source labels; record mixed-label components without guessing
new labels. Exclude the same exact-pixel label conflicts as the historical audit.
Use the existing stratified group preparation code (seed 42, approximately 60/20/20).
All members of each inferred group must stay in one split.

These are inferred visual groups, not verified capture or dog identities. Candidate
retrieval can miss related photos and shared backgrounds can join distinct captures.
The new results must not be called leakage-free or independent-dog generalization.
The historical split and weights remain available, but their scores cannot be
directly compared with the new holdout as a measured improvement.

## Fixed runs

All runs initialize from ImageNet, never the historical DFML checkpoint. Use the
same seed 42, batch size 32, Adam, head learning rate 0.001, frozen BatchNorm
statistics, and at most 10 epochs with patience 3. Pick the earliest checkpoint
with maximum validation macro-F1. Do not tune on the test results.

| Run | Trainable parameters | Augmentation |
|---|---|---|
| resnet18-grouped-head-v2 | head only | none |
| resnet18-grouped-layer4-v2 | layer4 + head, backbone LR 1e-5 | none |
| resnet18-grouped-light-v2 | layer4 + head, backbone LR 1e-5 | light |

Light augmentation: horizontal flip p=0.5, rotation within 10 degrees (bilinear,
ImageNet-mean-like fill), brightness factor 0.9–1.1. No hue/saturation change and
no additional random crop. Validation and serving retain the existing deterministic
resize/center-crop/ImageNet normalization. Augmentation does not increase the count
of independently labeled images.

The head-vs-layer4 comparison tests unfreezing; layer4-vs-light tests augmentation.
Select the recommended run by validation macro-F1, never the best test score.
Report test metrics for all predeclared runs after their checkpoints are fixed.
No claim of statistical significance follows from this single-seed comparison.

Execution amendment: full-resolution augmentation was CPU-bound with zero loader
workers. The initial light run was interrupted and archived, and the final light
run restarts from ImageNet with four loader workers. Model, loss, learning rates,
split, augmentation distribution, selection rule and epoch budget are unchanged.
Worker seeding changes the realized augmentation sequence; the final config records
four workers for reproducibility. Controls use zero workers. The interrupted run
is excluded from the comparison; this was a throughput change, not test-driven tuning.

Subsequent user direction: stop local training and run directly on Vertex AI.
The four-worker local light attempt was also stopped and archived after one epoch.
Only the head and unaugmented layer4 local experiments completed. Further training
must run on Vertex AI. Cloud results must record hardware/library differences;
local-vs-cloud differences are not a hardware-controlled augmentation ablation.

## Execution

Local MPS with offline W&B establishes runnable experiments. This is not a Vertex
AI run and does not satisfy the cloud-training requirement. Reuse the manifest,
configuration, and commands for the subsequent cloud run. No deployment switch is
part of this experiment.

## Deployment decision after experiment completion (November 10, 2026)

The validation rule above selects `resnet18-grouped-layer4-v2` and remains the
recorded experiment outcome. After reviewing the results, Cindy chose
`resnet18-grouped-light-vertex-v2` for MS3 deployment to use the same artifact
across successful Vertex training, completed Pipeline evaluation and planned
Cloud Run serving. This separate engineering choice does not amend the original
experimental selection rule or establish superior generalization. The original
validation winner and its DVC package are retained. Christina performs the actual
deployment; changing the handoff recommendation does not update a running service.

## Supplemental cloud comparison (November 10, 2026)

After the original three runs and deployment decision, Cindy requested an additional
Vertex run without augmentation. This fourth experiment was not part of the original
predeclared three-run comparison. It clones the successful light-augmentation
CustomJob specification, changing only `--augmentation` to `none` and the unique
model/output identifiers. The immutable image, dataset snapshot, n1-standard-8 CPU,
four workers, four threads, seed 42, ImageNet initialization, layer4/head learning
rates, batch size 32, ten-epoch cap and patience three remain unchanged.

The new version is `resnet18-grouped-noaug-vertex-v2`; W&B logging remains online.
The best checkpoint is selected by validation macro-F1 before its test evaluation.
Compare the two cloud runs' configurations, learning curves, aggregate and per-class
metrics. This is a single-seed follow-up on already examined holdouts, not an
independent confirmatory test or a demonstration of statistical significance.
There is no automatic deployment switch. The exact submitted specification and
configuration diff are in `vertex/noaug/`.

## Final deployment choice after supplemental comparison (November 10, 2026)

Cindy confirmed `resnet18-grouped-noaug-vertex-v2` for deployment after reviewing
the two completed Vertex runs. Its validation macro-F1 is 0.7836 versus 0.7743
for light augmentation; the light model has higher observed test macro-F1, which
is not the selection criterion. The original three-run validation ranking remains
historical experiment evidence. The final handoff uses the supplemental cloud
checkpoint and its dedicated evaluation Pipeline, with all earlier models retained
for comparison. Christina performs the actual Cloud Run update.
