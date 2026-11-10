# Automated vision evaluation

Executed as a Vertex AI Pipeline: preprocessing -> evaluation -> report.

Model: `resnet18-grouped-light-vertex-v2`
Model SHA-256: `ee43126eca86d4891bde24239e300759c8da6625ac736fdb078eaafe047ad3ab`

| Split | Images | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| validation | 324 | 0.7778 | 0.7743 |
| test | 324 | 0.7315 | 0.7341 |

No training, tuning, model selection or deployment is performed by this pipeline.
The checkpoint and dataset are fixed inputs; aggregate metrics and confusion matrices match the existing reference.
Source labels and inferred visual groups retain the limitations of the training report.
