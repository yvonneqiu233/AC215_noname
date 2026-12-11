# Automated vision evaluation

Executed as a Vertex AI Pipeline: preprocessing -> evaluation -> report.

Model: `resnet18-grouped-noaug-vertex-v2`
Model SHA-256: `88a4fab1ee22fa1dc24c68bf416e898534d3273b34495c22a5b6a3fc1adf5f82`

| Split | Images | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| validation | 324 | 0.7870 | 0.7836 |
| test | 324 | 0.7068 | 0.7148 |

No training, tuning, model selection or deployment is performed by this pipeline.
The checkpoint and dataset are fixed inputs; aggregate metrics and confusion matrices match the existing reference.
Source labels and inferred visual groups retain the limitations of the training report.
