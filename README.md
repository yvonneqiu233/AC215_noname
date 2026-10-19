# PawGuide

## Vision baseline (MS2)

The vision component prepares the public DFML subset and trains an
ImageNet-pretrained ResNet-18 with only its final four-class layer unfrozen.
See [Vision setup, training and API instructions](vision/README.md) and
[the measured baseline results](vision/reports/resnet18-v1/RESULTS.md).

The recorded 5-epoch run uses 1,617 images after excluding six conflicting-label
duplicates. Validation accuracy is **72.84%**, test accuracy **63.58%**, and test
macro F1 **0.6289** (image-level exploratory split; unseen-dog generalization is
not established). The trained checkpoint and offline Docker inference were verified.

From the repository root, after restoring/preparing the image data:

```bash
uv sync --project vision --locked
uv run --project vision --locked python vision/train.py
VISION_MODE=resnet18 docker compose up -d --build vision-api
```

The checkpoint is stored locally at `artifacts/vision/resnet18-v1/best.pt` and
mounted read-only into the Vision service. Model weights and raw images are
excluded from Git; recorded manifests, configuration and metrics are under
`vision/reports/`. Other machines must reproduce training or restore the same
checkpoint and verify its hash before enabling ResNet mode. Without the
`VISION_MODE=resnet18` setting, Compose uses the explicit placeholder mode.

## Vision data and model versioning

Vision versions the raw images, the cleaned sample selection and split, the
preprocessing specification, and the trained model/results. The existing
`data/raw.dvc` covers RAG source data, not Vision images.

| Stage | Versioned content | Storage |
| --- | --- | --- |
| Raw images | `data/vision/raw-v1/`: all 1,623 source images, including the six conflicting-label copies | DVC pointer `data/vision/raw-v1.dvc`, published using the workflow below |
| Cleaned selection and split | Manifest of 1,617 retained images; fixed 969/324/324 train/validation/test split; exclusion audit and hashes | Git under `vision/reports/resnet18-v1/`, also included in the model's DVC artifact directory |
| Preprocessing | EXIF/RGB, resize/crop, ImageNet normalization, configuration ID and locked dependencies | Git code and lockfile; `config.json` and checkpoint record preprocessing |
| Model and results | `artifacts/vision/resnet18-v1/`: full checkpoint, configuration, metrics, predictions and verification records | Published through `artifacts/vision/resnet18-v1.dvc` |

The shared DVC remote is `pawguide-storage`, at
`gs://pawguide-dvc-yvonneqiu/dvc_store`. Git stores the small `.dvc` pointers;
GCS stores their referenced content. Preprocessed tensors are generated on
read rather than stored as a separate dataset. Restoring the raw snapshot,
recorded manifest, matching Git revision and locked environment lets us
regenerate them. Cleaning is represented by the manifest and exclusion audit,
without modifying the raw images. Cross-device floating-point results can vary.

See [Vision publication and recovery commands](vision/README.md#version-management-and-recovery).
Raw-image recovery requires the new `data/vision/raw-v1.dvc` pointer to be
committed and its data pushed using that workflow. Model recovery is available
independently of the raw-image snapshot. A successful upload alone does not
constitute a clean-machine restore test.
