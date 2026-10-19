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
