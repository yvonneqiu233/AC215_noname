# PawGuide Vision: File Guide

## Files and responsibilities

| File | Responsibility |
| --- | --- |
| `vision.py` | Validate raw images, audit exact duplicates and label conflicts, and freeze the train/validation/test split. |
| `train.py` | Verify the frozen manifest and image hashes; train only the ResNet-18 classifier; select on validation loss; evaluate test data after selection. |
| `resnet.py` | Shared model architecture, ImageNet preprocessing and CPU/MPS/CUDA device selection. |
| `model.py` | Decode images, load a trained checkpoint once, and return predictions in the backend's existing response format. Also retains explicit placeholder mode. |
| `main.py` | FastAPI `/health` and multipart `/predict` endpoints. |
| `Dockerfile` | Package the inference API and install locked dependencies. The checkpoint is mounted separately. |
| `pyproject.toml`, `uv.lock` | Runtime/development dependencies and exact resolved versions. Linux uses CPU Torch wheels. |
| `tests/test_prepare.py` | Data validation, stable splits, group isolation and conflict-exclusion tests. |
| `tests/test_resnet.py` | Frozen weights/BatchNorm, manifest integrity, shared preprocessing, checkpoint and HTTP contract tests. |
| `reports/resnet18-v1/` | Recorded split, exclusions, hyperparameters, training history and measured results for the baseline. |

## Offline data and training flow

```text
Raw source images
  -> vision.py: validate / audit / exclude ambiguous duplicates / split once
  -> manifest.json + metadata.json + duplicates.json + conflicts.json
  -> train.py: verify hashes, load ImageNet-pretrained ResNet-18
  -> train fc.weight and fc.bias for five epochs
  -> choose lowest validation loss, then evaluate test set
  -> best.pt + config.json + history.json + metrics.json + predictions.json
```

`vision.py` does not train. `train.py` does not invent or reshuffle splits.
Both leave the raw source files unchanged. By default, conflicting labels stop
preparation. `--exclude-conflicting-labels` explicitly excludes every copy in
an ambiguous pixel group and records it in `conflicts.json`.

The four class labels are `Diarrhoea`, `LackOfWater`, `Normal`, `SoftPoop` in
that order. They come from source directories. Dog/capture identities are
unknown for the recorded exploratory image-level split, so its scores cannot
establish generalization to unseen dogs.

## Online inference flow

```text
Frontend -> Backend -> Vision /predict
  -> main.py: validate upload and hash input bytes
  -> model.py: decode / correct EXIF orientation / convert to RGB
  -> resnet.py: resize / center crop / tensor conversion / normalize
  -> loaded checkpoint -> four probabilities and predicted class
  -> Backend stores result with the check-in -> Frontend displays it
```

The service loads a checkpoint once at startup. Training is never triggered
by an upload. `ResNetModel` constructs the architecture without downloading
ImageNet weights, then loads the full saved state using `weights_only=True`.

ResNet responses use `status: success`, matching the existing backend and
frontend. They include the class probabilities, predicted label, model
version/hash, dataset manifest hash and input hash. Placeholder responses use
`status: not_analyzed`, `model_ready: false` and no predicted label.

Bad images return 422; images over 10 MiB return 413. Missing or incompatible
weights fail startup when ResNet mode is requested.

## What is frozen?

The pretrained convolutional backbone has `requires_grad=False`. Only the
new 512-to-4 fully connected layer receives optimizer updates (2,052
parameters). The backbone also stays in evaluation mode to preserve BatchNorm
running means/variances; freezing gradients alone would not do this.

Training and inference use the same deterministic ImageNet transform. This
baseline uses no random augmentation. Validation loss selects the checkpoint;
the final test results do not select a model or training setting.

## Running and sharing

See [README.md](README.md) for full commands and
[the baseline results](reports/resnet18-v1/RESULTS.md) for measured performance.
Raw images and `artifacts/vision/` weights are ignored by Git. Small manifests
and reports are included under `vision/reports/`. A teammate must restore a
checkpoint with the recorded hash, or reproduce training with the recorded
manifest, before selecting `VISION_MODE=resnet18`.

The Compose configuration defaults to placeholder mode and mounts
`artifacts/vision/` read-only. To use a trained model, run:

```bash
VISION_MODE=resnet18 docker compose up -d --build vision-api
```

The Vision API does not persist photographs or health records. Those are
handled by the already-integrated backend.
