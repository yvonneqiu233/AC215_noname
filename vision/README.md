# Vision — ResNet-18 baseline and image API

This module prepares the public DFML subset, trains an ImageNet-pretrained
ResNet-18 with only its final layer unfrozen, and serves four-class predictions.
The source MC-SCMNet architecture is not used in this baseline.
Source: https://github.com/ZhouGuoXiong/MC-SCMNet . The source README says the
complete dataset and MC-SCMNet code require contacting the authors.

## 1. Create the independent Vision environment

From the PawGuide repository root:

```bash
uv sync --project vision --locked
```

Pillow and scikit-learn support data preparation and evaluation. Torch and
Torchvision provide ResNet-18; FastAPI and Uvicorn serve predictions. Linux uses
CPU Torch wheels to keep the serving container free of CUDA dependencies.

## 2. Download, audit and freeze the dataset split

```bash
mkdir -p data/vision
git clone --depth 1 https://github.com/ZhouGuoXiong/MC-SCMNet.git data/vision/MC-SCMNet
uv run --project vision --locked python vision/vision.py prepare \
  --allow-image-level-split --exclude-conflicting-labels
```

Skip cloning if that directory already contains your checkout. Inspect images
and label definitions before interpreting any later model evaluation. Labels
are inherited from the four source directories, not newly verified diagnoses.

`--allow-image-level-split` explicitly selects an exploratory stratified image
split because dog/capture IDs are unknown. Approximate proportions: train 60%,
validation 20%, test 20%. This split cannot establish generalization to new dogs.

If real dog/capture groups are available, create `data/vision/groups.csv` with
`image_path,group_id` columns. Paths are relative to the `datasets` directory;
include every image. Use the same group for all images from a dog when testing
generalization to unseen dogs. A filename or class label is not a dog ID.

```bash
uv run --project vision --locked python vision/vision.py prepare \
  --groups data/vision/groups.csv --output data/vision/prepared-grouped-v1
```

Groups may include multiple classes. Grouped splits keep groups together;
proportions are approximate and the script fails if any split lacks a class.
At least five groups containing each class are required before the first split,
and four in the remaining train/validation portion before its split.

Outputs in `data/vision/prepared-v1/`:

- `manifest.json`: image path, label, group, split, file/pixel hashes and dimensions.
- `metadata.json`: source commit when available, class order, seed, counts,
  manifest checksum and limitations.
- `duplicates.json`: duplicate-to-retained-image mapping; source files are untouched.
- `conflicts.json`: every copy excluded due to identical pixels with conflicting labels.

The script refuses to overwrite an existing output directory. Reuse that
manifest across experiments. To intentionally create another dataset version,
specify a new `--output`; do not reshuffle until a score looks better.

Unreadable or oversized images and inconsistent group assignments stop
preparation. Conflicting duplicate labels also stop preparation by default.
The public source contains label conflicts, so the baseline command explicitly
uses `--exclude-conflicting-labels`: every copy in each conflicting pixel group
is excluded, without changing the source files or selecting a preferred label.
The excluded paths, labels and hashes are recorded in `conflicts.json`, with
counts in metadata. Only exact RGB pixel duplicates are detected;
near-duplicates and related captures still need review/grouping.

JPEG, PNG and WebP are accepted based on decoded format. The public dataset
includes WebP files named `.jpg`; they are decoded normally without renaming or
rewriting the source. The manifest records `image_format`, and metadata includes
format counts after deduplication. Training must likewise decode by content.
Offline preparation accepts up to 24 million pixels and 10 MiB per image;
the dataset contains two 3936 x 5248 images. This does not define future API
upload limits.

Raw images and model weights are ignored by Git. Keep the small split manifests,
metadata, configuration and metrics in `vision/reports/` for a recorded run.
Share the matching checkpoint separately, checking its SHA-256 against metrics.

## 3. Train the MS2 baseline

```bash
uv run --project vision --locked python vision/train.py
```

Defaults: `ResNet18_Weights.IMAGENET1K_V1`, four output classes, 5 epochs,
batch size 32, Adam with learning rate 0.001 and weight decay 0,
cross-entropy loss, seed 42, 4 CPU threads and 0 data-loader workers.
`--device auto` chooses CUDA, then Apple MPS, then CPU when available;
the default Linux environment is CPU-only. Use `--device cpu` to force CPU.

Class order is fixed: **Diarrhoea, LackOfWater, Normal, SoftPoop**. These are
the dataset's directory labels. They are not expert-confirmed diagnoses.

Only `fc.weight` and `fc.bias` are trainable (2,052 parameters).
The backbone stays in evaluation mode so BatchNorm running statistics also
remain unchanged. Each training batch runs the frozen backbone and optimizes
the final layer. The test set is untouched until checkpoint selection is over.
The checkpoint with the lowest validation cross-entropy is selected; an exact
tie keeps the earlier epoch. There is no hyperparameter search in this baseline.

Training and inference both use EXIF orientation correction, RGB conversion,
bilinear resize of the shorter edge to 256, a 224 x 224 center crop, conversion
to [0, 1], and ImageNet normalization (mean 0.485/0.456/0.406, standard deviation
0.229/0.224/0.225). No random augmentation is used. The center crop can omit
off-center content; augmentation and preprocessing comparisons are MS3 work.

The trainer verifies the manifest and each source image's SHA-256 before
training, checks cross-split group/duplicate leakage, and refuses to overwrite
an existing run directory. It never silently creates another data split.

Outputs in `artifacts/vision/resnet18-v1/`:

- `best.pt`: full model state, class order, model version, dataset manifest hash,
  preprocessing specification and selected epoch; no download is needed to serve it.
- `config.json`: hyperparameters, library versions and hashes of training source files.
- `history.json`: training and validation loss, accuracy and macro F1 per epoch.
- `metrics.json`: selected model's validation/test accuracy, macro F1, per-class
  precision/recall/F1, confusion matrices, majority-class baseline and checkpoint hash.
- `predictions.json`: validation and test predictions for inspection.
- `manifest.json`, `metadata.json`, `duplicates.json`, `conflicts.json`: exact input split and audit.

Confusion matrix rows are true labels and columns are predictions, in the class
order above. Training metrics are accumulated while the head changes within an
epoch; validation/test metrics describe a fixed model.

To reproduce an existing run, use its recorded manifest, not a fresh split:

```bash
uv run --project vision --locked python vision/train.py \
  --prepared vision/reports/resnet18-v1 \
  --output artifacts/vision/resnet18-reproduction \
  --model-version resnet18-reproduction
```

Restore the source dataset revision recorded in `metadata.json` first. The
trainer checks that image contents still match. Reproducibility means the same
data, settings and procedure; device/library differences can change floating
point results. The full source dataset is not included in the Git repository.

Recorded results and limitations are in [the baseline report](reports/resnet18-v1/RESULTS.md).

The recorded run retained 1,617 of 1,623 source images after excluding six
conflicting-label copies. Train/validation/test sizes are 969/324/324. Epoch 5
had the lowest validation loss: validation accuracy **72.84%**, test accuracy
**63.58%**, test macro F1 **0.6289**. The training-majority-class baseline scores
**30.25%** on the test set. These are exploratory image-level results.

## Verification

```bash
uv run --project vision --locked python -m unittest discover -s vision/tests -v
```

Tests use synthetic fixtures and check stable splits, corruption and leakage
rejection, frozen backbone/BatchNorm, checkpoint loading, shared preprocessing,
class ordering, and the HTTP prediction contract. They do not measure model
performance; only the recorded real-data run does that.

## Run the Vision API independently

From the repository root:

```bash
VISION_MODE=resnet18 uv run --project vision --locked \
  uvicorn main:app --app-dir vision --host 127.0.0.1 --port 8003
```

Open http://localhost:8003/docs to try the API, or upload an image:

```bash
curl -F "file=@/absolute/path/to/image.jpg" http://localhost:8003/predict
```

The service loads `artifacts/vision/resnet18-v1/best.pt` by default. Override
the path with `VISION_CHECKPOINT`; `VISION_DEVICE` defaults to `cpu` for serving.
The service itself does not save photographs; the integrated backend stores
images and links results to health records.

### API contract

- `GET /health`: service status, selected model mode, and readiness.
- `POST /predict`: multipart field `file`; accepts JPEG, PNG and WebP based on
  decoded content, up to 10 MiB and 24 million pixels, at least 8 x 8 pixels.
- Images receive the shared preprocessing described above.
- ResNet replies contain `status: success` (the existing frontend/backend contract),
  `model_mode: resnet18`, the predicted label, four softmax probabilities, model
  version, checkpoint SHA-256, dataset manifest SHA-256 and input SHA-256.
- Placeholder replies contain `status: not_analyzed`, `model_mode: placeholder`,
  `predicted_label: null`, empty `class_probabilities`, and `input_sha256` for
  the uploaded bytes. Model version/hash and dataset snapshot fields are null.
- Invalid images return 422; files above the byte limit return 413. Missing or
  incompatible checkpoints fail startup in ResNet mode, without a silent fallback.

### Optional standalone container

```bash
docker build -t pawguide-vision ./vision
docker run --rm -p 127.0.0.1:8003:8003 \
  -e VISION_MODE=resnet18 \
  -e VISION_CHECKPOINT=/app/artifacts/resnet18-v1/best.pt \
  -v "$PWD/artifacts/vision:/app/artifacts:ro" pawguide-vision
```

`vision/Dockerfile` packages the API and shared model code, not the source
dataset or a training job. The checkpoint is mounted read-only at runtime.

### Use the integrated app

After training or restoring the checkpoint:

```bash
VISION_MODE=resnet18 docker compose up -d --build vision-api
```

The existing backend calls this service; the frontend displays `success` results
on check-in and in history. The remaining services still use their own setup.
Compose defaults to explicit `placeholder` mode so the app skeleton can run on
a teammate's machine before the checkpoint is restored.

### Sources

- [Torchvision ResNet-18 weights and preprocessing](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [PyTorch transfer learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Source dataset repository](https://github.com/ZhouGuoXiong/MC-SCMNet)

Training is an offline job. Uploading a photograph only runs inference with the
loaded checkpoint. These exploratory image-level results do not establish
generalization to new dogs or clinical usefulness; probabilities are uncalibrated.
