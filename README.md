# PawGuide

PawGuide is a Streamlit puppy-health prototype with daily check-ins, health
trends/history, stool-image classification and veterinary document retrieval.
A FastAPI backend connects the UI to the Vision and RAG services.

## Run PawGuide

Run commands from the repository root with Docker Compose, Python 3 and `uv`
installed. DVC uses the shared `pawguide-storage` remote at
`gs://pawguide-dvc-yvonneqiu/dvc_store`; authenticate with a bucket-readable
Google account if Application Default Credentials are not already configured:

```bash
gcloud auth application-default login
```

Restore the two artifacts needed for inference:

```bash
uvx --from 'dvc[gs]' dvc pull data/chroma_snapshot.dvc artifacts/vision/resnet18-v1.dvc -r pawguide-storage
```

Run the [model checksum verification](#restore-and-run-inference) below, then:

```bash
docker compose up -d --build
```

Open `http://localhost:8501`. API documentation is available on ports **8000**
(backend), **8001** (RAG), and **8003** (Vision), each at `/docs`.
The first build/start needs network access for dependencies and the RAG embedding
model. Training and re-indexing are not required to use the saved artifacts.

Compose's `chroma-init` requires `data/chroma_snapshot/chroma.sqlite3` and copies
the snapshot into `data/chroma_server/` only when that directory has no
`chroma.sqlite3`. An existing working database is preserved, even after pulling
a different snapshot. Check-ins and uploaded photographs persist in the
`backend_data` Docker volume; the working Chroma database persists in
`data/chroma_server/`.

Stop the app while retaining its data:

```bash
docker compose stop
```

## RAG pipeline (MS2)

The RAG component builds a searchable veterinary knowledge base from puppy-care PDF documents. It separates offline indexing from online retrieval using two Docker services.

The indexing pipeline (`rag/`) runs four sequential steps:

1. **Ingestion:** `ingest.py` extracts and cleans PDF text using PyMuPDF, preserving source filenames and page numbers.
2. **Semantic chunking:** `chunk.py` groups sentences based on adjacent-sentence embedding similarity and chunk-size constraints.
3. **Embedding:** `embed.py` generates 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector storage:** `load.py` uploads embeddings and metadata into the `veterinary_knowledge_semantic` ChromaDB collection using cosine distance.

The pipeline is orchestrated by `run_pipeline.py`. The separate FastAPI retrieval service (`rag-api/`) exposes `POST /retrieve`, which embeds user queries using the same model and returns the top-k matching passages with source PDF, page number, and cosine distance. The backend connects this service to the Streamlit interface. The current
assistant displays retrieved passages; it does not generate an LLM answer.

### Re-index documents (optional)

To process changed PDFs, restore the source documents and the snapshot required
by `chroma-init`, then run the offline indexing job:

```bash
uvx --from 'dvc[gs]' dvc pull data/raw.dvc data/chroma_snapshot.dvc -r pawguide-storage
docker compose up -d chromadb
docker compose --profile indexing run --rm --build rag-pipeline
```

Indexing upserts chunk IDs into the existing collection. It does not remove old
IDs when documents or chunking settings change, so this command alone is not a
clean rebuild in that case. The normal startup command skips this indexing job.

## RAG data versioning

RAG uses Git, DVC, and Google Cloud Storage (GCS) to track the original documents, intermediate processing outputs, and a restorable ChromaDB snapshot.

| Stage | Versioned content | Storage |
| --- | --- | --- |
| Raw documents | `data/raw/`: original puppy-care PDF documents | DVC pointer `data/raw.dvc` |
| Cleaned documents | `data/processed/documents.json`: extracted and normalized PDF text with source and page metadata | DVC pointer `data/processed.dvc` |
| Semantic chunks | `data/processed/semantic_chunks.json`: sentence-based semantic chunks and source metadata | DVC pointer `data/processed.dvc` |
| Embeddings | `data/processed/embeddings.npy` and `embedding_metadata.json`: document vectors and associated metadata | DVC pointer `data/processed.dvc` |
| ChromaDB snapshot | `data/chroma_snapshot/`: persisted vector database files for restoration without re-indexing | DVC pointer `data/chroma_snapshot.dvc` |

Git stores `.dvc` pointers containing content hashes; the shared GCS remote
stores their referenced artifacts.

The live ChromaDB database is persisted separately under `data/chroma_server/`. Its snapshot is tracked by DVC; the startup section describes when Compose
restores it without re-indexing.

To restore all versioned RAG artifacts (including offline intermediate files):

```bash
uvx --from 'dvc[gs]' dvc pull data/raw.dvc data/processed.dvc data/chroma_snapshot.dvc -r pawguide-storage
```

To update the processed RAG artifacts after re-indexing:

```bash
uvx --from 'dvc[gs]' dvc add data/processed
uvx --from 'dvc[gs]' dvc push data/processed.dvc -r pawguide-storage
```

To update the ChromaDB snapshot, let any indexing job finish, then stop the database and its dependent services before copying the persistent database:

```bash
docker compose stop frontend backend rag-api chromadb
mkdir -p data/chroma_snapshot
rsync -a --delete data/chroma_server/ data/chroma_snapshot/

uvx --from 'dvc[gs]' dvc add data/chroma_snapshot
uvx --from 'dvc[gs]' dvc push data/chroma_snapshot.dvc -r pawguide-storage
```

Updated `.dvc` pointers are committed to Git alongside the corresponding pipeline changes. Restoring a matching Git revision and pulling its DVC artifacts recovers the associated raw documents, processed data, and saved vector database snapshot.

## Vision baseline (MS2)

Vision classifies stool photographs using an ImageNet-pretrained ResNet-18 with
only the final four-class layer trained. The classes are `Diarrhoea`,
`LackOfWater`, `Normal`, and `SoftPoop`, inherited from the public
[DFML source dataset](https://github.com/ZhouGuoXiong/MC-SCMNet). This baseline
does not implement the source project's MC-SCMNet architecture.

The recorded five-epoch run retained 1,617 of 1,623 images after excluding six
conflicting-label copies, with a fixed 969/324/324 train/validation/test split.
Validation accuracy is **72.84%**, test accuracy **63.58%**, and test macro F1
**0.6289**. These exploratory image-level results do not establish performance
on unseen dogs or clinical usefulness. See the [baseline report](vision/reports/resnet18-v1/RESULTS.md)
for configuration, per-class results, hashes and limitations.

### Restore and run inference

For standalone Vision use, authenticate as described in [Run PawGuide](#run-pawguide)
and pull the model below. Skip the pull if the startup steps already restored it.
Inference does not require raw training images or retraining.

```bash
uvx --from 'dvc[gs]' dvc pull artifacts/vision/resnet18-v1.dvc -r pawguide-storage

# Verify the checkpoint and dataset manifest against the recorded report.
python3 - <<'PYMODEL'
import hashlib
import json
from pathlib import Path
run = Path("artifacts/vision/resnet18-v1")
expected = json.loads(Path("vision/reports/resnet18-v1/metrics.json").read_text())
assert hashlib.sha256((run / "best.pt").read_bytes()).hexdigest() == expected["model_sha256"]
assert hashlib.sha256((run / "manifest.json").read_bytes()).hexdigest() == expected["dataset_snapshot_id"]
print("Model and manifest hashes verified")
PYMODEL

docker compose up -d --build vision-api
curl --fail http://localhost:8003/health
```

Compose selects `resnet18` mode and mounts the checkpoint read-only from
`artifacts/vision/resnet18-v1/best.pt`. Health should report
`model_mode: resnet18` and `model_ready: true`. Missing or incompatible weights
fail startup; there is no silent placeholder fallback. Use
[Run PawGuide](#run-pawguide) to start the complete application.

Try predictions at `http://localhost:8003/docs`, or use:

```bash
curl -F "file=@/absolute/path/to/image.jpg" http://localhost:8003/predict
```

`POST /predict` accepts JPEG, PNG and WebP (up to 10 MiB and 24 million pixels,
minimum 8 × 8). It returns the predicted class, four probabilities, and model,
manifest and input hashes. Invalid formats or dimensions return 422; files
exceeding the byte limit return 413. The backend stores photographs and results with check-ins; Vision only
performs inference. Uploading a photograph never starts training.

For development without Docker:

```bash
uv sync --project vision --locked
VISION_MODE=resnet18 uv run --project vision --locked \
  uvicorn main:app --app-dir vision --host 127.0.0.1 --port 8003
```

Direct Python startup without `VISION_MODE` uses explicit placeholder mode
(`status: not_analyzed`, no prediction). `VISION_CHECKPOINT` overrides the model
path; `VISION_DEVICE` defaults to `cpu` for serving.

### Containerized data preparation (MS2)

Restore the immutable raw image snapshot once:

```bash
uvx --from 'dvc[gs]' dvc pull data/vision/raw-v1.dvc -r pawguide-storage
```

Then build and run the complete offline preparation pipeline with one command:

```bash
docker compose --profile vision-data run --rm --build vision-prepare
```

The `preparation` Docker target uses Vision's existing `pyproject.toml` and
`uv.lock`. It mounts raw images and their DVC pointer read-only; only
`data/vision/container-runs/` is writable. No checkpoint or GCS credentials are
needed inside the container. The `vision-data` profile keeps this job out of
normal application startup.

The job validates/decodes images, applies EXIF orientation and RGB conversion,
audits exact duplicates, excludes all copies of conflicting labels, and freezes
the seed-42 exploratory image split. It then runs the shared ImageNet
resize/crop/normalization on every retained image, checking for finite
`float32` tensors of shape `3 × 224 × 224`. Tensors stay in memory and are
regenerated during training rather than saved as a second dataset.

Outputs under `data/vision/container-runs/prepared-container-v1/`:

- `manifest.json`, `metadata.json`: sample hashes, labels, fixed split and counts.
- `duplicates.json`, `conflicts.json`: cleaning audit without modifying originals.
- `preprocessing.json`: completion status, DVC snapshot pointer, transform
  parameters and a sample input hash → output shape/range record.

An existing output directory is never overwritten. For another run, set a new
name, for example `VISION_PREPARED_VERSION=prepared-container-v2` before the
Compose command. A failed run may leave audit files; only `preprocessing.json`
with `status: completed` confirms the full pipeline finished. This job uses the
baseline's explicit image-level split; use `vision.py --groups` directly for
experiments with known dog/capture groups.

The [container run evidence](vision/reports/container-preparation/RESULTS.md)
contains a summary, the successful run log and a preprocessing input/output
example. It references the existing baseline manifest and metadata instead of
keeping duplicate copies. Baseline training below continues to use the recorded
experimental split.

### Reproduce training

Restore the raw snapshot and reuse the recorded split rather than preparing a
new one. The trainer checks image and manifest hashes and refuses to overwrite
an existing output directory.

```bash
uvx --from 'dvc[gs]' dvc pull data/vision/raw-v1.dvc -r pawguide-storage
uv sync --project vision --locked
uv run --project vision --locked python vision/train.py \
  --data data/vision/raw-v1 \
  --prepared vision/reports/resnet18-v1 \
  --output artifacts/vision/resnet18-reproduction \
  --model-version resnet18-reproduction
```

Defaults are five epochs, batch size 32, Adam at learning rate 0.001, and seed
42. Only the classifier's 2,052 parameters are trained; the backbone and its
BatchNorm statistics stay frozen. Training and inference share EXIF/RGB
conversion, resize to a 256-pixel shorter edge, 224 × 224 center crop and
ImageNet normalization, without random augmentation. Lowest validation loss
selects the checkpoint before test evaluation. Device differences can affect
floating-point results.

For a **new dataset version**, `vision/vision.py prepare` audits images,
duplicates and label conflicts and saves a fixed split. Use real dog/capture
groups when available (`--groups`); the baseline instead explicitly uses
`--allow-image-level-split --exclude-conflicting-labels`. Choose a new output
directory with `--output`; inspect available options with:

```bash
uv run --project vision --locked python vision/vision.py prepare --help
```

### Vision data and model versioning

| Artifact | Tracking |
| --- | --- |
| Original 1,623 images, unchanged | `data/vision/raw-v1.dvc` |
| Cleaned selection, split, exclusions, configuration and metrics | Git: `vision/reports/resnet18-v1/`; also included with model artifacts |
| Full checkpoint and run outputs | `artifacts/vision/resnet18-v1.dvc` |
| Shared preprocessing and environment | Git: Vision source, `pyproject.toml`, `uv.lock`; configuration also recorded in the checkpoint |

Git stores pointers and small reports; GCS stores images and model artifacts.
Preprocessed tensors are generated on demand. `data/raw.dvc` belongs to RAG,
not Vision. Restore a matching Git revision, its DVC artifacts and locked
dependencies together; do not mix manifests and checkpoints from different runs.
The restore commands above are instructions, not evidence of a clean-machine
recovery test.

For future versions, use new snapshot/run directories, preserve their source
revision and audit, then `dvc add` and `dvc push -r pawguide-storage` those
artifacts. Commit the resulting pointers and matching reports to Git. Keep old
remote artifacts available for rollback; never commit GCS credentials.

### Code layout and checks

| File | Purpose |
| --- | --- |
| `vision/prepare_pipeline.py` | Run the container data audit and validate every preprocessed tensor |
| `vision/vision.py` | Audit source images and freeze the dataset split |
| `vision/train.py` | Train the classifier, select a checkpoint and evaluate it |
| `vision/resnet.py` | Shared architecture, preprocessing and device selection |
| `vision/model.py` | Load the checkpoint and produce predictions |
| `vision/main.py` | FastAPI health and image-upload endpoints |
| `vision/Dockerfile` | Shared dependencies with separate preparation and inference targets |
| `vision/pyproject.toml`, `vision/uv.lock` | Declare and lock dependencies; Linux uses CPU Torch wheels |
| `vision/tests/` | Data preparation, model and API contract checks |
| `vision/reports/resnet18-v1/` | Recorded split, audit, configuration and measured results |

Offline: source images → `vision.py` audit and fixed split → `train.py`
training and evaluation → checkpoint and reports. Raw images remain unchanged.

Online: frontend → backend → `main.py` upload validation → `model.py` decoding
and checkpoint inference using `resnet.py` preprocessing → backend stores the
result → frontend displays it. The checkpoint loads once at service startup;
serving does not download ImageNet weights.

Run the synthetic-fixture checks with:

```bash
uv run --project vision --locked python -m unittest discover -s vision/tests -v
```

These checks cover split integrity, frozen weights, preprocessing, checkpoint
loading and the API contract; measured model performance is in the baseline report.
