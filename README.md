# PawGuide

PawGuide is an AI-powered puppy digestive-health tracking prototype with daily
check-ins, longitudinal health history, stool-image classification and grounded
veterinary question answering. A Streamlit frontend communicates with a FastAPI
backend, which orchestrates a ResNet-18 Vision API, a ChromaDB-backed RAG API,
and Gemini on Vertex AI. It is an educational prototype, not a veterinary diagnostic tool.

## Live application

**Public application:** http://35.243.191.18

PawGuide is deployed on Google Kubernetes Engine (GKE) in the `us-east1` region. The application consists of four independently deployed services: Streamlit frontend, FastAPI backend, RAG API, and Vision API.

Health records and image metadata are persisted in Cloud SQL PostgreSQL, while uploaded images are stored in Google Cloud Storage. GitHub Actions automatically tests, builds, and deploys application changes merged into `main`.

This is an educational prototype without application-level user authentication or clinical validation. Please use synthetic health records and non-sensitive images only.

## Documentation

- [Application design and API contracts](docs/DESIGN.md)
- [Testing, coverage and continuous integration](docs/TESTING.md)
- [Milestone 4 implementation and operational runbook](#milestone-4-application-integration-testing-and-monitoring)
- [Vision evaluation pipeline](vision/pipelines/README.md)
- [MS5 Vision model release](#ms5-vision-model-release)
- [Milestone 5: Kubernetes deployment and CI/CD](#milestone-5-kubernetes-deployment-and-cicd)

## Using the care journal

Choose **Explore Mochi’s journal** for a read-only example with saved check-ins and a question that draws on both Mochi’s records and the veterinary handbook. The sample opens on its most recent recorded day.

Choose **Add my puppy**, enter a name and select **Open my journal**. Select **Add first check-in** to start, or **Puppy profile** to add a photo. This browser remembers the journal selection and name in site storage. Clearing site data or changing browsers removes that shortcut. To reconnect an existing journal, choose **Add my puppy**, enter a display name, expand **Already have a puppy ID?**, and enter the saved ID. You can find your journal ID under **Puppy profile**. Profiles on a shared browser are available to anyone using it.

- In **Journal**, select a day from the week strip or use **Choose date** to backfill an older day. A dot marks days with saved check-ins. New check-ins use the selected date.
- Open a record to review it. The latest entry for that day opens by default. Select **View stool photo** to load its photograph. The weight chart shows the last recorded weight for each day with a measurement.
- To remove one entry from a personal journal, select **Delete check-in** in that record. Check the date and record number in the confirmation, then choose **Keep check-in** to cancel or **Delete permanently** to remove the record and its attached photo. Other check-ins on the same day remain in the journal.

[Local deletion acceptance tests](docs/TESTING.md#journal-record-deletion)

## MS5 Vision model release

The `Deploy to GKE` workflow runs the four component suites and system integration tests on application changes pushed to `main`. Changes confined to Markdown, `docs/` or `evidence/` skip deployment. After the tests pass, it looks up an approved checkpoint for the committed training inputs. The first run for a new input combination prepares the DVC image snapshot with the reviewed group assignments, builds a digest-pinned training image, then submits the existing ResNet-18 trainer as a Vertex AI CustomJob. Changes to `data/vision/raw-v1.dvc`, the group mapping, training code, dependencies or release policy produce a new input fingerprint. Update the group CSV alongside new images to keep related images in one split. App-only updates reuse the approved checkpoint. A manual run on `main` follows the same rules.

A candidate needs **validation macro-F1 ≥ 0.75**. Macro-F1 gives each of the four classes equal weight. The floor allows a modest margin below the reference model's validation result of 0.7836. Test macro-F1 is reported separately. The gate checks the run status, candidate version, data manifest and checkpoint bytes. A failed check stops the workflow before application images are built or deployed. The approval JSON records the version, GCS checkpoint URI, SHA-256, dataset identity and score. The build verifies the downloaded checkpoint hash again. After GKE rollout, a request to `/predict` must return the approved version, checksum and dataset identity. The workflow saves the response for inspection. A failed post-rollout check marks the deployment run failed and requires operator review.

Cloud prerequisites for the GitHub deployment identity include reading the DVC snapshot, submitting and inspecting Vertex CustomJobs in `us-central1`, acting as the training service account, pushing to the training and serving Artifact Registry repositories, and reading and creating objects under `gs://pawguide-dvc-yvonneqiu/vision-ms5/`. The Vertex runtime identity needs read access to the input bundle and create access to its run prefix. Before the first rollout, a cluster administrator applies the updated `k8s/github-deploy-rbac.yaml` so the deployment identity can send the verification request to the internal Vision Service. Cloud run artifacts live under `vision-ms5/runs/` and approved model receipts under `vision-ms5/approved/`. The first run with new inputs incurs a Vertex training job. [Workflow](.github/workflows/deploy-gke.yml) · [Coverage and release tests](docs/TESTING.md#4-test-coverage)


## Personalized assistant

The Assistant includes the selected puppy's recent check-ins: owner-entered text,
measurements, and saved Vision classification labels/probabilities. It uses up to
14 check-ins in the last 30 calendar days. Original photographs are not sent to
the LLM. Answers can cite owner records as `[Record ID]` and veterinary passages
as `[1]`, `[2]`; expand **View N check-ins** below the answer to inspect the supplied records.
Use **Your journals** to switch the record context. The sample uses the 30 days ending on Mochi’s latest check-in. Personal journals use the current date. Journal IDs identify records in this login-free prototype and do not authenticate owners.

Before LLM generation, the backend deterministically computes recorded weight differences, categorical changes in appetite, activity and stool consistency, observation gaps, and agreement between owner-reported stool consistency and Vision classifications.

These comparisons are included in the structured health context supplied to Gemini. The frontend also displays code-computed comparisons separately under **Recorded Health Changes**, allowing users to inspect observed changes independently of the generated narrative.

Missing observations are excluded from comparisons, and same-day observations are not interpreted as longitudinal trends. Recorded changes are descriptive rather than clinical assessments.

After updating the code, rebuild the changed services:

```bash
docker compose up -d --build backend frontend
```

Save a check-in (optionally with an image), then ask: "Summarize my recent
check-ins and report the image model classifications, without medical advice."
A missing history falls back to general reference-based answering. See
[design](docs/DESIGN.md#personalized-answers-from-saved-check-ins) and
[tests](docs/TESTING.md#personalized-check-in-context-tests) for details.

## Run PawGuide

Run commands from the repository root. Install Docker with Compose, Python 3,
uv and Google Cloud CLI. Access to the shared DVC remote and a Google Cloud
identity authorized to use Vertex AI are required for the full application.

### 1. Restore inference artifacts

DVC uses the `pawguide-storage` remote at
`gs://pawguide-dvc-yvonneqiu/dvc_store`. Authenticate with a bucket-readable
Google account if Application Default Credentials are not already configured:

```bash
gcloud auth application-default login
uvx --from 'dvc[gs]' dvc pull \
  data/chroma_snapshot.dvc \
  artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc \
  -r pawguide-storage
```

Verify the selected checkpoint using the checksum in
[Retrieve the MS3 model and large artifacts](#retrieve-the-ms3-model-and-large-artifacts).
Training and re-indexing are not required for ordinary startup.

### 2. Configure local credentials

Set the following values in the repository-root `.env` file (preserve any
existing settings):

```dotenv
GCP_PROJECT=new-acp-workspace
GEMINI_MODEL=gemini-3.5-flash-lite
ENABLE_RAG_EVAL_LOGGING=false
```

The current Compose configuration mounts an authorized Google service-account
credential JSON from `../secrets/pawguide-dvc-key.json` relative to the repository
root, read-only, at `/app/secrets/gcp-key.json`. Obtain credentials through the
project administrator using the team's approved access procedure. The identity
must have permission to invoke Vertex AI. Host ADC used by DVC does not
automatically become available inside the backend container. Do not commit or
share credential files or secrets in Git. Cloud Run uses its runtime service
account rather than this local file mount.

### 3. Start the application with one command

```bash
docker compose up -d --build
```

Open http://localhost:8501. API documentation is available at `/docs` on ports
8000 (backend), 8001 (RAG), and 8003 (Vision). The first build/start requires
network access for dependencies and the RAG embedding model.

```bash
docker compose ps
curl --fail http://localhost:8000/health
curl --fail http://localhost:8001/health
curl --fail http://localhost:8003/health
curl --fail http://localhost:8501/_stcore/health
```

Vision health should report `model_mode: resnet18` and `model_ready: true`.
`chroma-init` is a one-time initialization container; exiting successfully is
expected. It copies `data/chroma_snapshot/` into `data/chroma_server/` only when
no working `chroma.sqlite3` exists. Existing working databases are preserved.
The `backend_data` named volume preserves local records and photographs.

Stop the application while retaining data:

```bash
docker compose stop
```

Do not use `docker compose down -v` for normal shutdown. The existing local stack
has been verified; an independent fresh-clone startup remains unverified.

## Frontend, backend, and service integration (MS2)

### User interface — Streamlit (`app/`)

The MS2 prototype introduced the four workflows below. The current interface groups them under **Journal** and **Ask PawGuide**. [Care journal guide](#using-the-care-journal)

| UI section | User action | Backend interaction |
| --- | --- | --- |
| **Daily Check-in** | Record a puppy's age, weight, appetite, activity, stool consistency, and notes; optionally upload a stool image | `POST /records`, then `POST /records/{record_id}/image` for image uploads |
| **Health Overview** | View weight trends and health-record summaries | `GET /records/{puppy_id}` |
| **Health History** | Review earlier check-ins, saved photos, and associated model predictions | `GET /records/{puppy_id}` and `GET /records/{record_id}/image` |
| **PawGuide Assistant** | Ask a puppy-care question and view a grounded answer or safe fallback with source passages | `POST /ask` |

The demo UI uses a sample puppy identifier (`puppy_001`). Streamlit communicates
with FastAPI over HTTP; it does **not** connect directly to SQLite, ChromaDB, or
the vision model. The frontend API base URL is controlled by
`PAWGUIDE_API_URL` (set to `http://backend:8000` inside Compose).

### Backend — FastAPI (`backend/`)

The backend validates incoming data using Pydantic, stores longitudinal health
records, associates uploaded images with check-ins, and routes requests to the
RAG and Vision APIs. The current endpoints are:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Backend availability check |
| `POST` | `/records` | Validate and save a check-in; return its new record ID |
| `GET` | `/records/{puppy_id}` | Retrieve ordered check-in history with associated image-analysis metadata |
| `POST` | `/records/{record_id}/image` | Validate, classify, and save one stool photograph associated with a record |
| `GET` | `/records/{record_id}/image` | Serve the stored photograph when the user opens it |
| `DELETE` | `/puppies/{puppy_id}/records/{record_id}` | Remove the specified check-in and its attached photograph. Returns 204 on success or 404 if the record does not belong to that puppy or no longer exists |
| `GET` | `/puppies/{puppy_id}/avatar` | Return the saved WebP portrait, or 404 when none has been uploaded |
| `PUT` | `/puppies/{puppy_id}/avatar` | Replace the personal journal’s portrait with an uploaded JPG, PNG or WebP |
| `POST` | `/vision/predict` | Forward an image to the Vision API without saving a check-in |
| `POST` | `/ask` | Retrieve evidence, evaluate sufficiency, generate and validate an answer or return a safe fallback |

The backend returns 403 for attempts to add or delete a Mochi check-in, attach a photo to one of Mochi’s records, or replace Mochi’s avatar. Sample history, saved photos and Ask PawGuide remain available.

The backend selects storage through `database.py` and `storage.py`. It uses Python's built-in **SQLite** database at
`backend/runtime/pawguide.db` when run locally, or `/app/runtime/pawguide.db`
inside its container. The backend creates these tables on startup.

- `checkins`: puppy ID, observation date, age, weight, appetite, activity,
  stool consistency, and notes.
- `checkin_images`: a one-to-one record link, stored image filename, SHA-256
  digest, inference status, predicted label, class probabilities, model mode,
  model version, and an informational notice.
- `pending_image_deletions` stores photo filenames awaiting removal after the record deletion commits. The backend retries these files if storage is temporarily unavailable.

Uploaded image files are stored under `runtime/images/` alongside the SQLite
file. In Docker, the named volume `backend_data:/app/runtime` preserves both
records and images across normal container restarts and `docker compose down`
(without `-v`). The raw image itself is **not** stored in a database BLOB: the
database stores the filename and analysis metadata. Cloud Run instead uses Cloud SQL PostgreSQL and GCS, as described in the MS4 persistent storage section below.

The backend talks to other services using Compose DNS names and environment
variables: `RAG_API_URL=http://rag-api:8001` and
`VISION_API_URL=http://vision-api:8003`. The RAG service accesses ChromaDB at
`chromadb:8000` *inside* the Compose network (host access uses port 8002).
These internal URLs differ from the public localhost URLs used to test APIs
from your computer.

The MS4 assistant generates evidence-grounded answers using Gemini, with retrieval and faithfulness guards. Stool image predictions and generated answers are **not a veterinary diagnosis**.

### Container orchestration — Docker Compose

`docker-compose.yaml` coordinates the services below. Each custom Python
service has its own Docker build context, `pyproject.toml`, and locked `uv`
dependencies; ChromaDB is a third-party image. The offline `rag-pipeline`
container is enabled on demand with the `indexing` profile rather than during
normal application startup.

| Compose service | Host port | Responsibility |
| --- | --- | --- |
| `frontend` | `8501` | Streamlit interface |
| `backend` | `8000` | FastAPI application, SQLite, upload storage and API orchestration |
| `rag-api` | `8001` | Sentence embeddings and ChromaDB passage retrieval |
| `chromadb` | `8002` | Persistent veterinary document vector database |
| `vision-api` | `8003` | ResNet18 image classification |
| `chroma-init` | None | One-time check/copy of downloaded DVC snapshot into writable ChromaDB storage |
| `rag-pipeline` (optional) | None | Offline document ingestion, chunking, embedding and indexing |

The `chroma-init` service restores `data/chroma_snapshot/` into
`data/chroma_server/` **only if the working SQLite database file is absent**.
It does not overwrite an existing database; a stale or empty *existing* working
database must be examined and backed up before replacement. First-time users
must complete the `dvc pull` step before starting Compose. The RAG embedding
model may take time to load, so test retrieval only after its API has finished
starting. The current Compose configuration waits for RAG and Vision health checks before starting the backend.

## RAG pipeline (MS2)

The RAG component builds a searchable veterinary knowledge base from puppy-care PDF documents. It separates offline indexing from online retrieval using two Docker services.

The indexing pipeline (`rag/`) runs four sequential steps:

1. **Ingestion:** `ingest.py` extracts and cleans PDF text using PyMuPDF, preserving source filenames and page numbers.
2. **Semantic chunking:** `chunk.py` groups sentences based on adjacent-sentence embedding similarity and chunk-size constraints.
3. **Embedding:** `embed.py` generates 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector storage:** `load.py` uploads embeddings and metadata into the `veterinary_knowledge_semantic` ChromaDB collection using cosine distance.

The pipeline is orchestrated by `run_pipeline.py`. The separate FastAPI retrieval service (`rag-api/`) exposes `POST /retrieve`, which embeds user queries using the same model and returns the top-k matching passages with source PDF, page number, and cosine distance. The backend connects this service to the Streamlit interface. In MS2 the assistant displayed retrieved passages only; the current MS4 workflow adds guarded Gemini answer generation.

## RAG Pipeline and Retrieval Evidence

The `evidence/` directory contains reproducible examples demonstrating the RAG workflow.

- `rag_pipeline.log`: Execution logs from the containerized indexing pipeline, including document ingestion, semantic chunking, embedding generation, and ChromaDB loading.
- `rag_api.log`: Logs from the FastAPI retrieval service.
- `retrieval_example.json`: Example response from `POST /retrieve`, demonstrating retrieval of veterinary passages from ChromaDB.
- `backend_ask_example.json`: Optional integration test demonstrating retrieval through the main PawGuide backend.

The pipeline uses DVC-tracked puppy-care PDF documents as input. The retrieval example uses the query: *"What are common symptoms of digestive problems in dogs?"*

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

### MS3 additions: final-stage fine-tuning and experiment tracking

The initial local runs below are retained as historical experiments; use the
[grouped-split results](vision/reports/ms3-grouped/RESULTS.md) for the final MS3
comparison. Historical test macro-F1 is **0.6889** for
layer4 fine-tuning, **0.6432** for the head-only continuation, and **0.6289** for
the MS2 baseline. SoftPoop F1 is **0.5812**, **0.5172**, and **0.4815**, respectively.
See the [run comparison and confusion matrices](vision/reports/ms3-finetuning/RESULTS.md)
for configurations, limitations, and saved-model/API verification.

The training command now supports `--trainable layer4`, which updates the final
ResNet-18 residual stage and the classification head. Earlier stages stay frozen.
All BatchNorm running statistics stay fixed; the affine parameters in `layer4`
are trainable. Serving uses the same architecture, preprocessing and class order.

The first comparison continues from MS2 `best.pt` for five additional epochs.
Both runs use the same 969/324/324 manifest, seed 42, batch size 32, deterministic
preprocessing, Adam, and no augmentation. The classifier learning rate is
`1e-4`; the unfrozen stage uses `1e-5`. A head-only continuation controls for the
extra training time. Each run selects its checkpoint by minimum validation loss,
then evaluates the historical test split. No external images are added.

**Evaluation limitation:** the external-data audit found same-scene near-duplicates
across the original DFML splits. These runs are exploratory comparisons on that
historical split, not independent estimates of generalization to unseen dogs or
scenes. The original MS2 artifacts remain intact. The grouped-split experiments
documented below address known cross-split visual overlap and start from fresh
ImageNet weights, rather than the checkpoint trained on the overlapping old split.

From the repository root, install the locked training dependencies:

```bash
uv sync --project vision --frozen --group training
```

Run the fine-tuning experiment into a new directory (existing outputs are rejected):

```bash
uv run --project vision --group training python vision/train.py \
  --data data/vision/raw-v1 --prepared data/vision/prepared-v1 \
  --init-checkpoint artifacts/vision/resnet18-v1/best.pt \
  --trainable layer4 --lr 0.0001 --backbone-lr 0.00001 \
  --epochs 5 --batch-size 32 --seed 42 --device auto \
  --wandb-mode offline --wandb-project pawguide-vision \
  --output artifacts/vision/resnet18-ms3-layer4-v1 \
  --model-version resnet18-ms3-layer4-v1 \
  --limitation 'Known same-scene near-duplicates cross the historical DFML splits; exploratory comparison only.'
```

For the control, run the same command with `--trainable head`, and replace both
the output directory and model version with `resnet18-ms3-head-control-v1`.
The `--backbone-lr` argument is unused for the head-only control. Use distinct
output names when reproducing runs. Initialization verifies architecture, class
order, preprocessing, and dataset manifest checksum before loading weights.

Each run saves its configuration, source/checkpoint hashes, epoch history,
validation/test metrics, per-image predictions and `best.pt`. W&B records loss,
accuracy, macro-F1, and each class's F1/recall. Offline mode requires no W&B login;
its local log is not a hosted dashboard. To upload it later to the intended team
workspace, authenticate and sync the specific offline-run directory:

```bash
uv run --project vision --group training wandb login
uv run --project vision --group training wandb sync \
  --entity YOUR_TEAM --project pawguide-vision \
  artifacts/vision/resnet18-ms3-layer4-v1/wandb/offline-run-*
```

For a new online run, pass `--wandb-mode online --wandb-entity YOUR_TEAM`.
This local experiment does not fulfill the separate Vertex AI training requirement
and does not update the deployed model. Rebuild the vision image after changing
its copied code; earlier unchanged Docker layers may be reused.

Tests include checks that only the intended parameters change, BatchNorm buffers
stay unchanged, incompatible initialization checkpoints are rejected, and the
existing inference API contract is preserved:

```bash
uv run --project vision --group training python -m unittest discover -s vision/tests -v
```

### MS3 additions: visual grouping and controlled augmentation

The follow-up experiment uses a new visual-group split, fresh ImageNet
initialization, and a predeclared validation macro-F1 selection rule. See the
[experiment plan](vision/reports/ms3-grouped/PLAN.md) and
[grouped-run results](vision/reports/ms3-grouped/RESULTS.md).

The audit identified 148 non-singleton visual components in 1,623 source images.
On the historical retained manifest, 78 inferred components crossed splits.
All eight contact sheets were inspected by the AI assistant, not a veterinarian
or independent human annotator. A 27-image screenshot component is deliberately
grouped by shared UI/source presentation despite spanning different scenes.
The same six exact-pixel label-conflict images are excluded, leaving 1,617 images
in 1,428 groups. The new split has 969 train / 324 validation / 324 test images;
899 images have a different assignment from the historical manifest. Every
retained group stays in one split. Inferred groups do not establish unseen-dog
generalization or guarantee that every near-duplicate has been found.

Use the committed reviewed mapping for exact split reproduction:

```bash
uv run --project vision --frozen --group training python vision/vision.py prepare \
  --data data/vision/raw-v1 --output data/vision/prepared-grouped-v2 \
  --groups vision/reports/ms3-grouped/data-audit/groups.csv \
  --exclude-conflicting-labels --seed 42

uv run --project vision --frozen --group training python vision/run_grouped_experiments.py
```

Existing directories are rejected. Reuse the prepared manifest if it already
exists; choose a new `--output-root` for repeat training. `--run head`, `--run
layer4`, or `--run light` selects one of the three fixed experiments. All start
from ImageNet with head LR `0.001`, seed 42, up to 10 epochs, and patience 3.
The latter two unfreeze layer4 at LR `0.00001`; only `light` uses horizontal flips,
small rotations, and mild brightness changes. Validation/test/serving transforms
are unchanged. Macro-F1 selects the checkpoint; exact ties keep the earlier epoch.
The light run uses four image-loader workers to parallelize full-resolution
augmentation; controls use zero. The initial single-worker light attempt was
interrupted, archived separately, and restarted from ImageNet. Configs record the
worker count as well as the seed; see the plan's execution amendment.

To rerun the automated grouping audit into a fresh directory:

```bash
uv run --project vision --frozen --group audit python vision/audit_groups.py \
  --data data/vision/raw-v1 --output artifacts/vision/group-audit-repeat
```

Review the resulting contact sheets before adopting a regenerated mapping.
`data-audit/review.json` records interpretation of mixed-label and shared-UI
components. The audit checks visual relationships, not clinical label accuracy.
The runner defaults to offline W&B; use `--wandb-mode online --wandb-entity
YOUR_TEAM` for an authenticated online run. Local runs are not Vertex AI jobs.
The historical checkpoint must not initialize training on this new split.

The light augmentation experiment completed on Vertex AI in `new-acp-workspace`:
job `3837577408102268928` succeeded, and [W&B run ssev7a2y](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/ssev7a2y)
is finished. It early-stopped after 8 epochs, selected epoch 5, and achieved
validation macro-F1 0.7743 / test macro-F1 0.7341. Weights, metrics and logs are in
`gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-light-vertex-v2-20261110/`.
The checkpoint/API checks and all 33 vision tests pass. The two interrupted local light
attempts remain excluded from the comparison.

[Execution and reproduction commands, logs, screenshots, and model handoff locations](vision/reports/ms3-grouped/VERTEX.md)
are documented. The original three-run comparison retains the local unaugmented
layer4 validation winner (0.7836). The initial light-augmentation handoff has been
superseded by the supplemental no-augmentation Vertex model described below.
Both layer4 runs use the same ResNet18 architecture, data split and learning rates;
augmentation, hardware (MPS vs CPU) and loader workers differ. These are different
training configurations, not a controlled comparison of local versus cloud quality
or an isolated augmentation ablation.

A supplemental **no-augmentation Vertex run** also completed successfully:
`resnet18-grouped-noaug-vertex-v2`, CustomJob `3793350652386607104`,
[W&B run 9t57na4u](https://forge.coreweave.com/wandb/baymincindy200-harvard-university/pawguide-vision/runs/9t57na4u).
It uses the same cloud configuration as the light run, with augmentation disabled,
and selected epoch 9 after completing 10 epochs. Validation macro-F1 is 0.7836;
test macro-F1 is 0.7148. This fourth experiment was requested after the original
three-run comparison. See the [cloud comparison report](vision/reports/ms3-grouped/CLOUD_COMPARISON.md)
for learning curves, per-class results and limitations. **The final deployment
handoff is `resnet18-grouped-noaug-vertex-v2`**, confirmed by Cindy after this
comparison. It has the higher validation macro-F1 among the two Vertex runs;
the light version's higher observed test macro-F1 is retained in the report.
Cloud Run now serves this model on revision `pawguide-vision-api-00005-nij` (100% traffic).
The deployed API's version/hash and error handling were verified on November 10, 2026.
The [model record](vision/reports/ms3-grouped/vertex/recommended-model.json)
identifies the checkpoint and observed deployment revision. Christina maintains
the deployment configuration and submits her deployment changes separately.

The [three-step Vertex Pipelines workflow](vision/pipelines/README.md) completed
successfully for the final no-augmentation checkpoint: `pawguide-vision-noaug-eval-20261110-v1`,
November 10, 2026 at 06:48:10 PM ET. All three components succeeded, validating 1,617 images,
preprocessing 648 validation/test images, evaluating the fixed checkpoint and
publishing the report. All 648 predictions and probabilities exactly matched its
Vertex training outputs. This covers MS3 Objective 3's automated preprocessing
and evaluation options; it performs no retraining or deployment. The previous
light-model Pipeline `pawguide-vision-eval-20261110-v4` is retained as historical evidence.
The workflow page includes reproduction commands, logs, final state and a graph
screenshot. MS4 adds automated cross-service integration tests and frontend component tests; see [TESTING.md](docs/TESTING.md).

### Retrieve the MS3 model and large artifacts

Git contains the code, small reports, input/output locations and checksums. The
large files are already in the shared GCS bucket:

| Artifact | GCS location |
| --- | --- |
| Final deployment checkpoint: Vertex, no augmentation, Pipeline-evaluated | `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-noaug-vertex-v2-20261110/best.pt` |
| Original three-run validation winner, retained as a local control | `gs://pawguide-dvc-yvonneqiu/vision-ms3/models/resnet18-grouped-layer4-v2/best.pt` |
| Light-augmentation Vertex control | `gs://pawguide-dvc-yvonneqiu/vision-ms3/runs/resnet18-grouped-light-vertex-v2-20261110/best.pt` |
| Frozen training images and split manifest | `gs://pawguide-dvc-yvonneqiu/vision-ms3/datasets/grouped-v2/dfml-grouped-v2.tar` |
| Pipeline's preprocessed evaluation tensors | `gs://pawguide-dvc-yvonneqiu/vision-ms3/pipelines/runs/pawguide-vision-noaug-eval-20261110-v1/preprocessing/evaluation-tensors.pt` |

The recommended MS3 model package is tracked by
[`artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc`](artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc).
It contains the checkpoint, configuration, provenance, logs and evaluation files;
W&B caches are excluded by `.dvcignore`. The local control remains available through
[`artifacts/vision/resnet18-grouped-layer4-v2.dvc`](artifacts/vision/resnet18-grouped-layer4-v2.dvc).
The head-only experimental control is also retained through
[`artifacts/vision/resnet18-grouped-head-v2.dvc`](artifacts/vision/resnet18-grouped-head-v2.dvc).
It is for reproducing the comparison. The light-augmentation cloud control is tracked by
[`artifacts/vision/resnet18-grouped-light-vertex-v2.dvc`](artifacts/vision/resnet18-grouped-light-vertex-v2.dvc).
All four packages are stored in the
existing `pawguide-storage` DVC remote at `gs://pawguide-dvc-yvonneqiu/dvc_store`.
DVC manages versions/checksums while GCS stores the actual file contents.
The training bundle and evaluation tensors remain referenced directly by GCS
URI/checksum. The MS2 DVC pointer is unchanged.
Do not commit `.pt` files, the data bundle or evaluation tensors to Git.
Inference requires only the chosen checkpoint and serving code, not the training
bundle or evaluation tensors.

To restore the head-only control from the repository root:

```bash
uvx --from 'dvc[gs]' dvc pull artifacts/vision/resnet18-grouped-head-v2.dvc -r pawguide-storage
```

Its checkpoint SHA-256 is
`1da912b69f66b242dcf9312071715b7014e65ada044f92a0b6164ccde177d6fc`.
The [head-only restore verification](vision/reports/ms3-grouped/vertex/dvc-head-verification.json)
records the fresh-cache download and file checksums.

To download and verify the recommended checkpoint, run from the repository root
using Application Default Credentials for a Google account with read access to
the shared bucket (`gcloud auth application-default login` if not configured):

```bash
uvx --from 'dvc[gs]' dvc pull \
  artifacts/vision/resnet18-grouped-noaug-vertex-v2.dvc -r pawguide-storage

python3 - <<'PYMODEL'
import hashlib
from pathlib import Path
path = Path('artifacts/vision/resnet18-grouped-noaug-vertex-v2/best.pt')
expected = '88a4fab1ee22fa1dc24c68bf416e898534d3273b34495c22a5b6a3fc1adf5f82'
assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'Checkpoint mismatch'
print('MS3 checkpoint verified')
PYMODEL
```

Downloading does not change the running service. Set `VISION_CHECKPOINT` to the
checkpoint's path inside the deployment and preserve the recorded version/hash
when rebuilding the service. The deployed image now contains the final checkpoint.
The MS4 Compose configuration now mounts the selected no-augmentation checkpoint.

Christina should package `artifacts/vision/resnet18-grouped-noaug-vertex-v2/best.pt`
for subsequent deployments and verify the returned model version/hash. The current
container loads `/app/checkpoint/best.pt`; replacing a checkpoint baked into an image
requires rebuilding and redeploying that image. Christina submits any changes to
her Dockerfile or deployment scripts. Yvonne
uses the deployed URL and caller permissions to verify backend image forwarding,
check-in/history storage and display, and failure handling. Yvonne only needs the
local model package for local debugging; normal backend calls do not load PyTorch
or access W&B. Both use the recorded metrics/limitations for the presentation.

### Restore and run inference

The current Compose configuration uses `resnet18-grouped-noaug-vertex-v2`.
Restore and verify the selected checkpoint as described above, then run:

```bash
docker compose up -d --build vision-api
curl --fail http://localhost:8003/health
```

Compose selects `resnet18` mode and mounts the checkpoint read-only from
`artifacts/vision/resnet18-grouped-noaug-vertex-v2/best.pt`. Health should report
`model_mode: resnet18` and `model_ready: true`. Missing or incompatible weights
fail startup; there is no silent placeholder fallback.

Try predictions at http://localhost:8003/docs, or use:

```bash
curl -F "file=@/absolute/path/to/image.jpg" http://localhost:8003/predict
```

`POST /predict` accepts JPEG, PNG and WebP (up to 10 MiB and 24 million pixels,
minimum 8 × 8). It returns the predicted class, four probabilities, and model,
manifest and input hashes. Invalid formats or dimensions return 422; files
exceeding the byte limit return 413. Vision performs inference only.

For development without Docker, from the repository root:

```bash
uv sync --project vision --locked
VISION_MODE=resnet18 \
VISION_CHECKPOINT="$PWD/artifacts/vision/resnet18-grouped-noaug-vertex-v2/best.pt" \
uv run --project vision --locked uvicorn main:app --app-dir vision --host 127.0.0.1 --port 8003
```

Direct Python startup without `VISION_MODE` uses explicit placeholder mode.
`VISION_DEVICE` defaults to `cpu` for serving. The historical MS2 checkpoint
remains available through `artifacts/vision/resnet18-v1.dvc` and its recorded
report at `vision/reports/resnet18-v1/`.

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

## Milestone 3: Cloud Deployment and API Testing

### Cloud architecture

PawGuide uses a microservice architecture deployed on Google Cloud Platform:

- **Backend:** FastAPI deployed to Cloud Run (`pawguide-backend`). Handles veterinary questions, puppy health records, image uploads, and service orchestration.
- **RAG API:** FastAPI deployed to private Cloud Run (`pawguide-rag-api`). Generates embeddings and retrieves veterinary reference passages from ChromaDB.
- **ChromaDB:** Hosted on a Google Compute Engine VM (`pawguide-chromadb`) using persistent disk storage and private VPC networking.
- **Vision API:** FastAPI deployed to private Cloud Run (`pawguide-vision-api`). Performs image classification using the selected ResNet-18 checkpoint.
- **Vertex AI:** Used for Vision model training and Gemini-based RAG evaluation and answer generation.

The backend authenticates to private Cloud Run services using Google-issued identity tokens. The RAG API connects to ChromaDB over the VPC.

### Reproducing Cloud Run deployments

PawGuide provides deployment scripts for its three FastAPI services. Run the scripts from the repository root with authenticated Google Cloud CLI access and the required project permissions.

| Service | Deployment command | Cloud Run port |
| --- | --- | --- |
| Backend | `bash scripts/deploy-backend.sh` | 8000 |
| RAG API | `bash scripts/deploy-rag.sh` | 8001 |
| Vision API | `bash scripts/deploy-vision.sh` | 8003 |

The Backend deployment configures the RAG and Vision API URLs, service-to-service authentication, and Gemini through Vertex AI.

The RAG API deployment configures Direct VPC egress through the `default` network and subnet to reach ChromaDB at the private IP `10.142.0.2:8000`.

The Vision deployment restores the final DVC-tracked checkpoint, packages the model into the inference image, and configures ResNet-18 serving.

**Infrastructure prerequisites:** These scripts assume that the Google Cloud project, service account permissions, IAM invoker bindings, VPC network, firewall rules, and ChromaDB Compute Engine VM already exist. They deploy application services but do not provision all infrastructure from scratch.

The scripts are documented deployment procedures; clean-environment deployment reproducibility has not yet been independently verified.

### Final Vision model

The deployed MS3 model is `resnet18-grouped-noaug-vertex-v2`, trained on Vertex AI and tracked through DVC.

To reproduce the Vision API deployment from the repository root:

```bash
bash scripts/deploy-vision.sh
```

The script retrieves the checkpoint through DVC, packages it in a temporary Docker build context, and deploys it to Cloud Run.

### Automated API testing

Backend tests:

```bash
cd backend
uv run python -m pytest -v tests/
```

Vision tests:

```bash
cd vision
uv run python -m pytest -v tests/
```

Verified MS3 test results:

- Backend: 13 tests passed.
- Vision: 33 tests passed.
- Total: 46 tests passed.

Tests cover health-record operations, API validation, image uploads, mocked RAG/Vision interactions, preprocessing, ResNet training and inference, and pipeline integrity.

### Deployed API smoke tests

The MS3 backend and model services are deployed to Google Cloud Run in `us-east1`. The Vision and RAG services are private and are accessed by the backend using Google-issued identity tokens.

Check backend availability:

```bash
BACKEND_URL="https://pawguide-backend-214105608631.us-east1.run.app"
curl -fS "$BACKEND_URL/health"
```

Test image classification using the final Vertex AI-trained ResNet-18 model:

```bash
curl -sS -X POST "$BACKEND_URL/vision/predict" \
  -F "file=@/absolute/path/to/test-image.webp" \
  | python3 -m json.tool
```

A successful response includes `status: success`, `model_mode: resnet18`, `model_version: resnet18-grouped-noaug-vertex-v2`, and class probabilities.

Test RAG and Gemini question answering while the ChromaDB VM is running:

```bash
curl -sS -X POST "$BACKEND_URL/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"How can I house-train my new puppy?","top_k":5}' \
  | python3 -m json.tool
```

The response includes retrieved evidence, an answer or safe fallback, and retrieval evaluation information. Faithfulness evaluation is included when an answer is generated.

The backend also supports creating puppy health records, attaching classified images, and retrieving health history. These workflows were tested on Cloud Run in MS3, when instance-local storage was not durable. MS4 replaces that storage with Cloud SQL and GCS.

### Cloud Run Vision monitoring

Structured prediction events can be inspected with:

```bash
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="pawguide-vision-api" AND jsonPayload.event="vision_prediction"' \
  --project=new-acp-workspace \
  --limit=10 \
  --format="table(timestamp,jsonPayload.model_version,jsonPayload.inference_ms,jsonPayload.predicted_label,jsonPayload.status)"
```

The final model's deployed inference and logging were verified on revision `pawguide-vision-api-00005-nij`.

### Monitoring

The Vision API writes structured prediction events to Google Cloud Logging. Each event includes model version, prediction status, predicted class, and inference latency.

MS4 extends RAG quality logging and Cloud Monitoring as described below.

### Known limitations

In MS3, the backend stored SQLite records and photographs on Cloud Run's ephemeral filesystem. MS4 addresses this limitation with managed relational and object storage (see below).


## Milestone 4: Application Integration, Testing and Monitoring

### Persistent storage (MS4)

The same backend code supports local and cloud environments without changing API contracts.

| Resource | Local Docker Compose | Cloud Run |
| --- | --- | --- |
| Structured records and image metadata | SQLite (`/app/runtime/pawguide.db`) | Cloud SQL PostgreSQL (`pawguide-db`, database `pawguide`) |
| Original uploaded images | `/app/runtime/images/` | Private GCS bucket `new-acp-workspace-pawguide-uploads`, prefix `images/` |
| Persistence boundary | Named `backend_data` volume | External managed database and object storage |
| Configuration | `DATABASE_BACKEND=sqlite`, `IMAGE_STORAGE_BACKEND=local` (defaults) | `DATABASE_BACKEND=postgresql`, `IMAGE_STORAGE_BACKEND=gcs` |

`backend/database.py` manages schema initialization, transactions and parameterized SQL across SQLite and PostgreSQL. The cloud implementation uses SQLAlchemy, pg8000 and the Cloud SQL Python Connector with connection pooling. `backend/storage.py` manages image writes, reads and deletion in the local filesystem or GCS. The backend stores one image per check-in, with a generated filename and SHA-256 digest; Vision performs inference but does not own persistent records. GCS for user uploads is separate from the DVC artifact remote.

#### Cloud deployment prerequisites

The updated `scripts/deploy-backend.sh` assumes the following existing resources in `new-acp-workspace` (`us-east1`):

- PostgreSQL 16 instance `pawguide-db`, connection name `new-acp-workspace:us-east1:pawguide-db`, database `pawguide`, user `pawguide_app`.
- Private upload bucket `new-acp-workspace-pawguide-uploads` with uniform bucket-level access and public access prevention.
- Secret Manager secret `pawguide-db-password` (enabled version 1), injected as `DB_PASSWORD`; never commit the password.
- Runtime service account `214105608631-compute@developer.gserviceaccount.com` with Cloud SQL Client, Storage Object User on the upload bucket, and Secret Manager Secret Accessor on the password secret, in addition to existing service invocation and Vertex AI permissions.

The Cloud SQL Python Connector uses the instance's public-IP connection path with authenticated connectivity. The script sets `INSTANCE_CONNECTION_NAME`, `DB_NAME`, `DB_USER`, `UPLOAD_BUCKET` and storage backend selectors. It does not provision these resources. `backend/.gcloudignore` excludes local environments, runtime data, coverage output and credentials from source uploads.

```bash
bash scripts/deploy-backend.sh
```

Coordinate deployments with the team because the service is shared. Do not expose the upload bucket publicly. The prototype lacks application-level authentication; use synthetic records and non-sensitive images only.

#### Verified persistence

On November 30, 2026 (ET), a synthetic check-in and a WebP image were saved using cloud revision `pawguide-backend-00010-w9x`. An independent PostgreSQL query confirmed the record; the GCS object listing confirmed the 186,696-byte image. After creating revision `pawguide-backend-00011-jzh` and routing 100% of traffic to it, the original history JSON was unchanged and the image bytes and SHA-256 were identical. The same experiment passed locally using SQLite and the `backend_data` volume after `docker compose up -d --no-deps --force-recreate backend`. Both environments used the same ResNet18 checkpoint and predicted `SoftPoop` for the test image. This validates storage and inference integration, not clinical accuracy or production load capacity.

See [DESIGN.md](docs/DESIGN.md) for updated architecture diagrams and [TESTING.md](docs/TESTING.md) for validation details. The storage implementation was pushed in commit `fdce60b` on `milestone4`.

### Current RAG workflow

The backend `/ask` endpoint orchestrates the online workflow:

1. Retrieve top-k veterinary passages through the RAG API.
2. Evaluate evidence sufficiency and passage relevance using Gemini.
3. If evidence is insufficient, conditionally retry retrieval once with a larger top-k (up to 20).
4. Generate a cited answer using relevant evidence when sufficient.
5. Evaluate faithfulness against the supporting passages; return a safe fallback when evidence or answer support is inadequate.

The retrieval and faithfulness checks reduce unsupported responses but do not
establish clinical correctness. The existing local stack contained 8,123
ChromaDB records when inspected during MS4; this is an observed working-collection
count, not a verified count for every DVC snapshot or cloud deployment.

### Automated testing and CI

| Component | Local tests passed | Local coverage |
| --- | ---: | ---: |
| Backend | 157 | 90.57% |
| RAG API | 51 | 100% |
| Vision | 78 | 54.59% |
| Frontend | 29 | 81.12% |
| Total component tests | 315 | Not aggregated |

All four components exceed the 50% coverage gate. Vision serving-only coverage
is 100%, distinct from overall Vision coverage. The local system integration
suite recorded 11 passed and 1 skipped by default, and 12 passed with live Gemini
enabled. The updated backend result and unchanged historical results for the other components sum to 315 component tests; adding the earlier 12-case live integration run gives 327 passes across separate recorded runs, not a single post-storage integration run. The earlier backend report recorded 126 tests and 94.66% coverage before the storage changes; the expanded code and 31 new tests were measured separately.

Five GitHub Actions workflows have previously recorded successful runs on `milestone4` (before storage commit `fdce60b`; its CI status has not been verified here): Backend,
RAG API, Vision, Frontend and System Integration. Component workflows perform
linting, tests, coverage checks, report uploads and Docker builds. The system
workflow uses an isolated Compose stack and test fixtures without private GCP
credentials; live Gemini is opt-in outside CI. Synthetic fixtures validate
integration contracts, not production model accuracy. Frontend tests use
Streamlit AppTest rather than full browser automation. MS4 CI ran tests and builds. The MS5 workflow now deploys successful main-branch updates to GKE.

See [TESTING.md](docs/TESTING.md) for reproduction commands, test boundaries and
coverage details, and [CI evidence](evidence/MS4_CI_all_workflows_success.png).

### Structured logging and monitoring

The backend emits a terminal `rag_quality` structured event for each `/ask`
execution, recording evidence sufficiency, retry status, faithfulness, fallback,
outcome, HTTP status and latency. The event excludes raw questions and answers.
RAG retrieval and Vision prediction events provide service-level diagnostics.
Cloud Run collects service stdout and request logs automatically.

The earlier MS4 backend revision `pawguide-backend-00009-ccm` was deployed and verified
with health and live question-answering requests. Thirteen log-based counters
and a Cloud Monitoring dashboard track evidence insufficiency, retry recovery,
faithfulness failures, fallbacks and service outcomes. Six deliberately selected
monitoring queries exercised normal and out-of-domain cases; these are smoke-test
observations, not representative production quality estimates.

- [Dashboard configuration](monitoring/dashboard.json)
- [Dashboard evidence, part 1](evidence/MS4_rag_monitoring_dashboard1.png)
- [Dashboard evidence, part 2](evidence/MS4_rag_monitoring_dashboard2.png)
- [Log-based metrics](evidence/MS4_rag_quality_metrics.png)
- [Structured Cloud Logging evidence](evidence/MS4_rag_quality_cloud_logging.png)

### Operational runbook

Run commands from the repository root.

```bash
# Inspect local service status and logs
docker compose ps
docker compose logs --tail=100 backend rag-api vision-api chromadb

# Inspect deployed service status
gcloud run services list --project=new-acp-workspace --region=us-east1

# Inspect recent backend quality events
gcloud logging read \
  'resource.type="cloud_run_revision" AND resource.labels.service_name="pawguide-backend" AND jsonPayload.event="rag_quality"' \
  --project=new-acp-workspace --limit=20 --format=json
```

For local startup failures, verify the DVC artifacts, credential mount, `.env`,
container health and available disk space. For retrieval failures, inspect the
RAG API and ChromaDB logs and confirm the expected collection exists. For Gemini
errors, verify Vertex AI permissions and model configuration. For Vision startup
failures, verify the selected checkpoint and its checksum. Preserve local
volumes and the working ChromaDB database when troubleshooting.

Authorized project operators can reproduce the monitoring configuration using:

```bash
bash scripts/setup-monitoring.sh
bash scripts/setup-dashboard.sh
```

These commands modify cloud monitoring resources; they are not required for local
startup or CI. The dashboard creation was verified; its update path has not been
independently exercised. Deployment procedures are documented in the MS3 section.

### Remaining limitations

- Cloud SQL and GCS persistence is verified across revision replacement; historical instance-local SQLite data is not migrated automatically. Database and object storage writes are not a single atomic transaction. Cloud SQL incurs ongoing provisioned-resource charges.
- The prototype has no user authentication layer or clinical validation.
- Live Gemini requires authorized credentials and may incur usage charges; it is not part of the credential-free CI run.
- Monitoring is dashboard-based; automated alert policies are not configured.
- Independent fresh-clone startup and full infrastructure recreation remain unverified.

See [DESIGN.md](docs/DESIGN.md) for architecture, data flows, API contracts and design limitations.

## Milestone 5: Kubernetes Deployment and CI/CD

### Kubernetes architecture

The MS5 application runs on Google Kubernetes Engine (GKE).

| Resource | Configuration |
| --- | --- |
| GCP project | `new-acp-workspace` |
| Region | `us-east1` |
| GKE cluster | `pawguide-cluster` |
| Kubernetes namespace | `pawguide` |
| Container registry | Artifact Registry |
| Public frontend | http://35.243.191.18 |
| Structured storage | Cloud SQL PostgreSQL |
| Image storage | Google Cloud Storage |
| Veterinary retrieval | ChromaDB |

The frontend is exposed through a Kubernetes LoadBalancer Service. The backend, RAG API, and Vision API communicate through internal Kubernetes Services.

Kubernetes manifests are maintained in `k8s/`:

| Manifest | Responsibility |
| --- | --- |
| `namespace.yaml` | Application namespace |
| `frontend.yaml` | Streamlit Deployment and Service |
| `backend.yaml` | FastAPI Deployment and Service |
| `rag-api.yaml` | Retrieval API Deployment and Service |
| `vision-api.yaml` | Vision inference Deployment and Service |
| `frontend-public.yaml` | Public LoadBalancer Service |
| `configmap.yaml` | Shared application configuration |
| `service-account.yaml` | Runtime service identity |
| `github-deploy-rbac.yaml` | Deployment permissions for GitHub Actions |

### Continuous integration and deployment

GitHub Actions provides automated testing and deployment through the following workflows:

- `backend-ci.yml`
- `rag-api-ci.yml`
- `vision-ci.yml`
- `frontend-ci.yml`
- `integration-ci.yml`
- `deploy-gke.yml`

Component workflows perform linting, automated tests, coverage checks, and Docker image builds. System integration tests run on pull requests using an isolated Docker Compose environment.

The deployment workflow performs the following stages:

1. Run all four component test workflows.
2. Run system integration tests.
3. Identify the approved Vision checkpoint using the training input fingerprint.
4. Retrain the Vision model on Vertex AI when an approved checkpoint is unavailable.
5. Validate the candidate against the macro-F1 threshold of 0.75 and verify model artifacts.
6. Build and push four production images to Artifact Registry using the approved checkpoint for Vision.
7. Tag production images with the Git commit SHA.
8. Update Kubernetes Deployments and wait for successful rollouts.
9. Verify deployed images, public frontend health and approved Vision model identity.

GitHub Actions authenticates to Google Cloud through Workload Identity Federation rather than a stored service-account key. Kubernetes RBAC restricts the deployment identity to the permissions required for deployment and verification.

Application changes merged into `main` trigger automated deployment. Documentation-only and evidence-only changes are excluded from automatic deployment. Manual deployment is also available through `workflow_dispatch` on `main`.

The workflow updates container images in existing Kubernetes Deployments. Infrastructure provisioning and changes to Kubernetes configuration manifests remain separate administrative operations.

### Verified automated deployment

On December 11, 2026, the complete automated deployment workflow succeeded for commit `e1e8b6d`. All four component test jobs, system integration tests, production image builds, and Kubernetes deployment completed successfully.

All four Kubernetes Deployments subsequently reported ready replicas and used images tagged with the same commit SHA.

Supporting evidence:

- [Pull request checks](evidence/ms5/MS5_PR_checks_success.png)
- [Successful CI/CD workflow](evidence/ms5/MS5_CD_workflow_success.png)
- [Images before deployment](evidence/ms5/MS5_pre_CD_images.txt)
- [Images after deployment](evidence/ms5/MS5_post_CD_images.txt)

### Persistent storage and manual scaling

Cloud SQL and GCS provide persistence independently of application Pods. MS5 validation confirmed that saved records and uploaded images remained accessible after Pod replacement.

Manual scaling increased the backend Deployment from one replica to three replicas and subsequently returned it to one replica. Kubernetes Services provide stable service discovery across replica changes.

Supporting evidence:

- [Pods before replacement](evidence/ms5/pods-before-restart.txt)
- [Pods after replacement](evidence/ms5/pods-after-restart.txt)
- [Records before replacement](evidence/ms5/record-before-restart.json)
- [Records after replacement](evidence/ms5/record-after-restart.json)
- [Image persistence checksum](evidence/ms5/image-persistence-sha256.txt)
- [Scaling before](evidence/ms5/scaling-before.txt)
- [Scaling up](evidence/ms5/scaling-up.txt)
- [Scaling down](evidence/ms5/scaling-down.txt)
- [Persistence during scaling](evidence/ms5/scaling-persistence-test.txt)

### GKE logging and monitoring

The existing RAG observability infrastructure was migrated from Cloud Run to GKE. GKE system and workload logging are enabled, and structured `rag_quality` events are collected by Google Cloud Logging.

All 13 log-based metrics were updated to support both Cloud Run and GKE, while the eight Cloud Monitoring dashboard charts were updated to monitor GKE backend traffic specifically.

The monitoring setup scripts support repeatable configuration updates, including dynamic retrieval of the dashboard etag to prevent conflicting updates.

Production verification confirmed structured logging, successful RAG responses, retrieval retries, safe fallbacks, deterministic record summaries, and live dashboard data.

To reproduce the monitoring configuration:

```bash
bash scripts/setup-monitoring.sh
bash scripts/setup-dashboard.sh
```

Supporting evidence:

- [GKE logging configuration](evidence/ms5/gke-logging-config.txt)
- [Structured production logs](evidence/ms5/gke-rag-quality-cloud-logging.json)
- [Log-based metrics](evidence/ms5/gke-monitoring-metrics.json)
- [Dashboard configuration](evidence/ms5/gke-monitoring-dashboard.json)
- [Monitoring dashboard — Part 1](evidence/ms5/gke-monitoring-dashboard1.png)
- [Monitoring dashboard — Part 2](evidence/ms5/gke-monitoring-dashboard2.png)

### Kubernetes operational runbook

Authorized project operators can connect to the existing cluster:

```bash
gcloud container clusters get-credentials pawguide-cluster \
  --region=us-east1 \
  --project=new-acp-workspace
```

Inspect application status:

```bash
kubectl get deployments -n pawguide
kubectl get pods -n pawguide
kubectl get services -n pawguide
```

Inspect application logs:

```bash
kubectl logs deployment/backend -n pawguide --tail=100
kubectl logs deployment/rag-api -n pawguide --tail=100
kubectl logs deployment/vision-api -n pawguide --tail=100
kubectl logs deployment/frontend -n pawguide --tail=100
```

Check public frontend availability:

```bash
curl --fail http://35.243.191.18/_stcore/health
```

Inspect deployed image versions:

```bash
kubectl get deployments -n pawguide \
  -o custom-columns='NAME:.metadata.name,READY:.status.readyReplicas,IMAGE:.spec.template.spec.containers[*].image'
```

Reproduce manual scaling when coordinated with the team:

```bash
kubectl scale deployment/backend --replicas=3 -n pawguide
kubectl rollout status deployment/backend -n pawguide
kubectl get pods -n pawguide -l app=backend

kubectl scale deployment/backend --replicas=1 -n pawguide
kubectl rollout status deployment/backend -n pawguide
```

The cluster, database, storage buckets, service identities, and secrets must already exist. The application manifests do not independently provision the complete Google Cloud infrastructure.

### Current limitations

- The public prototype uses HTTP and identifies records by puppy ID. Anyone with a personal journal’s ID can reopen it, view, add or delete its check-ins, or replace its avatar. Mochi’s public sample is read-only. Use synthetic demo data.
- Veterinary answers and Vision classifications are not clinically validated.
- LLM-based relevance and faithfulness checks reduce unsupported answers but do not guarantee medical correctness.
- Deterministic health comparisons describe recorded observations rather than continuous symptom duration or clinical progression.
- Automated integration tests use controlled fixtures; live Gemini testing requires authorized credentials.
- Manual scaling has been demonstrated, but production-scale load testing has not been established.
- Automated deployment does not currently provide automatic rollback.
- Full infrastructure recreation from a new Google Cloud project has not been independently verified.