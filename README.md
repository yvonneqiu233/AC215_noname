# PawGuide

## RAG pipeline (MS2)

The RAG component builds a searchable veterinary knowledge base from puppy-care PDF documents. It separates offline indexing from online retrieval using two Docker services.

The indexing pipeline (`rag/`) runs four sequential steps:

1. **Ingestion:** `ingest.py` extracts and cleans PDF text using PyMuPDF, preserving source filenames and page numbers.
2. **Semantic chunking:** `chunk.py` groups sentences based on adjacent-sentence embedding similarity and chunk-size constraints.
3. **Embedding:** `embed.py` generates 384-dimensional vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Vector storage:** `load.py` uploads embeddings and metadata into the `veterinary_knowledge_semantic` ChromaDB collection using cosine distance.

The pipeline is orchestrated by `run_pipeline.py`. The separate FastAPI retrieval service (`rag-api/`) exposes `POST /retrieve`, which embeds user queries using the same model and returns the top-k matching passages with source PDF, page number, and cosine distance. The backend connects this service to the Streamlit interface.

From the repository root, after restoring the DVC-tracked PDFs:

```bash
docker compose up -d chromadb
docker compose --profile indexing run --rm --build rag-pipeline
docker compose up -d --build
```

The Streamlit interface is available at `http://localhost:8501`, and the RAG API documentation and interactive retrieval testing are available at `http://localhost:8001/docs`.

## RAG data versioning

RAG uses Git, DVC, and Google Cloud Storage (GCS) to track the original documents, intermediate processing outputs, and a restorable ChromaDB snapshot.

| Stage | Versioned content | Storage |
| --- | --- | --- |
| Raw documents | `data/raw/`: original puppy-care PDF documents | DVC pointer `data/raw.dvc` |
| Cleaned documents | `data/processed/documents.json`: extracted and normalized PDF text with source and page metadata | DVC pointer `data/processed.dvc` |
| Semantic chunks | `data/processed/semantic_chunks.json`: sentence-based semantic chunks and source metadata | DVC pointer `data/processed.dvc` |
| Embeddings | `data/processed/embeddings.npy` and `embedding_metadata.json`: document vectors and associated metadata | DVC pointer `data/processed.dvc` |
| ChromaDB snapshot | `data/chroma_snapshot/`: persisted vector database files for restoration without re-indexing | DVC pointer `data/chroma_snapshot.dvc` |

The shared DVC remote is `pawguide-storage`, located at `gs://pawguide-dvc-yvonneqiu/dvc_store`. Git stores the `.dvc` metadata files containing content hashes, while GCS stores the corresponding data artifacts. Git history and DVC together allow previous data states to be recovered.

The live ChromaDB database is persisted separately under `data/chroma_server/`. Its snapshot is tracked by DVC and can be restored without repeating PDF extraction, chunking, and embedding.

To restore the versioned data:

```bash
uvx --from 'dvc[gs]' dvc pull -r pawguide-storage
```

To update the processed RAG artifacts after re-indexing:

```bash
uvx --from 'dvc[gs]' dvc add data/processed
uvx --from 'dvc[gs]' dvc push -r pawguide-storage
```

To update the ChromaDB snapshot, stop the database and its dependent services before copying the persistent database:

```bash
docker compose stop frontend backend rag-api chromadb
mkdir -p data/chroma_snapshot
rsync -a --delete data/chroma_server/ data/chroma_snapshot/

uvx --from 'dvc[gs]' dvc add data/chroma_snapshot
uvx --from 'dvc[gs]' dvc push -r pawguide-storage
```

Updated `.dvc` pointers are committed to Git alongside the corresponding pipeline changes. Restoring a matching Git revision and pulling its DVC artifacts recovers the associated raw documents, processed data, and saved vector database snapshot.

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
