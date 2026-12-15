# PawGuide — Application Design Document

**AC215 | Updated for Milestone 5, December 2026**

## 1. Application overview

PawGuide is a prototype dog digestive-health tracking application. It combines longitudinal puppy observations, stool-image classification and an evidence-grounded veterinary question-answering assistant. Its purpose is to help owners organize observations and access educational information, not to diagnose disease or replace veterinary care.

The application separates the user interface, record management, image inference and knowledge retrieval into independently built services. Offline data preparation and model training are separated from online serving.

## 2. User interface and user flows

On a first visit, **Explore Mochi’s journal** opens the shared sample. Visitors can read its check-ins, expand a stool photo, review daily weight trends and use **Ask PawGuide**. **Add my puppy** opens a personal journal with an automatically generated ID. A returning visitor resumes the last selected journal in the same browser.

```mermaid
flowchart TD
    U["Open PawGuide"] --> S{"Saved selection in this browser?"}
    S -->|Yes| J["Open selected journal"]
    S -->|No| W["Welcome"]
    W --> M["Explore Mochi’s journal"]
    W --> P["Add my puppy"]
    P --> N["Enter name to create or reopen journal"]
    M --> J
    N --> J
    J --> R["Browse dated records and photos"]
    J --> A["Ask PawGuide using selected records"]
    J -->|Personal journal only| E["Add or delete check-ins or change avatar"]
```

**Your journals** switches between saved personal profiles. **Puppy profile** shows the journal ID and lets the owner replace the avatar. After clearing site data or switching browsers, a visitor can reopen the original records by supplying the existing ID and a display name.

The four MS2 mockups below document the original interface. The current UI groups these workflows under **Journal** and **Ask PawGuide**.

| MS2 tab | Purpose | Historical mockup |
|---|---|---|
| Daily Check-in | Enter observations and optionally attach a stool photograph | [Tab 1](../evidence/wireframe%3Amockup/PawGuideMS2_tab1.pdf) |
| Health Overview | Review longitudinal observations and trends | [Tab 2](../evidence/wireframe%3Amockup/PawGuideMS2_tab2.pdf) |
| Health History | Review saved observations, images and classifications | [Tab 3](../evidence/wireframe%3Amockup/PawGuideMS2_tab3.pdf) |
| PawGuide Assistant | Ask veterinary questions and review answers and supporting passages | [Tab 4](../evidence/wireframe%3Amockup/PawGuideMS2_tab4.pdf) |

## 3. Solution architecture

```mermaid
flowchart TD
    U["Visitor’s browser"] --> UI["Streamlit frontend"]
    U --> LS[("Browser localStorage: journal IDs, names and selection")]
    UI --> B[FastAPI backend]
    B --> DB[database.py]
    B --> FS[storage.py]
    DB --> DL[(Local SQLite)]
    DB --> DC[(Cloud SQL PostgreSQL)]
    FS --> FL[(Local image files)]
    FS --> FC[(Cloud Storage images)]
    B --> R[RAG API]
    B --> V[Vision API]
    B --> G[Gemini on Vertex AI]
    R --> C[(ChromaDB veterinary collection)]
    V --> M[ResNet18 checkpoint]
```

The journal picker generates new IDs from 16 random bytes and stores each ID, its display name and the active selection in browser localStorage. Creating a profile requires no backend registration. Saving the first check-in writes a record through FastAPI. Avatars use the backend image store.

The backend owns records and coordinates model services. The RAG API performs vector retrieval but does not generate answers. The Vision API performs image inference but does not persist user photographs. Gemini performs evidence assessment, answer generation and faithfulness assessment through backend modules. The frontend communicates with the backend rather than directly accessing model services or storage.

## 4. Technical architecture

### 4.1 Local deployment

```mermaid
flowchart LR
    U[Browser] -->|localhost 8501| F
    subgraph Compose[Docker Compose network]
        F[frontend:8501] -->|HTTP| B[backend:8000]
        B --> R[rag-api:8001]
        B --> V[vision-api:8003]
        R --> C[chromadb:8000]
        B --> BV[(backend_data volume)]
        S[Read-only DVC snapshot] --> INIT[chroma-init]
        INIT --> W[(Working Chroma directory)]
        C --> W
        K[Read-only trained checkpoint] --> V
        A[Read-only credential mount] --> B
    end
    B --> G[Vertex AI Gemini]
```

| Service | Host port | Container port | Responsibility |
|---|---:|---:|---|
| frontend | 8501 | 8501 | Streamlit UI |
| backend | 8000 | 8000 | Record management and orchestration |
| rag-api | 8001 | 8001 | Query embedding and retrieval |
| chromadb | 8002 | 8000 | Persistent vector index |
| vision-api | 8003 | 8003 | Image inference |
| chroma-init | — | — | One-shot snapshot restoration |

Published ports bind to `127.0.0.1`. Internal requests use Compose service names. `chroma-init` copies `data/chroma_snapshot` into `data/chroma_server` only when the working database does not exist. A missing snapshot causes initialization to fail. The backend waits for the RAG and Vision health checks, and the frontend waits for backend health. The RAG health check uses `/openapi.json`; the RAG `/health` endpoint does not continuously probe ChromaDB.

After restoring required DVC artifacts and configuring the GCP project and credentials, the normal startup command is `docker compose up -d`. Offline `indexing` and `vision-data` profiles are excluded from ordinary startup. The local Vision service runs on CPU using `artifacts/vision/resnet18-grouped-noaug-vertex-v2/best.pt`. The backend uses a named volume for `/app/runtime`; deleting that volume deletes saved local records and photographs.

### 4.2 Historical Cloud Run deployment (MS3–MS4)

```mermaid
flowchart TD
    F[Client] --> B[Cloud Run: pawguide-backend]
    subgraph GCP[Google Cloud: new-acp-workspace]
        B -->|Identity token| R[Cloud Run: pawguide-rag-api]
        B -->|Identity token| V[Cloud Run: pawguide-vision-api]
        B -->|Runtime service account| G[Vertex AI Gemini]
        R --> C[(ChromaDB service)]
        B -->|Cloud SQL Python Connector| DB[(Cloud SQL PostgreSQL)]
        B -->|Runtime service account| S[(Private GCS upload bucket)]
        SM[Secret Manager] -->|DB_PASSWORD| B
        B --> L[Cloud Logging]
        R --> L
        V --> L
        L --> M[Log-based metrics]
        M --> D[Cloud Monitoring dashboard]
    end
```

The three API services are deployed in `us-east1`. The backend deployment script configures the runtime service account, private service URLs, `RAG_AUTH_ENABLED=true`, `VISION_AUTH_ENABLED=true`, `GCP_LOCATION=global` and `GEMINI_MODEL=gemini-3.5-flash-lite`. The backend obtains audience-specific identity tokens for calls to the private model APIs and uses Google credentials for Vertex AI. Local Compose instead mounts a credential file outside the repository. Credentials must not be committed.

The diagram represents the deployed API architecture, not a claim that the Streamlit frontend is deployed on Cloud Run. The exact cloud ChromaDB host and networking configuration are not specified in the supplied deployment script. The MS4 backend uses Cloud SQL PostgreSQL for records and metadata and a private GCS bucket for original images. These stores are independent of Cloud Run revisions and shared by backend instances. `database.py` and `storage.py` select the implementation using environment variables. Cloud SQL uses the Python Connector, SQLAlchemy and pg8000; the runtime identity accesses GCS and Secret Manager. The local defaults remain SQLite and filesystem storage. The cloud instance, bucket and password secret are provisioned separately from deployment.

### 4.3 Kubernetes production deployment (MS5)

```mermaid
flowchart TD
    U[User browser] --> LB[Public LoadBalancer Service]

    subgraph GKE[GKE: pawguide-cluster]
        LB --> F[Streamlit frontend]
        F --> B[FastAPI backend]
        B --> R[RAG API]
        B --> V[Vision API]
        CM[ConfigMap] --> B
        KS[Kubernetes Secret] --> B
        SA[Runtime service identity] --> B
    end

    R --> C[(ChromaDB)]
    B --> DB[(Cloud SQL PostgreSQL)]
    B --> S[(GCS image storage)]
    B --> G[Vertex AI Gemini]
    V --> M[Approved ResNet18 checkpoint]

    GH[GitHub Actions] --> AR[Artifact Registry]
    AR --> GKE
```

The production application runs on GKE in us-east1 under the
pawguide namespace. The frontend is publicly accessible through
a LoadBalancer Service, while the backend and model APIs use
internal Kubernetes Services.

Cloud SQL and GCS provide durable storage independently of
application Pods. Manual scaling and Pod replacement were
verified without losing saved records or images.

The production deployment uses GitHub Actions, Workload Identity
Federation, Artifact Registry and namespace-scoped Kubernetes RBAC.

### 4.4 Automated model release and deployment

```mermaid
flowchart TD
    A["App change on main or manual run on main"] --> B[Four component CI workflows]
    B --> C[System integration tests]
    C --> D[Training input fingerprint]
    D --> E{Approved checkpoint exists?}
    E -->|Yes| F[Restore approved release]
    E -->|No| G[DVC data restoration and preprocessing]
    G --> H[Vertex AI CustomJob]
    H --> I{Validation macro-F1 >= 0.75 and integrity checks pass?}
    I -->|No| J[Stop deployment]
    I -->|Yes| K[Save approved release to GCS]
    K --> F
    F --> L[Build four production images]
    L --> M[Push to Artifact Registry]
    M --> N[GKE rolling deployment]
    N --> O[Verify public health and served model identity]
```

Training input fingerprints prevent unnecessary retraining when
only application code changes. New training inputs without an
approved release trigger preprocessing, training and evaluation.

The production Vision image contains the approved checkpoint.
Its SHA-256 is verified during the image build. After rollout,
a prediction request verifies the served model version, checkpoint
checksum and dataset identity.

A failed model approval prevents production image builds.
Post-deployment verification failures require operator review;
automatic rollback is not implemented.


### 4.5 Observability

The backend emits a structured `rag_quality` event at the end of each validated `/ask` request handled by the endpoint, including early returns and exceptions. Fields include requested top-k, initial and final evidence sufficiency, retry status, faithfulness, fallback usage, outcome, HTTP status and latency. A null judgment means that stage was not evaluated. Request validation failures occurring before endpoint execution are outside this wrapper.

The RAG API emits `rag_retrieval` events containing collection, requested top-k, returned result count, distances and vector-search latency. The Vision API emits `vision_prediction` events containing model mode/version, predicted label, status and inference latency. Cloud Run collects stdout logs. Log-based metrics and a Cloud Monitoring dashboard support quality and operational monitoring. Optional detailed local RAG evaluation JSONL logging is disabled in the cloud deployment because it contains question, answer and evidence content.

In MS5, GitHub Actions logs capture CI, model release, image
build and deployment execution. Kubernetes container logs
provide application runtime diagnostics through kubectl logs.

Structured application logs support retrieval, generation and
inference diagnostics. Historical Cloud Run monitoring evidence
is retained separately from GKE deployment evidence.

GitHub Actions artifacts preserve test reports, approved model
metadata and post-deployment prediction verification results.


## 5. Data flow diagrams

### 5.1 Offline veterinary knowledge preparation

```mermaid
flowchart LR
    S[Veterinary PDF and HTML sources] --> I[Ingest and filter]
    I --> C[Semantic chunking]
    C --> E[Sentence embeddings]
    E --> L[Load passages and metadata]
    L --> DB[(ChromaDB collection)]
    DB --> SNAP[Versioned snapshot]
    SNAP --> RESTORE[Restore for serving]
```

The `rag/` pipeline prepares veterinary reference passages and their source metadata. Online retrieval uses `sentence-transformers/all-MiniLM-L6-v2` with normalized query embeddings against the `veterinary_knowledge_semantic` collection. Document and query embeddings must use compatible models and normalization. Returned distances measure vector proximity, not clinical confidence. Ordinary application startup restores the index instead of rebuilding it.

### 5.2 Offline vision preparation and training

```mermaid
flowchart LR
    D[Versioned stool-image dataset] --> P[Audit and preparation]
    P --> T[Grouped model training]
    T --> E[Validation and test evaluation]
    T --> K[Versioned ResNet18 checkpoint]
    K --> V[Vision API startup]
    E --> R[Evaluation reports]
```

The vision code separates dataset preparation, training, evaluation and serving. DVC tracks data and model artifacts; the project includes Vertex AI training and evaluation workflow code. Online serving loads the checkpoint once during startup and does not retrain the model on uploaded images.

### 5.3 Online records and inference

```mermaid
flowchart TD
    F[Frontend] -->|Observation JSON| B[Backend]
    B --> DB[(checkins)]
    F -->|Image and record ID| B
    B -->|Image bytes| V[Vision API]
    V -->|Prediction metadata| B
    B --> IMG[(Local files or GCS)]
    B --> META[(checkin_images)]
    DB --> H[History response]
    META --> H
    H --> F
    IMG -->|Image retrieval through backend| F
```

`checkins` contains puppy ID, observation date, optional age and weight, appetite, activity, stool consistency and notes. `checkin_images` links at most one photograph to a check-in through a unique foreign key and stores its filename, SHA-256 hash, analysis status, predicted label, probabilities, model mode/version and notice. The image bytes remain in local filesystem storage or GCS, separate from the relational database. History uses a left join so observations without images remain visible.

### 5.4 Online question answering

```mermaid
flowchart TD
    Q[Question and top-k] --> R[Retrieve passages]
    R --> N{Any passages?}
    N -->|No| F[Return fallback]
    N -->|Yes| J[Evaluate evidence and relevance]
    J --> S{Sufficient?}
    S -->|No| K{Can increase top-k?}
    K -->|Yes| RR[Retrieve once with top-k 8]
    RR --> JJ[Re-evaluate evidence]
    JJ --> SS{Sufficient?}
    SS -->|No| F
    K -->|No| F
    S -->|Yes| P[Keep relevance scores 1 or 2]
    SS -->|Yes| P
    P --> A{Any relevant passages?}
    A -->|No| F
    A -->|Yes| G[Generate cited answer]
    G --> V[Evaluate faithfulness]
    V --> H{Faithful?}
    H -->|Yes| O[Return answer and evidence]
    H -->|No| F
    F --> L[Emit quality event]
    O --> L
```

The default top-k is 3 and the allowed range is 1–20. The retry rule is `min(20, max(8, requested_top_k))`, and a retry occurs only when this exceeds the initial top-k. Empty initial retrieval returns immediately. The evidence judge assigns relevance scores 0, 1 or 2 and a collective sufficiency judgment. Generation uses only passages with scores at least 1. The faithfulness judge checks factual support, contradictions and citation accuracy. A failed gate produces a fallback rather than an unsupported generated answer. Service failures return HTTP errors and are logged. Evidence support does not establish clinical correctness.

## 6. Sequence diagrams

### 6.1 Veterinary question answering

```mermaid
sequenceDiagram
    actor U as Owner
    participant F as Frontend
    participant B as Backend
    participant D as Database
    participant R as RAG API
    participant C as ChromaDB
    participant G as Gemini

    U->>F: Enter question
    F->>B: POST /ask (question, top_k, puppy_id)

    opt Puppy ID supplied
        B->>D: Load bounded check-ins for the selected journal
        Note over B,D: Personal window ends today. Sample window ends on Mochi’s latest check-in.
        D-->>B: Records and image predictions
        B->>B: Compute deterministic observed_changes
        Note over B: Weight differences, category comparisons and date gaps
    end

    B->>R: POST /retrieve (query, top_k)
    R->>C: Vector similarity search
    C-->>R: Passages, metadata, distances
    R-->>B: Retrieval results

    alt No passages
        B->>B: Prepare empty-retrieval fallback
    else Passages available
        B->>G: Evaluate evidence and relevance
        G-->>B: Scores and sufficiency

        opt Insufficient evidence and retry enabled and top_k below 8
            B->>R: Retrieve with top_k 8
            R->>C: Vector search
            C-->>R: Expanded results
            R-->>B: Passages
            B->>G: Re-evaluate evidence
            G-->>B: Updated judgment
        end

        alt Sufficient evidence
            B->>G: Generate answer using evidence and health context
            G-->>B: Cited answer
            B->>B: Validate citation identifiers
            B->>G: Evaluate faithfulness
            G-->>B: Faithfulness judgment

            alt Faithful and valid citations
                B->>B: Prepare supported answer
            else Quality gate fails
                B->>B: Prepare safety fallback
            end
        else Insufficient evidence
            B->>B: Prepare evidence fallback
        end
    end

    opt Fallback and saved records available
        B->>B: Generate deterministic record summary
        Note over B: Latest three supplied check-ins
    end

    B-->>F: 200 Answer or fallback with evidence
    Note over B: Emit terminal rag_quality event
    F-->>U: Display answer and computed health changes
```

#### Error handling

```mermaid
sequenceDiagram
    actor U as Owner
    participant F as Frontend
    participant B as Backend
    participant D as Database
    participant R as RAG API
    participant G as Gemini

    U->>F: Submit question
    F->>B: POST /ask

    alt Invalid request
        B-->>F: 422 Validation error
    else Health records unavailable
        B->>D: Load records
        D-->>B: Database failure
        B-->>F: 503 Health records unavailable
    else RAG service unavailable
        B->>R: POST /retrieve
        R-->>B: Service failure
        B-->>F: 503 RAG service unavailable
    else Invalid RAG response
        B->>R: POST /retrieve
        R-->>B: Malformed response
        B-->>F: 502 Invalid RAG response
    else LLM service failure
        B->>G: Evaluate or generate
        G-->>B: Service failure
        B-->>F: 503 Evaluation or generation unavailable
    end

    F-->>U: Display user-friendly error message
    Note over F: No raw exceptions or internal URLs
```

Evidence and faithfulness gate failures return HTTP 200 with a
safe fallback. HTTP 502 and 503 represent upstream response
or service failures rather than normal quality-gate outcomes.

### 6.2 Save observation and attach image


```mermaid
sequenceDiagram
    actor U as Owner
    participant F as Frontend
    participant B as Backend
    participant D as SQLite or PostgreSQL
    participant V as Vision API
    participant S as Filesystem or GCS

    U->>F: Submit daily observation
    F->>B: POST /records

    alt Invalid request
        B-->>F: 422 Validation error
        F-->>U: Display validation message
    else Read-only sample
        B-->>F: 403 Sample journal is read-only
    else Personal check-in
        B->>D: Insert check-in
        D-->>B: Record ID
        B-->>F: 201 Created, record_id

        opt Attach photograph
            F->>B: POST /records/{record_id}/image
            B->>D: Verify record and absence of image

            alt Record belongs to Mochi
                B-->>F: 403 Sample journal is read-only
            else Missing record or duplicate image
                B-->>F: 404 Not found or 409 Conflict
            else Invalid image size or empty image
                B-->>F: 413 Too large or 422 Invalid image
            else Eligible record
                B->>V: POST /predict with image bytes
                V->>V: Validate, decode and predict

                alt Invalid image
                    V-->>B: 413 or 422
                    B-->>F: 413 or 422 Image rejected
                else Service unavailable
                    V-->>B: Request or service failure
                    B-->>F: 503 Vision service unavailable
                else Invalid upstream response
                    V-->>B: Malformed result
                    B-->>F: 502 Invalid vision response
                else Accepted result
                    V-->>B: Analysis metadata
                    B->>S: Save validated image
                    B->>D: Insert linked image metadata

                    alt Database insert fails
                        B->>S: Attempt image cleanup
                        B-->>F: 409 Conflict or 500 Internal error
                    else Saved
                        B-->>F: Success with image and analysis metadata
                    end
                end
            end
        end
    end

    F-->>U: Display saved status or friendly error
    Note over F: Image failure does not undo a saved check-in
```

### 6.3 Review health history


```mermaid
sequenceDiagram
    actor U as Owner
    participant F as Frontend
    participant B as Backend
    participant D as SQLite or PostgreSQL
    participant S as Filesystem or GCS

    U->>F: Select a day in Journal
    F->>B: GET /records/{puppy_id}
    B->>D: Query check-ins and image metadata

    alt Records loaded
        D-->>B: Newest-first rows
        B-->>F: 200 Records and prediction metadata

        opt Owner expands View stool photo
            F->>B: GET /records/{record_id}/image
            B->>D: Look up filename

            alt No associated image
                B-->>F: 404 Not found
            else Image metadata exists
                B->>S: Read image

                alt Image file missing
                    B-->>F: 404 Image file not found
                else Image available
                    S-->>B: Image bytes
                    B-->>F: 200 Image bytes
                end
            end
        end

        F-->>U: Display available health history
    else Record loading fails
        B-->>F: Server error
        F-->>U: Display friendly loading error
    end
```


### 6.4 Delete a check-in

Personal journals offer deletion after the owner confirms the selected date and record number. The sample hides this control, and the backend rejects a delete request targeting its ID with 403 before looking up a record. The backend locks the matching check-in, removes the record and its image metadata, and queues its unique photo filename in the same database transaction. A failed commit preserves the record and photo. After commit, the record disappears from history and the backend attempts file removal. A storage failure leaves the filename in `pending_image_deletions`. Each running backend periodically retries pending deletions. Removing a missing file is safe if a previous attempt already removed it.

## 7. API contracts

FastAPI exposes interactive OpenAPI documentation at `/docs` for each API. The following contracts summarize the implemented endpoints.

### 7.1 Backend (port 8000)

| Method and path | Input | Successful response |
|---|---|---|
| GET `/health` | None | 200: `status`, `service` |
| POST `/records` | Check-in JSON | 201: `status`, `record_id`, `puppy_id` |
| GET `/records/{puppy_id}` | Puppy ID | 200: `puppy_id`, `records` |
| POST `/vision/predict` | Multipart `file` | 200: Vision result; no record persistence |
| POST `/records/{record_id}/image` | Record ID and multipart `file` | 200: `record_id`, `image_saved`, `analysis` |
| GET `/records/{record_id}/image` | Record ID | 200: Original image bytes |
| DELETE `/puppies/{puppy_id}/records/{record_id}` | Puppy ID and record ID | 204 with an empty body after the record is removed. An absent or mismatched record returns 404 |
| GET `/puppies/{puppy_id}/avatar` | Puppy ID | 200 with the saved WebP image. Returns 404 when the default portrait applies |
| PUT `/puppies/{puppy_id}/avatar` | Puppy ID and multipart `file` | 204 after saving a 256 × 256 WebP portrait |
| POST `/ask` | `question`, optional `top_k` and `puppy_id` | 200: `question`, `answer`, `passages`, `retrieval_evaluation`; `faithfulness_evaluation` when evaluated |

Example check-in for a personal journal (substitute your journal ID):

```json
{
  "puppy_id": "dog_0123456789abcdef0123456789abcdef",
  "observation_date": "2026-11-29",
  "age_weeks": 12,
  "weight_kg": 4.5,
  "appetite": "Normal",
  "activity": "Normal",
  "stool_consistency": "Formed",
  "notes": "Example observation"
}
```

`puppy_id` must be nonempty and `observation_date` must be a valid date. Age and weight are optional; if supplied, age must be at least 1 week and weight must be positive. Appetite, activity and stool consistency default to `Unknown`; notes default to an empty string.

Example assistant request for the read-only sample:

```json
{
  "question": "What stool consistency did I record for Mochi on December 8? Separately, what are two common causes of diarrhea in dogs according to the veterinary handbook? Please cite Mochi’s check-ins for the first answer and the handbook for the second.",
  "top_k": 3,
  "puppy_id": "puppy_001"
}
```

The retrieval evaluation contains `evidence_sufficient`, `retry_performed` and an `evaluations` list. Each evaluated round contains `round`, `top_k` (actual returned passage count), `relevance_scores`, `evidence_sufficient` and `reason`. Faithfulness evaluation contains `faithful`, `unsupported_claims` and `reason`. Early fallback responses omit the faithfulness evaluation when generation was not attempted.

### 7.2 RAG API (port 8001)

| Method and path | Input | Successful response |
|---|---|---|
| GET `/health` | None | 200: `{"status":"ok"}` |
| POST `/retrieve` | Nonempty `query`, optional `top_k` (1–20; default 3) | 200: `query`, `results` |

Each result contains `chunk_id`, `source`, `page`, `text` and `distance`. The API loads its encoder and existing collection during startup; it does not silently create an empty collection if the expected index is missing.

### 7.3 Vision API (port 8003)

| Method and path | Input | Successful response |
|---|---|---|
| GET `/health` | None | 200: `status`, `service`, `model_mode`, `model_ready` |
| POST `/predict` | Multipart `file` | 200: Model result including analysis status and available prediction metadata |

The configured ResNet18 model predicts one of four stool categories: `Diarrhoea`, `LackOfWater`, `Normal`, `SoftPoop`. Prediction metadata includes the label, class probabilities, model mode/version and notice where supplied. The backend accepts `success` or `not_analyzed` for linked-image persistence. The production-like local Compose configuration uses ResNet18, not placeholder mode.

### 7.4 Error handling

| Status | Meaning in this application |
|---|---|
| 403 | Write to the shared sample (create/delete check-in, attach record photo, or replace avatar) |
| 404 | Missing or mismatched check-in, record photo or custom avatar |
| 409 | Duplicate image attachment |
| 413 | Stool photo exceeds 10 MiB or avatar exceeds 5 MiB |
| 422 | Invalid request, empty image or unsupported/invalid image |
| 502 | Malformed upstream response; linked-image endpoint also maps upstream HTTP failures here |
| 503 | Model-service communication/authentication failure or unavailable Gemini stage |
| 500 | Unexpected internal error |

A RAG quality fallback is a valid HTTP 200 response, not a service outage. Image uploads are validated before permanent storage; generated filenames avoid user-controlled storage paths. Database transactions and cleanup reduce orphan-file risk, but image storage and database writes are not a single atomic transaction; cleanup is best-effort.

## 8. Code organization

| Path | Responsibility |
|---|---|
| `app/main.py` | Streamlit interface and backend HTTP calls |
| `app/puppy_profiles.py`, `app/assets/profiles.js` | Browser journal selection, storage and validation of the active profile |
| `backend/demo.py`, `backend/avatars.py` | Shared sample write protection and avatar storage endpoints |
| `backend/main.py` | API routes, validation, service orchestration and quality logging |
| `backend/database.py` | SQLite/PostgreSQL schema, connections, transactions and SQL helpers |
| `backend/storage.py` | Local filesystem/GCS image operations |
| `backend/llm.py` | Evidence-grounded Gemini generation |
| `backend/retrieval_guard.py` | Passage relevance and evidence sufficiency assessment |
| `backend/faithfulness_guard.py` | Generated-answer and citation assessment |
| `rag/` | Source discovery, ingestion, filtering, chunking, embedding and indexing |
| `rag-api/main.py`, `retrieve.py` | Retrieval HTTP interface and vector search |
| `vision/main.py`, `model.py`, `resnet.py` | Vision serving, decoding, prediction and shared model architecture |
| `vision/train.py`, `cloud_train.py`, `vertex_job.py`, `pipelines/` | Training and cloud evaluation workflows |
| `evaluation/` | Offline RAG evaluation and citation checks |
| `tests/integration/`, `tests/fixtures/` | Cross-service tests and isolated CI fixtures |
| Component `tests/` directories | Unit and component tests |
| `.github/workflows/` | Component and system integration CI |
| `docker-compose.yaml`, `docker-compose.ci.yaml` | Local application and isolated CI stacks |
| `scripts/`, `monitoring/` | Deployment and monitoring configuration |
| `evidence/` | Interface references, test and deployment evidence |
| `backend/health_context.py` | Deterministic record comparisons, personalized context and record-summary fallback |
| `vision/release.py` | Model quality gate, artifact integrity and deployed model verification |
| `scripts/resolve-vision-model.sh` | Training input fingerprint, preprocessing, Vertex AI training and approved model resolution |
| `scripts/build-vision-image.sh` | Approved checkpoint restoration and production image build |
| `k8s/` | Kubernetes Deployments, Services, configuration and RBAC |
| `.github/workflows/deploy-gke.yml` | Automated CI/CD and Vision model release orchestration |

## 9. Design decisions and current limitations

- Independent service boundaries allow changes to retrieval or vision serving without embedding those models in the backend. The trade-off is additional HTTP calls and service dependencies.
- Offline indexing and training are excluded from normal startup to avoid unnecessary recomputation. The local ChromaDB image currently uses a floating `latest` tag, which limits exact environment reproducibility.
- Evidence and faithfulness gates reduce unsupported answers but use LLM judgments rather than independent veterinary expert verification. The same configured model family is used for generation and evaluation. Citation support is not a guarantee of clinical accuracy or safety.
- The assistant supports personalized question answering through the optional `puppy_id` field in `/ask`. It incorporates up to 14 recent check-ins within a 30-day window, including owner-reported observations and available image predictions. Weight differences, categorical comparisons and observation gaps are computed deterministically before LLM generation and displayed directly in the frontend. When an evidence or faithfulness gate fails, the system can return a deterministic summary of the latest three supplied check-ins. The assistant does not maintain multi-turn conversation history or infer clinical trends from missing observations.
- Local SQLite and image files persist using the named volume. Cloud SQL and GCS preserve records and images across Cloud Run revision replacement. Both modes were verified experimentally. Historical SQLite records are not automatically migrated, and database/object writes are not atomic across services. The cloud database incurs ongoing costs.
- The prototype uses puppy IDs without application-level authentication or authorization. Cloud service identity protects service-to-service calls but does not provide user-level record access control.
- CI uses isolated retrieval data and synthetic vision weights to test service contracts. Live Gemini integration is opt-in and is not executed by the default CI workflow. Component UI tests and API-level system tests do not constitute full browser-level end-to-end automation.
- Fresh-clone startup requires access to DVC artifacts and appropriate GCP credentials. The local stack has been exercised, but independent fresh-clone verification remains outstanding.
- The MS5 CI/CD workflow runs component and system integration
  tests, resolves an approved Vision checkpoint, builds production
  images and deploys them to GKE. Automated GKE deployment was
  successfully demonstrated on commit `e1e8b6d`. The expanded
  model release workflow includes validation macro-F1 gating,
  checkpoint integrity checks and post-rollout model verification.
  Automated rollback and atomic multi-service deployment are
  not implemented.

- Automated retraining responds to changes in committed training
  inputs rather than continuously monitoring new objects in GCS.

- The public application uses HTTP and puppy identifiers without
  application-level authentication. It is an educational prototype
  and should not store sensitive personal information.


## 10. Supporting Evidence

### Continuous Integration and Testing

- [Successful CI workflows](../evidence/MS4_CI_all_workflows_success.png)
- [System integration tests](../evidence/MS4_integration_tests.png)
- [Live integration tests with Gemini](../evidence/MS4_live_integration_tests.png)

### Logging and Monitoring

- [Structured RAG quality logs](../evidence/MS4_rag_quality_cloud_logging.png)
- [RAG quality log-based metrics](../evidence/MS4_rag_quality_metrics.png)
- [Cloud Monitoring dashboard — Part 1](../evidence/MS4_rag_monitoring_dashboard1.png)
- [Cloud Monitoring dashboard — Part 2](../evidence/MS4_rag_monitoring_dashboard2.png)

Additional testing results, coverage reports, and CI configurations
are documented in [TESTING.md](TESTING.md).


## Personalized answers from saved check-ins

`POST /ask` accepts optional `puppy_id` (1–64 letters, numbers, underscores or
hyphens). Omitting it preserves the original general RAG behavior. The UI sends
the currently selected ID. This selector is not authentication or authorization;
the prototype still has no user accounts or record-level access control.

`health_context.py` queries existing check-ins and their linked image metadata
using the selected ID. It selects the latest 14 records within the inclusive
30-calendar-day window and presents them in chronological order. For personal
journals the window ends on the backend’s current date. For Mochi it ends on
the sample’s latest check-in, so its documented example stays reproducible as time passes. Notes are capped at
1,000 characters per record with a truncation flag. The response includes
`health_context` with the window, count, limit, additional-record flag, and the
actual bounded records supplied to Gemini. No history produces an empty context;
a database failure produces HTTP 503 rather than silently discarding history.

Text observations and successful Vision labels/class probabilities are supplied
to evidence evaluation, generation and faithfulness evaluation. Failed or absent
image analysis is explicitly marked. Original photos are **not** read or sent to
Gemini. The final three selected records provide a short contextual addition to
the retrieval query, including at most 200 note characters per record. Personal
records remain in the existing database, not in the shared veterinary index.

Medical claims still require veterinary references. The evidence judge must
explicitly return `requires_medical_evidence: false` to allow a purely descriptive
record summary without relevant passages. Generation and faithfulness evaluation
still run for that summary. Questions about clinical improvement or treatment
require medical evidence. An unavailable retrieval service still returns an error,
even for a summary. Guard judgments are model-based and can make mistakes.

Owner observations use dates and `[Record ID]` references; veterinary references
retain numeric `[1]`, `[2]` citations. Model classifications are predictions, not
diagnoses; the assistant must not claim to have viewed images. Missing days do not
imply health or establish continuous symptom duration. Record text is treated as
untrusted data, not instructions. The UI shows the selected context separately
from veterinary sources, including empty-history and truncation information.

Personalized requests skip detailed local evaluation JSONL logging, even when
`ENABLE_RAG_EVAL_LOGGING=true`, to avoid saving generated personal summaries there.
Aggregate quality events remain enabled. User observations are sent to the
configured Gemini service and a bounded excerpt to the local RAG encoder.


Owner stool observations now use the model's canonical category names: `Normal`,
`SoftPoop`, `Diarrhoea`, `LackOfWater`, plus `Unknown`. The UI adds appearance
hints (formed, soft, loose/watery, hard/dry). `LackOfWater` is a category label,
not confirmation of dehydration. Stored values use the canonical names; existing
`Formed`, `Soft`, `Loose` and `Watery` records remain unchanged and readable.
Matching category vocabularies does not make owner observations ground truth or
resolve conflicts with predictions automatically.


### Partial answers when a medical evidence gate fails

When a personalized request has saved records but the workflow returns a fallback
(insufficient evidence, no relevant passages, or failed faithfulness), the API
returns a deterministic summary of the last three supplied check-ins instead of
a blanket refusal. It reports exact dates, owner observations, saved Vision labels
and bounded note excerpts, then explains that medical interpretation could not be
verified. No extra LLM generation or new medical claims are introduced. The response
sets `answer_mode: record_summary_fallback`; failed gate metadata remains unchanged
and quality logs retain the failure outcome. The UI labels this as a saved-record
summary. Empty history and service errors retain their existing behavior.


### Trend-first generated answers

Personalized generation now leads with observed patterns rather than a daily list.
It compares earliest/latest observations and intermediate reversals, relates
indicators without inferring causation, cites record IDs and acknowledges missing
dates. Unchanged categories are a valid descriptive finding; they do not establish
continuous symptoms, stable severity or clinical recovery. Both judges receive the
same distinction between record-supported comparisons and medical interpretations.
This is a prompt-level change, not a numeric trend estimator. The deterministic
record-summary fallback remains a factual listing when the evidence gates fail.
Live generation style still needs confirmation after rebuilding the backend.


### Citation ID validation

Before accepting a generated answer, the backend checks numeric veterinary
citations against the supplied passage count and `[Record ID]` citations against
the selected records. Invalid IDs or record citation syntax trigger at most one
regeneration with correction feedback. If still invalid, the answer fails the
faithfulness gate even if the LLM judge approves it. The existing record-summary
fallback remains available. This validates IDs and syntax, not the semantic
claim-to-source relationship (especially when record IDs overlap passage numbers);
the faithfulness judge still evaluates that relationship.
### Deterministic comparisons for personalized answers

`backend/health_context.py::compute_record_changes` adds `observed_changes` to
the selected health context before evidence evaluation, answer generation and
faithfulness evaluation. All three stages receive the same comparisons alongside
the original records. Each comparison retains supporting record IDs and dates.

The calculation distinguishes unchanged categories from different recorded
categories, detects matching endpoints with intermediate differences, computes
the exact first-to-last weight difference using decimal arithmetic, and identifies
gaps between supplied dates and multiple check-ins on one date. Missing, invalid
or unknown observations are excluded explicitly. Comparisons cover only the
selected records, not the entire requested window or omitted records.

Owner/model comparisons recognize Formed/Normal and Soft/SoftPoop as equivalent
appearance categories. Unknown, ambiguous legacy categories and unsuccessful
image analyses are not comparable. The latest comparison always refers to the
latest supplied record, even if its image analysis is unavailable. No category
ordering, diagnosis, symptom continuity or clinical significance is computed.
Free-text notes remain original observations rather than algorithmically inferred
trends. The existing deterministic fallback remains a factual record listing.
