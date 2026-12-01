# PawGuide — Testing and Continuous Integration

Milestone 4 | AC215 | November 2026

This document describes the automated tests, coverage, CI workflows, and procedures for reproducing the PawGuide test results. See [DESIGN.md](DESIGN.md) for the application architecture and API contracts.

## 1. Testing strategy

PawGuide separates component-level tests from cross-service integration tests. Component tests exercise application logic and error handling independently, using controlled dependencies where appropriate. System integration tests send real HTTP requests to running containers. A separate opt-in live test exercises the Gemini-backed RAG workflow using the configured local application.

```mermaid
flowchart TD
    A[Component tests: 315] --> B[System integration: 12 cases]
    B --> C[Default CI: 11 cases, live Gemini skipped]
    B --> D[Local live run: all 12 cases]
```

## 2. Component tests

| Component | Tests passed locally | Scope |
| --- | ---: | --- |
| Backend | 157 | API validation, records, image uploads, vision forwarding, retrieval, evidence evaluation, answer generation, faithfulness and quality logging |
| RAG API | 51 | Request validation, initialization, query embedding, vector search, result formatting and retrieval logging |
| Vision | 78 | Model loading, preprocessing, inference, upload validation, preparation, training and evaluation workflows |
| Frontend | 29 | Streamlit rendering, check-in inputs, history and overview, assistant responses and error handling |
| **Total** | **315** | |

Backend tests isolate external HTTP and LLM dependencies. The storage implementation adds eight database tests and 23 image storage tests, including temporary SQLite/filesystem and mocked PostgreSQL/GCS operations. The earlier 126-test backend run recorded 94.66% coverage; the expanded 157-test run recorded 90.57% overall, 80% for database.py and 93% for storage.py. They cover successful requests, invalid inputs, unavailable upstream services, insufficient evidence, conditional retrieval retry, unfaithful answers and safe fallbacks. Monitoring tests check the terminal `rag_quality` event and its outcome fields.

RAG API tests use controlled encoder and ChromaDB dependencies to test retrieval logic without requiring the full veterinary index. Vision tests include synthetic checkpoints and controlled training/cloud dependencies; they do not require retraining the production model. Frontend tests use Streamlit AppTest and mocked HTTP responses rather than a browser automation framework.

## 3. System integration tests

Location: `tests/integration/test_system.py`.

| Test case | Integration boundary |
| --- | --- |
| Backend health | HTTP to backend |
| RAG API health | HTTP to retrieval service |
| Vision API health | HTTP to vision service |
| Frontend health | HTTP to Streamlit health endpoint |
| Vision model readiness | ResNet18 loaded and ready |
| Vector retrieval | RAG API, query encoder and ChromaDB |
| Live RAG workflow (opt-in) | Backend, retrieval and Gemini |
| Record creation and retrieval | Backend and SQLite |
| Record isolation | Puppy-specific record queries |
| Backend vision prediction | Backend-to-Vision HTTP forwarding and inference |
| Invalid image rejection | Upload validation across services |
| Record image round trip | Image upload, inference, persistence, retrieval and duplicate rejection |

The integration suite uses actual HTTP requests rather than mocked service responses. Test records use distinct puppy identifiers. Image tests use generated image bytes and verify the prediction response contract, not the correctness of the predicted clinical class.

The live RAG test checks the response structure and accepts either a grounded answer or an appropriate fallback. It does not require identical generated text across runs.

### Recorded local results

- Default integration run: **11 passed, 1 skipped**.
- Live integration run (`RUN_LIVE_LLM_TESTS=1`): **12 passed**.
- Historical live integration results plus updated component counts: **327 passes** across separate recorded runs (315 component tests and 12 earlier live integration tests). The system integration suite was not rerun after the storage changes in the evidence available here.

These are separate recorded runs, not a single coverage measurement or a single pytest invocation.

## 4. Test coverage

Coverage is measured with pytest-cov. The component CI workflows enforce a minimum of 50% coverage. The following are recorded local coverage results, not a newly measured CI aggregate.

| Component | Coverage | Minimum | Result |
| --- | ---: | ---: | --- |
| Backend | 90.57% | 50% | Pass |
| RAG API | 100% | 50% | Pass |
| Vision (overall) | 54.59% | 50% | Pass |
| Frontend | 81.12% | 50% | Pass |

The separate Vision serving-only run achieved 100% coverage across `main.py`, `model.py`, and `resnet.py`. This is a narrower scope than overall Vision coverage and is not substituted for it. Coverage measures executed code, not clinical accuracy or completeness of behavioral validation. Integration coverage is not included in these component percentages.

## 5. Continuous integration

GitHub Actions workflows are stored in `.github/workflows/`. Each component workflow is independently triggered by pushes or pull requests affecting its component or workflow configuration, and supports manual dispatch. The system integration workflow is triggered by changes to application components, integration tests, fixtures, Compose files or its workflow configuration.

| Workflow | Python | Main checks | Recorded successful run |
| --- | --- | --- | --- |
| `backend-ci.yml` | 3.11 | Lint, tests, coverage, Docker build | 35 s |
| `rag-api-ci.yml` | 3.11 | Lint, tests, coverage, Docker build | 8 min 14 s |
| `vision-ci.yml` | 3.11 | Lint, tests, coverage, preparation and inference image builds | 3 min 14 s |
| `frontend-ci.yml` | 3.13 | Lint, tests, coverage, Docker build | 1 min |
| `integration-ci.yml` | 3.11 (test runner) | Build stack, wait for readiness, run integration tests, collect logs and clean up | 12 min 14 s |

All five workflows have a previously recorded successful run on `milestone4` (before storage commit `fdce60b`, whose CI status remains unverified), as shown in the CI overview evidence. The initial RAG API workflow failed because the runner exhausted disk space; cleanup of unused runner software and test dependencies resolved the issue. The overview confirms successful workflow status, not the individual test counts or coverage values within each run.

### Component workflow stages

```mermaid
flowchart LR
    A[Checkout] --> B[Install uv and Python]
    B --> C[Sync locked dependencies]
    C --> D[Ruff lint]
    D --> E[Pytest and coverage gate]
    E --> F[Upload reports]
    F --> G[Docker build]
```

The Ruff selection `E9,F63,F7,F82` targets syntax and selected correctness errors rather than enforcing a comprehensive style policy. Coverage XML and JUnit XML reports are uploaded as workflow artifacts. Vision tests include the cloud dependency group. ML workflows include runner disk-space management where needed.

### System integration workflow

The workflow uses `docker-compose.ci.yaml`, independent of the normal local application configuration. It builds the application images, starts the services, waits for readiness, executes pytest against the running stack, uploads test results and container logs, and removes temporary containers and volumes even when tests fail.

## 6. Running tests locally

Run the following commands from the repository root. Install uv and the required Python versions first. The component commands use their own locked dependency environments.

```bash
# Backend
(cd backend && uv sync --locked --python 3.11 && uv run --no-sync pytest -v --cov=. --cov-report=term-missing)

# RAG API
(cd rag-api && uv sync --locked --python 3.11 && uv run --no-sync pytest -v --cov=. --cov-report=term-missing)

# Vision (cloud workflow dependencies included)
(cd vision && uv sync --locked --python 3.11 --group cloud && uv run --no-sync --group cloud pytest -v --cov=. --cov-report=term-missing)

# Frontend
(cd app && uv sync --locked --python 3.13 && uv run --no-sync pytest -v --cov=. --cov-report=term-missing)
```

For the separate Vision serving coverage measurement:

```bash
cd vision
uv run --group cloud pytest tests/test_resnet.py tests/test_serving.py -v \
  --cov=main --cov=model --cov=resnet --cov-report=term-missing
cd ..
```

### Integration tests against the normal local application

Restore the required DVC artifacts and configure credentials as described in the repository README before startup.

```bash
docker compose up -d
docker compose ps

# After services are ready:
uv run --project backend pytest tests/integration/test_system.py -v

# Optional: requires valid Gemini/Vertex AI credentials and configuration.
RUN_LIVE_LLM_TESTS=1 uv run --project backend pytest tests/integration/test_system.py -v
```

The live test may incur cloud model usage. Integration tests create test records and images in the running backend; the normal application has no cleanup endpoint for these records. Do not remove the normal Compose volumes merely to clean up test data.

### Reproduce the isolated CI stack

Stop the normal local stack first if it is using the same host ports (`docker compose stop`). Use a separate Compose project name for the test stack.

```bash
export COMPOSE_PROJECT_NAME=pawguide-ci
docker compose -f docker-compose.ci.yaml config --quiet
docker compose -f docker-compose.ci.yaml build
docker compose -f docker-compose.ci.yaml up -d --wait --wait-timeout 600
RUN_LIVE_LLM_TESTS=0 uv run --project backend pytest tests/integration/test_system.py -v

# Inspect logs if needed, then remove ONLY the isolated CI stack.
docker compose -f docker-compose.ci.yaml logs --no-color
docker compose -f docker-compose.ci.yaml down --volumes --remove-orphans
unset COMPOSE_PROJECT_NAME
```

The first build and encoder download require network access and sufficient disk space. Do not use the CI cleanup command with the normal Compose file.

## 7. CI fixtures and isolation

| Resource | Normal local application | Isolated CI |
| --- | --- | --- |
| Retrieval index | Restored veterinary ChromaDB snapshot | Eight synthetic passages embedded with the same MiniLM encoder |
| Vision checkpoint | Trained ResNet18 checkpoint | Synthetic checkpoint with production class order |
| Health records and images | Persistent local volume | Temporary CI volume |
| Gemini | Configured Vertex AI model | Live test disabled |

`tests/fixtures/prepare_chroma.py` populates the test collection using the real encoder. `tests/fixtures/prepare_vision.py` creates a deterministic synthetic checkpoint for software testing. The fixture containers complete before the corresponding API services start. No production DVC artifacts or GCP service account key are required by default CI.

## 8. Current limitations

- Synthetic checkpoint inference verifies model loading and API behavior, not the trained model's predictive accuracy.
- The small retrieval fixture verifies embedding and database integration, not retrieval quality across the full veterinary corpus.
- Default CI skips live Gemini calls; the local opt-in test and mocked component tests provide complementary coverage. LLM-based evidence and faithfulness judgments are not independent veterinary validation.
- Streamlit AppTest and HTTP-level system tests do not constitute automated browser-to-LLM end-to-end testing. The frontend health test verifies readiness rather than a complete user interaction.
- The current CI evidence confirms successful runs; detailed CI test counts and coverage should be read from the corresponding job logs or artifacts.
- Automated component and CI tests do not establish production-scale load capacity or clinical safety. Durable cloud storage was separately exercised against real cloud resources in the manual experiment below; this is not a backup/restore or concurrent-load test.

## 9. Persistent storage integration validation

Manual experiments on November 30, 2026 (ET) used a synthetic health record and the same non-sensitive WebP test image in both environments. The cloud experiment independently checked PostgreSQL and GCS; the local experiment confirmed `sqlite local` configuration and exercised the actual Compose stack.

| Check | Local | Cloud |
| --- | --- | --- |
| Health-record creation | HTTP 201, record ID 4 | HTTP 201, record ID 1 |
| Image upload and Vision inference | HTTP 200, SoftPoop | HTTP 200, SoftPoop |
| Persistence boundary | `backend_data` named volume | Cloud SQL and GCS |
| Replacement | Backend container force-recreated | `00010-w9x` to `00011-jzh`, 100% traffic |
| History after replacement | Exact response bytes matched | Parsed JSON equality passed |
| Image after replacement | Exact byte comparison passed | Exact bytes and SHA-256 matched original |
| Independent storage check | Storage selectors confirmed | Direct PostgreSQL query and GCS object listing passed |

The cloud GCS object remained 186,696 bytes. Its original, pre-revision and post-revision SHA-256 values all matched:

```text
75499aa9959824d8de50de411183c748dfe442b2b2d22a81b5cbcb696618c3bc
```

Both environments reported the same model version and checkpoint hash. Minor prediction probability differences were observed. The local before/after image comparison verified equality across recreation, not an independent hash against the original upload.

To reproduce, use the same API operations against the selected backend URL: `POST /records`, `POST /records/{record_id}/image`, `GET /records/{puppy_id}` and `GET /records/{record_id}/image`. Save both GET responses before replacement; retrieve the same record and image afterward without resubmitting. Compare parsed JSON and image bytes (`cmp` or SHA-256). For local Compose, recreate only the backend with `docker compose up -d --no-deps --force-recreate backend` and wait for health readiness. For Cloud Run, coordinate with the team and create a new revision with the same storage configuration, verifying that it serves traffic before repeating GET requests. Do not delete volumes or use real personal data for these tests.

The results above are based on recorded terminal output, separate from automated CI. The local backend briefly returned an empty response while starting after recreation; subsequent retrievals succeeded. The new storage commit passed targeted Ruff checks and local component tests; post-commit CI and a new live RAG run are not confirmed.

## 10. Supporting evidence

### Coverage

- [Backend coverage](../evidence/MS4_backend_ci_coverage.png)
- [RAG API coverage](../evidence/MS4_rag_api_test_coverage.png)
- [Vision overall coverage](../evidence/MS4_vision_overall_coverage.png)
- [Vision serving coverage](../evidence/MS4_vision_serving_coverage.png)
- [Frontend coverage](../evidence/MS4_frontend_test_coverage.png)

### Integration and CI

- [Default local integration tests](../evidence/MS4_integration_tests.png)
- [Live local integration tests](../evidence/MS4_live_integration_tests.png)
- [Successful CI workflows overview](../evidence/MS4_CI_all_workflows_success.png)

Detailed workflow configurations and automated test source files are available in the repository. Runtime logging and monitoring evidence are linked in [DESIGN.md](DESIGN.md).
