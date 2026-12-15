# PawGuide — Testing and Continuous Integration

AC215 | Updated for Milestone 5, December 2026

This document describes the automated tests, coverage, CI workflows, and procedures for reproducing the PawGuide test results. See [DESIGN.md](DESIGN.md) for the application architecture and API contracts.

Section 2 dates the component results. Section 3 includes historical integration runs. Section 4 records the MS5 coverage gates and their measurement scopes.

## 1. Testing strategy

PawGuide separates component-level tests from cross-service integration tests. Component tests exercise application logic and error handling independently, using controlled dependencies where appropriate. System integration tests send real HTTP requests to running containers. A separate opt-in live test exercises the Gemini-backed RAG workflow using the configured local application.

```mermaid
flowchart TD
    A[Component tests] --> B[System integration tests]
    B --> C[Default CI: isolated services]
    B --> D[Optional live Gemini tests]
    C --> E[Vision model release gate]
    E --> F[Production image builds]
    F --> G[GKE deployment and verification]
```


## 2. Component tests

The four-component snapshot below was documented on December 13, 2026 in commit `ee198d57`.

| Component | Tests passed locally | Scope |
| --- | ---: | --- |
| Backend | 211 | API contracts, persistence, deterministic record comparisons, RAG generation, quality gates and error handling |
| RAG API | 51 | Initialization, embeddings, retrieval, response formatting and logging |
| Vision | 83 | Preprocessing, training, inference, model approval and release verification |
| Frontend | 37 | UI rendering, check-ins, health history, deterministic comparisons and user-friendly error handling |
| **Total** | **382** | Separate recorded component test runs |

Backend tests isolate external HTTP and LLM dependencies. The storage implementation adds eight database tests and 23 image storage tests, including temporary SQLite/filesystem and mocked PostgreSQL/GCS operations. The earlier 126-test backend run recorded 94.66% coverage; the expanded 157-test run recorded 90.57% overall, 80% for database.py and 93% for storage.py. They cover successful requests, invalid inputs, unavailable upstream services, insufficient evidence, conditional retrieval retry, unfaithful answers and safe fallbacks. Monitoring tests check the terminal `rag_quality` event and its outcome fields.

RAG API tests use controlled encoder and ChromaDB dependencies to test retrieval logic without requiring the full veterinary index. Vision tests include synthetic checkpoints and controlled training/cloud dependencies; they do not require retraining the production model. Frontend tests use Streamlit AppTest and mocked HTTP responses rather than a browser automation framework.

### Login-free journals

The Streamlit component tests supply a simulated browser selection and mock backend HTTP. They exercise the first visit, personal check-in controls, profile switching, the profile-specific assistant example and read-only demo navigation. Backend tests verify that creating or deleting a demo record, attaching an image and replacing Mochi’s avatar each return 403. The demo assistant’s date window ends on the last sample check-in.

On December 14, 2026, the local frontend suite passed 50 tests with 92.12% line coverage and the backend suite passed 214 with 93.52%. A local browser run verified creation, saving a check-in, refresh, switching and deletion. On GKE, the new-visitor page, creation form, read-only Mochi history and restoration of the selected sample after refresh were verified in the deployed UI. [PR #8](https://github.com/yvonneqiu233/AC215_noname/pull/8) · [GKE deployment](https://github.com/yvonneqiu233/AC215_noname/actions/runs/49432546749)

To repeat the browser check, open the site in a fresh browser profile, explore Mochi, then choose **Add my puppy** and enter a name. Save a check-in, reload and verify that the same journal and record return. Switch to Mochi and check that the personal record and write controls disappear. Switch back using **Your journals** and delete the test check-in. A fresh browser profile should show the welcome screen.

### Journal record deletion

Local Journal verification on December 14, 2026 used Python 3.13 and the same 70% coverage thresholds as the component workflows.

| Component | Tests passed | Line coverage |
| --- | ---: | ---: |
| Frontend | 48 | 91.50% |
| Backend | 213 | 93.38% |

The frontend deletion test exercises the Streamlit confirmation dialog with mocked HTTP. The backend deletion test uses a temporary SQLite database and local image storage. It checks a mismatched puppy ID, a repeat delete, rollback after a deferred constraint rejects the database commit, and cleanup retry after a storage failure.

A separate local acceptance run connected Streamlit AppTest to a running FastAPI server using two synthetic same-day check-ins. **Keep check-in** preserved both entries and the photo. **Delete permanently** removed only the selected entry and its image file. The image endpoint then returned 404, and a fresh Journal session still showed the other entry.

The extended `test_record_image_round_trip` also passed on December 14 against separate local FastAPI and Vision processes with the CI synthetic ResNet checkpoint and temporary SQLite storage. The existing PR integration workflow runs the same test against its Compose stack.

Run the two focused tests from the repository root with the component environments installed:

```bash
(cd app && .venv/bin/python -m pytest -q tests/test_frontend.py::test_delete_requires_confirmation_and_refreshes_journal)
(cd backend && .venv/bin/python -m pytest -q tests/test_records.py::test_delete_removes_only_selected_record_and_photo)
```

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
| Record image round trip | Image upload, inference, retrieval, duplicate rejection, confirmed API deletion, image 404 and preservation of a same-day sibling record |

The integration suite uses actual HTTP requests rather than mocked service responses. Test records use distinct puppy identifiers. Image tests use generated image bytes and verify the prediction response contract, not the correctness of the predicted clinical class.

The live RAG test checks the response structure and accepts either a grounded answer or an appropriate fallback. It does not require identical generated text across runs.

### Recorded local results

- Default integration run: **11 passed, 1 skipped**.
- Live integration run (`RUN_LIVE_LLM_TESTS=1`): **12 passed**.
- Historical live integration results plus updated component counts: **327 passes** across separate recorded runs (315 component tests and 12 earlier live integration tests). The system integration suite was not rerun after the storage changes in the evidence available here.

These are separate recorded runs, not a single coverage measurement or a single pytest invocation.

## 4. Test coverage

The MS5 GitHub Actions jobs measure line coverage with pytest-cov. Each percentage below identifies the code included in its denominator.

| Scope | Recorded measurement | Enforced CI minimum |
| --- | --- | ---: |
| Backend | 93.22% | 70% |
| Online RAG API | 56/56 lines, 100% | 70% |
| Offline RAG indexing (`rag/`) | Unmeasured | No dedicated job |
| Vision serving (`main.py`, `model.py`, `resnet.py`) | 148/148 lines, 100% | 70% |
| Full Vision report including training and preprocessing | 610/1,115 lines, 54.71% | 50% |
| Frontend | 83.20% | 70% |

All measured coverage gates passed in the recorded MS5 component
test runs. These results were collected separately rather than
through a single combined test invocation.

The RAG API and Vision figures come from the December 11 run on commit `e1e8b6d`, before the new release checks. The Vision report recorded zero coverage for `audit_groups.py`, `prepare_pipeline.py` and `run_grouped_experiments.py`. The training loop and CLI in `train.py` contributed to its 47% coverage. The cloud pipeline steps in `pipelines/steps.py` recorded 31%. Offline RAG ingestion, semantic chunking, embedding and index loading still lack a dedicated unit suite. [RAG API run](https://github.com/yvonneqiu233/AC215_noname/actions/runs/48883123472/job/150329672582) · [Vision run](https://github.com/yvonneqiu233/AC215_noname/actions/runs/48883123472/job/150329673044)

### Vision model release tests

`vision/tests/test_release.py` exercises the inclusive validation macro-F1 floor of 0.75, invalid scores, unsuccessful jobs, mismatched dataset and checkpoint hashes, and stale production predictions. The test split is reserved for reporting. Run these checks from the repository root with `PYTHONPATH=vision python3 -m unittest discover -s vision/tests -p test_release.py -v`. The production workflow uploads its accepted model identity as `approved-vision-model`. After rollout it calls the internal Vision service with a synthetic image and saves the response as `deployed-vision-prediction`. [MS5 release workflow](../README.md#ms5-vision-model-release)

Local verification on December 12 used Python 3.13 and a CPU. All 83 Vision tests passed, including five new release tests. An 80-image sample (20 per class, with the existing group IDs) passed preparation and packaging. The cloud training entry point ran locally for one epoch using filesystem-backed substitutes for GCS transfers. It wrote a checkpoint and completion record. The gate rejected its validation macro-F1 of 0.2361. This run exercises failure handling on a small sample. The historical Vertex checkpoint passed the same gate with validation macro-F1 0.7836. A local FastAPI `/predict` request returned HTTP 200, and its model version, file SHA-256 and dataset identity matched the approved release. Subsequent cloud verification succeeded on commit `2612e29`.
The workflow detected previously unapproved training inputs,
submitted a new Vertex AI training job, retrieved the completed
checkpoint, passed the model approval gate, and successfully
deployed the approved model to GKE.

[Successful MS5 workflow](https://github.com/yvonneqiu233/AC215_noname/actions/runs/49061297855)

## 5. Continuous integration

GitHub Actions workflows are stored in `.github/workflows/`. Each component workflow is independently triggered by pushes or pull requests affecting its component or workflow configuration, and supports manual dispatch. The system integration workflow runs on every pull request. It also runs on selected pushes and is called by the production deployment workflow.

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

### Automated deployment and model release

`deploy-gke.yml` orchestrates the four reusable component workflows
and the system integration workflow before resolving an approved
Vision checkpoint.

The model release stage retrains when committed training inputs
change and no corresponding approved checkpoint exists. A candidate
must achieve validation macro-F1 of at least 0.75 and pass artifact
integrity checks before production images are built.

The four production images are built in parallel, tagged with the
Git commit SHA, and pushed to Artifact Registry. GitHub Actions
authenticates through Workload Identity Federation.

The deployment job updates the GKE Deployments, waits for successful
rollouts, checks public frontend health, and verifies the served
Vision model version, checkpoint SHA-256 and dataset identity.

The earlier automated GKE deployment succeeded on commit `e1e8b6d`.
The expanded Vision release workflow was successfully verified
on commit `2612e29`. All four production deployments were ready,
running images tagged with the corresponding commit SHA.
The public frontend health check and manual application smoke
tests also succeeded.

Documentation-only and evidence-only pushes do not trigger automatic
production deployment.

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

- [Successful ML retraining and CD workflow](../evidence/ms5/MS5_ML_CD_workflow_success.png)
- [Final Kubernetes deployments](../evidence/ms5/MS5_final_deployments.txt)
- [Final running Pods](../evidence/ms5/MS5_final_pods.txt)
- [Final deployed image versions](../evidence/ms5/MS5_final_images.txt)
- [Final public health check](../evidence/ms5/MS5_final_public_health.txt)

## Personalized check-in context tests

**CI verification update — December 1, 2026 (ET):** The GitHub Actions run for
commit `5b4735dc5035b5879546e178edeeecd5c750bd32` completed with **207 backend tests
passed** and **93.16% backend coverage**. All **21 cases** in
`test_health_context.py` passed; `health_context.py` had **100% line coverage**.
This supersedes the earlier local-only verification limitations recorded below.
The 207 cases include the team's existing tests and the 50 newly added backend
cases; they are not all new tests. Frontend and System Integration CI also
succeeded for this commit. These statuses do not establish that the opt-in live
personalized Gemini test ran.

Screenshots were captured directly from GitHub Actions in Chrome on December 1,
2026 (ET), without altering the displayed results:

| Evidence | What it shows |
|---|---|
| [Commit CI status](../evidence/MS4_personalized_commit_ci_success.png) | Commit `5b4735d` and all three successful checks |
| [Health context tests](../evidence/MS4_personalized_health_context_tests.png) | All 21 health-context cases marked PASSED |
| [Record comparison and summary tests](../evidence/MS4_personalized_record_comparison_tests.png) | 12 comparison cases and 7 fallback-summary cases marked PASSED |
| [Backend coverage and test summary](../evidence/MS4_personalized_backend_ci_coverage.png) | 207 passed, 93.16% overall coverage, 100% for `health_context.py` |

Sources: [backend job and logs](https://github.com/yvonneqiu233/AC215_noname/actions/runs/46701933089/job/142837539361),
[frontend job](https://github.com/yvonneqiu233/AC215_noname/actions/runs/46701933289/job/142837541934),
and [system integration job](https://github.com/yvonneqiu233/AC215_noname/actions/runs/46701932854/job/142837538346).
The backend tests combine unit checks and API/component integration checks with
temporary SQLite and mocked external services. Coverage describes executed code,
not real Gemini answer quality or clinical accuracy.

The personalized-answer change adds `backend/tests/test_health_context.py` for
SQLite selection, puppy isolation, date/record limits, text truncation, missing
and invalid image metadata, context propagation through all RAG stages, medical
evidence requirements, prompt construction, explicit database errors and ID
validation. Existing non-personalized tests continue to exercise backward
compatibility. Frontend tests now check the selected puppy ID and context display.
These tests run in the existing backend/frontend CI jobs; no separate workflow
is required.

`test_live_personalized_summary` in the integration suite is opt-in with
`RUN_LIVE_LLM_TESTS=1`. It creates a synthetic record, attaches an image through
Vision, and checks that a real Gemini summary cites the record and reports its
saved model label. It requires a compatible configured Gemini model and valid
credentials. Default integration CI skips both live Gemini cases. Historical
counts and coverage above predate this change.

Run from the repository root after rebuilding the backend and frontend:

```bash
(cd backend && uv sync --locked --python 3.11 && uv run --no-sync pytest -q --cov=. --cov-report=term-missing)
(cd app && uv sync --locked --python 3.13 && uv run --no-sync pytest -q --cov=. --cov-report=term-missing)
RUN_LIVE_LLM_TESTS=1 uv run --project backend pytest tests/integration/test_system.py -k personalized -v
```

The live test writes synthetic records/images to the running application's store.
It tests real service integration, not clinical correctness or browser automation.
The new code has not yet been verified with a live personalized Gemini request.


Local verification for this change: all 32 frontend component tests passed.
A separate in-memory SQLite smoke check exercised the production context query
with a minimal SQLite adapter (not the Cloud SQL connector), including isolation,
ordering, date/record bounds, note truncation and saved labels. Modified Python
files passed syntax checks and `git diff --check` passed. Full backend pytest and
new coverage measurement were unverified locally at that time: the available environment lacked
required packages and network DNS prevented locked dependency installation.
The new tests are included in the source tree for execution in the existing CI
configuration; the subsequent successful CI run is documented at the start of this section.


Partial-answer regression tests: `tests/test_record_summary.py` covers exact saved
labels, conflicting observations, unavailable predictions, bounded scope and note
escaping. All seven standalone tests passed locally. Endpoint regression tests in
`test_health_context.py` additionally check evidence and faithfulness failures keep
the record summary without exposing a rejected generated answer; these subsequently
passed in CI as documented above. Frontend tests cover the partial
answer caption. No live personalized Gemini success is claimed by these tests.


### Browser observations, December 1, 2026 (ET)

Three questions were manually submitted through the running Streamlit UI: appetite
and activity trends, owner/model stool comparisons, and reference-based monitoring
for stool changes. All returned answers. Trend synthesis was present but added
unrequested reference-availability commentary. Comparison reproduced a misleading
contrast between legacy Formed and Normal. The monitoring answer repeated general
checklists and used record IDs as numeric veterinary citations despite only two
sources. These observations motivated updated prompt instructions and deterministic
citation ID validation with one regeneration attempt.

The ten standalone citation tests and seven record-summary tests passed locally.
Endpoint retry/fallback tests were added to `test_health_context.py` but the full
backend suite remains unverified in this environment. Post-change live behavior
requires a backend rebuild; Docker socket access was denied to the assistant, so
these browser observations describe the running version before the latest fixes.


### Post-rebuild browser retest, December 1, 2026 (ET)

After the user rebuilt the backend, the same three questions were submitted again
through Streamlit. All returned generated answers. In this run, personal-record
citations consistently used `[Record 4]`, `[Record 5]`, `[Record 6] and the medical
answer used veterinary citations `[1]` and `[2]`. The comparison correctly identified
Unknown as a missing owner assessment and no longer called Formed/Normal a contrast,
but did not explicitly explain their equivalence. Purely descriptive answers no
longer added the previous unrequested medical disclaimer.

Remaining qualitative issues: daily detail repeated the trend conclusion; the
monitoring answer still repeated a broad reference checklist. Its phrases
"consistent reductions" and "fluctuated" overstated what unchanged categorical
levels and the supplied label sequence establish. It also characterized a recorded
weight difference as "slight" without a defined clinical threshold. These are
observed limitations, not a claim that response quality is fully resolved. Each
question was tested once after the rebuild; this is not a robustness evaluation.
### Code-computed record comparisons (December 1, 2026)

Run the isolated, cloud-independent checks from `backend/`:

```bash
python -m pytest -q tests/test_record_changes.py tests/test_citations.py tests/test_record_summary.py
```

Result in the development environment: **29 passed**, including 12 new comparison
cases. They cover the three-record example (unchanged Reduced categories, exact
weight difference of -0.13 kg, missing date and latest owner/model disagreement),
intermediate changes hidden by matching endpoints, same-day records, invalid or
missing weights, legacy aliases, missing/unknown categories, failed image analysis
and empty history. The existing API propagation test now also checks that computed
comparisons reach generation and both evaluation stages; that API test remains
unrun locally because the full backend dependencies are unavailable.

These checks validate computed facts, not generated answer quality. A backend
rebuild and live UI retest are still required for this change. The previously
recorded browser results above predate the computed comparisons.

#### MS5 follow-up verification

Subsequent MS5 testing verified the deterministic health context
implementation, record-summary fallback and frontend presentation.

- Targeted backend regression tests: 55 passed.
- Full backend suite: 211 passed, 93.22% coverage.
- Frontend suite: 37 passed, 83.20% coverage.
- `health_context.py`: 100% line coverage.

Weight differences and categorical comparisons are computed in Python
before LLM generation. The frontend displays the computed values
directly rather than relying on the LLM to reproduce numerical
calculations.

These tests verify computation, API propagation and UI behavior,
not clinical correctness. Production personalized-answer behavior
requires a separate live smoke test.
