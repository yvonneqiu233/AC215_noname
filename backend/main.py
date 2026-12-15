"""Persist puppy observations and coordinate RAG and Vision services.

Local development uses SQLite and local image storage.
Cloud Run uses Cloud SQL PostgreSQL and Google Cloud Storage.
The backend owns these records; model services only compute results.
The prototype identifies puppies by ID and has no authentication layer.
"""
import asyncio
import hashlib
import json
import os
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager, suppress
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Annotated

import google.auth.transport.requests
import google.oauth2.id_token
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from avatars import router as avatar_router
from database import (
    DATABASE_BACKEND,
    db_connection,
    execute_sql,
    fetch_all,
    fetch_one,
    initialize_database,
)
from demo import require_writable_journal
from faithfulness_guard import evaluate_faithfulness
from health_context import (
    citation_errors,
    load_health_context,
    record_summary_fallback,
    retrieval_query,
)
from llm import generate_answer
from retrieval_guard import evaluate_evidence
from storage import (
    delete_image,
    get_image,
    save_image,
)

# 1. LOCAL PERSISTENT STORAGE
# __file__ is this Python file; runtime/ sits next to it.
# Locally: backend/runtime/pawguide.db. In Docker: /app/runtime/pawguide.db.
# Docker Compose mounts a named volume at /app/runtime so restarting/removing
# the container (without removing volumes) preserves records and image files.

def clean_deleted_photo(filename):
    # Storage deletion is idempotent. Multiple pods may process the same filename.
    try:
        delete_image(filename)
        with db_connection() as conn:
            execute_sql(conn, "DELETE FROM pending_image_deletions WHERE image_filename = :filename",
                        {"filename": filename})
    except Exception:
        logger.exception("Photo cleanup pending for %s", filename)


def retry_photo_deletions():
    with db_connection() as conn:
        pending = fetch_all(conn, "SELECT image_filename FROM pending_image_deletions")
    for row in pending:
        clean_deleted_photo(row["image_filename"])


async def photo_cleanup_loop():
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.to_thread(retry_photo_deletions)
        except Exception:
            logger.exception("Could not read pending photo deletions")


@asynccontextmanager
async def lifespan(app):
    worker = asyncio.create_task(photo_cleanup_loop())
    try:
        yield
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


# Construct the backend web server.
app = FastAPI(
    lifespan=lifespan,
    title="PawGuide API",
    version="0.1.0",
    description="Backend API for puppy health monitoring"
)

app.include_router(avatar_router)

# A context manager ensures that each SQLite connection is committed on success,
# rolled back when an exception occurs, and always closed.


# 2. DATABASE SCHEMA
# "IF NOT EXISTS" makes it safe to run again when the service restarts.
# checkins stores longitudinal health observations for a puppy.
# checkin_images stores at most one uploaded image per record, plus model output.
# The image itself is kept on disk, not inside a database BLOB

initialize_database()

# 3. REQUEST VALIDATION
# Pydantic checks JSON structure and constraints before the endpoint runs.
# For example, age_weeks must be >= 1 and weight_kg must be > 0 when supplied.
class CheckIn(BaseModel):
    """Validate observation input; None means an optional measurement is unknown."""
    puppy_id: str = Field(min_length=1)
    observation_date: date
    age_weeks: int | None = Field(default=None, ge=1)
    weight_kg: float | None = Field(default=None, gt=0)

    appetite: str = "Unknown"
    activity: str = "Unknown"
    stool_consistency: str = "Unknown"
    notes: str = ""

# confirm backend is running
@app.get("/health")
def health():
    """Report that this API is serving requests, without probing model services."""
    return {
        "status": "ok",
        "service": "pawguide-backend"
    }

# save puppy's daily health record
# POST /records accepts one CheckIn JSON object and inserts it into SQLite.
# HTTP 201 indicates a new resource was created.

@app.post("/records", status_code=201)
def create_record(record: CheckIn):
    """Save an observation and return its record ID."""
    require_writable_journal(record.puppy_id)

    with db_connection() as conn:
        row = fetch_one(
            conn,
            """
            INSERT INTO checkins (
                puppy_id,
                observation_date,
                age_weeks,
                weight_kg,
                appetite,
                activity,
                stool_consistency,
                notes
            )
            VALUES (
                :puppy_id,
                :observation_date,
                :age_weeks,
                :weight_kg,
                :appetite,
                :activity,
                :stool_consistency,
                :notes
            )
            RETURNING id
            """,
            {
                "puppy_id": record.puppy_id,
                "observation_date": record.observation_date.isoformat(),
                "age_weeks": record.age_weeks,
                "weight_kg": record.weight_kg,
                "appetite": record.appetite,
                "activity": record.activity,
                "stool_consistency": record.stool_consistency,
                "notes": record.notes,
            },
        )

        record_id = row["id"]

    return {
        "status": "saved",
        "record_id": record_id,
        "puppy_id": record.puppy_id,
    }


# retrieve puppy's health history
# GET /records/{puppy_id} returns the puppy's time-ordered records.
# A LEFT JOIN keeps check-ins even if they have no uploaded photograph.

@app.get("/records/{puppy_id}")
def get_records(puppy_id: str):
    """Return newest-first observations with optional image analysis."""

    with db_connection() as conn:
        records = fetch_all(
            conn,
            """
            SELECT
                c.*,
                i.analysis_status,
                i.predicted_label,
                i.class_probabilities,
                i.model_mode,
                i.model_version,
                i.notice AS image_notice,
                CASE
                    WHEN i.id IS NOT NULL THEN 1
                    ELSE 0
                END AS has_image
            FROM checkins c
            LEFT JOIN checkin_images i
                ON c.id = i.record_id
            WHERE c.puppy_id = :puppy_id
            ORDER BY c.observation_date DESC, c.id DESC
            """,
            {"puppy_id": puppy_id},
        )

    # Convert stored JSON text into JSON objects.
    for record in records:
        if record["class_probabilities"]:
            record["class_probabilities"] = json.loads(
                record["class_probabilities"]
            )

    return {
        "puppy_id": puppy_id,
        "records": records,
    }


@app.delete("/puppies/{puppy_id}/records/{record_id}", status_code=204)
def delete_checkin(puppy_id: str, record_id: int):
    """Delete one check-in and its optional photograph."""
    require_writable_journal(puppy_id)
    params = {"puppy_id": puppy_id, "record_id": record_id}
    with db_connection() as conn:
        # Serialize attachment changes before reading the file name.
        query = "SELECT id FROM checkins WHERE id = :record_id AND puppy_id = :puppy_id"
        if DATABASE_BACKEND == "sqlite":
            conn.execute("BEGIN IMMEDIATE")
        else:
            query += " FOR UPDATE"
        if fetch_one(conn, query, params) is None:
            raise HTTPException(404, "Check-in not found")
        image = fetch_one(conn, "SELECT image_filename FROM checkin_images WHERE record_id = :record_id", params)
        execute_sql(conn, "DELETE FROM checkin_images WHERE record_id = :record_id", params)
        execute_sql(conn, "DELETE FROM checkins WHERE id = :record_id AND puppy_id = :puppy_id", params)
        if image:
            execute_sql(conn, "INSERT INTO pending_image_deletions (image_filename) VALUES (:image_filename)", image)
    if image:
        clean_deleted_photo(image["image_filename"])
    return Response(status_code=204)


# 4. RAG INTEGRATION
# The backend is an API gateway. It does NOT perform embedding or vector search.
# Docker Compose sets RAG_API_URL=http://rag-api:8001; localhost is the fallback
# for running the backend outside Docker.
RAG_API_URL = os.getenv(
    "RAG_API_URL",
    "http://localhost:8001"
)
# Enable authentication when calling the private Cloud Run RAG API.
# Local Docker Compose does not require this authentication.
RAG_AUTH_ENABLED = os.getenv(
    "RAG_AUTH_ENABLED", "false"
).lower() == "true"


def get_rag_auth_headers():
    """Generate an identity token for private Cloud Run requests."""

    if not RAG_AUTH_ENABLED:
        return {}

    auth_request = google.auth.transport.requests.Request()

    token = google.oauth2.id_token.fetch_id_token(
        auth_request,
        RAG_API_URL.rstrip("/"),
    )

    return {
        "Authorization": f"Bearer {token}"
    }
# The incoming frontend payload uses "question", whereas RAG expects "query".
# top_k limits the maximum number of retrieved passages (1 through 20).
class AskRequest(BaseModel):
    """Bound the number of source passages requested from the retrieval API."""
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)
    puppy_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

# POST /ask forwards the question to RAG API POST /retrieve.
# The returned passages include source/page/text/distance supplied by RAG.
import logging

logger = logging.getLogger(__name__)

EVAL_LOG_PATH = Path(
    os.getenv("EVAL_LOG_PATH", "/app/runtime/rag_evaluation.jsonl")
)

def log_rag_quality(quality: dict, started_at: float):
    """Emit one structured quality event for each RAG request.

    Cloud Run automatically collects JSON written to stdout
    and makes it available in Cloud Logging.
    """

    # Measure the complete RAG workflow duration in milliseconds.
    quality["latency_ms"] = round(
        (time.perf_counter() - started_at) * 1000,
        2,
    )

    # Write structured JSON to stdout rather than a local file.
    print(json.dumps(quality), flush=True)


@app.post("/ask")
def ask_pawguide(request: AskRequest):
    """Handle a RAG request and monitor its final quality outcome."""

    started_at = time.perf_counter()

    # Keep monitoring state local to each request.
    # None means that the corresponding gate was not evaluated.
    quality = {
        "severity": "INFO",
        "event": "rag_quality",
        "requested_top_k": request.top_k,
        "initial_evidence_sufficient": None,
        "final_evidence_sufficient": None,
        "retry_performed": False,
        "faithful": None,
        "fallback_used": False,
        "outcome": "pending",
        "http_status": 500,
    }

    try:
        # Execute the existing RAG workflow.
        health_context = None
        if request.puppy_id is not None:
            try:
                health_context = load_health_context(request.puppy_id)
            except Exception as exc:
                raise HTTPException(status_code=503, detail="Health records unavailable") from exc
        if health_context is None:
            result = run_rag_workflow(request, quality)
        else:
            result = run_rag_workflow(request, quality, health_context)
            result["health_context"] = health_context
            if quality["fallback_used"] and health_context["records"]:
                result["answer"] = record_summary_fallback(health_context)
                result["answer_mode"] = "record_summary_fallback"
                # Keep the failed gate outcome; a partial summary is not a medical success.
                quality["record_summary_returned"] = True

        quality["http_status"] = 200

        return result

    except HTTPException as exc:
        # Preserve the existing API error response.
        quality["http_status"] = exc.status_code
        quality["severity"] = "ERROR"
        quality["outcome"] = "service_error"

        raise

    except Exception:
        # Record unexpected application failures.
        quality["severity"] = "ERROR"
        quality["outcome"] = "internal_error"

        raise

    finally:
        # Emit a terminal quality event for successful requests,
        # early returns, and application failures.
        log_rag_quality(quality, started_at)


def run_rag_workflow(request: AskRequest, quality: dict, health_context: dict | None = None):
    """Retrieve, judge, optionally retry, then generate an answer.

    The quality dictionary is shared with the endpoint wrapper
    so that monitoring signals can be updated during execution.
    """

    context_args = {"health_context": health_context} if health_context is not None else {}
    has_records = bool(health_context and health_context["records"])

    def retrieve(top_k: int) -> list[dict]:
        try:
            response = requests.post(
                f"{RAG_API_URL.rstrip('/')}/retrieve",
                json={
                    "query": retrieval_query(request.question, health_context),
                    "top_k": top_k,
                },
                headers=get_rag_auth_headers(),
                timeout=60,
            )

            response.raise_for_status()

        except requests.RequestException as exc:
            raise HTTPException(
                status_code=503,
                detail="RAG service unavailable",
            ) from exc

        try:
            passages = response.json()["results"]

            if not isinstance(passages, list):
                raise ValueError("Results must be a list.")  # noqa: TRY004

            for passage in passages:
                if not isinstance(passage, dict):
                    raise ValueError("Invalid passage.")  # noqa: TRY004

                for field in ("source", "page", "text"):
                    if field not in passage:
                        raise ValueError(f"Missing field: {field}")

            return passages

        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(
                status_code=502,
                detail="Invalid RAG response",
            ) from exc

    # 1. Initial retrieval
    passages = retrieve(request.top_k)
    retry_performed = False
    evaluations = []

    if not passages and not has_records:
        # No retrieved evidence means the evidence gate has failed.
        quality["initial_evidence_sufficient"] = False
        quality["final_evidence_sufficient"] = False
        quality["fallback_used"] = True
        quality["outcome"] = "empty_retrieval"
        return {
            "question": request.question,
            "answer": "No relevant reference passages were found.",
            "passages": [],
            "retrieval_evaluation": {
                "evidence_sufficient": False,
                "retry_performed": False,
                "evaluations": [],
            },
        }

    # 2. Evaluate initial evidence
    try:
        judgment = evaluate_evidence(request.question, passages, **context_args)

    except Exception as exc:
        logger.exception("Evidence evaluation failed")

        raise HTTPException(
            status_code=503,
            detail="Evidence evaluation unavailable",
        ) from exc

    evaluations.append({
        "round": 1,
        "top_k": len(passages),
        **judgment,
    })
    # Record the initial evidence sufficiency judgment.
    quality["initial_evidence_sufficient"] = judgment[
        "evidence_sufficient"
    ]

    # The initial judgment remains final unless retrieval is retried.
    quality["final_evidence_sufficient"] = judgment[
        "evidence_sufficient"
    ]

    # 3. Retry retrieval once if evidence is insufficient

    # 3. Retry retrieval once if evidence is insufficient
    if not judgment["evidence_sufficient"]:
        retry_k = min(20, max(8, request.top_k))

        if retry_k > request.top_k:
            retry_performed = True

            # Record the retry attempt before calling the RAG service.
            quality["retry_performed"] = True

            # The final judgment is unknown until retry completes.
            quality["final_evidence_sufficient"] = None

            passages = retrieve(retry_k)

            try:
                judgment = evaluate_evidence(
                    request.question, passages, **context_args
                )

            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Evidence re-evaluation unavailable",
                ) from exc

            evaluations.append({
                "round": 2,
                "top_k": len(passages),
                **judgment,
            })

            # Record the final judgment after re-evaluation.
            quality["final_evidence_sufficient"] = judgment[
                "evidence_sufficient"
            ]


    evaluation_result = {
        "evidence_sufficient": judgment["evidence_sufficient"],
        "retry_performed": retry_performed,
        "evaluations": evaluations,
    }

    # 4. Do not generate an unsupported medical answer
    # 4. Do not generate an unsupported medical answer
    if not judgment["evidence_sufficient"]:
        # Record the final evidence gate failure and safe fallback.
        quality["fallback_used"] = True
        quality["outcome"] = "insufficient_evidence"

        return {
            "question": request.question,
            "answer": (
                "I couldn't find enough reliable supporting "
                "information in the available veterinary references "
                "to answer this question confidently. "
                "Please consult a veterinarian for guidance, "
                "especially if your dog has urgent symptoms."
            ),
            "passages": passages,
            "retrieval_evaluation": evaluation_result,
        }

    # 5. Generate answer using the validated evidence
    # Only include passages judged relevant to the question.
    relevant_passages = [
        passage
        for passage, score in zip(
            passages, judgment["relevance_scores"]
        )
        if score >= 1
    ]

    record_only_answer = (has_records and judgment.get("requires_medical_evidence") is False)
    if not relevant_passages and not record_only_answer:
        # No usable passages remain after relevance filtering.
        quality["fallback_used"] = True
        quality["outcome"] = "no_relevant_passages"

        return {
            "question": request.question,
            "answer": (
                "No sufficiently relevant veterinary "
                "reference passages were identified."
            ),
            "passages": [],
            "retrieval_evaluation": evaluation_result,
        }

    try:
        answer = generate_answer(
            request.question, relevant_passages, **context_args
        )
        invalid_citations = citation_errors(answer, len(relevant_passages), health_context)
        if invalid_citations:
            # One bounded regeneration; never guess what a malformed citation meant.
            answer = generate_answer(
                request.question, relevant_passages,
                citation_feedback=invalid_citations, **context_args,
            )
            invalid_citations = citation_errors(answer, len(relevant_passages), health_context)

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="LLM generation unavailable",
        ) from exc

    # 6. Evaluate whether the generated answer is grounded in evidence.
    try:
        faithfulness = evaluate_faithfulness(
            request.question,
            answer,
            relevant_passages,
            **context_args,
        )
        if invalid_citations:
            faithfulness = {
                **faithfulness,
                "faithful": False,
                "unsupported_claims": faithfulness.get("unsupported_claims", []) + invalid_citations,
                "reason": "Citation ID validation failed after regeneration.",
            }

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Faithfulness evaluation unavailable",
        ) from exc

    # Record the faithfulness judgment before replacing the answer.
    quality["faithful"] = faithfulness["faithful"]

    # Keep the raw answer for offline evaluation.
    raw_answer = answer

    # Avoid persisting personal summaries in optional detailed evaluation logs.
    if health_context is None and os.getenv("ENABLE_RAG_EVAL_LOGGING", "false").lower() == "true":
        try:
            EVAL_LOG_PATH.parent.mkdir(
                parents=True, exist_ok=True
            )

            record = {
                "timestamp": datetime.now(UTC).isoformat(),
                "question": request.question,
                "raw_answer": raw_answer,
                "retrieval_evaluation": evaluation_result,
                "faithfulness_evaluation": faithfulness,
                "passages": relevant_passages,
            }

            with EVAL_LOG_PATH.open(
                "a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        except OSError:
            logger.exception("Could not write RAG evaluation log")


    # 7. Replace unsupported answers with a safe fallback.
    if not faithfulness["faithful"]:
        # The generated answer failed the faithfulness gate.
        quality["fallback_used"] = True
        quality["outcome"] = "unfaithful_answer"

        answer = (
            "I couldn't verify that the generated answer is fully "
            "supported by the available veterinary references. "
            "Please consult a veterinarian for reliable guidance."
        )

    else:
        # Both evidence and faithfulness gates have passed.
        quality["outcome"] = "success"

    return {
        "question": request.question,
        "answer": answer,
        "passages": relevant_passages,
        "retrieval_evaluation": evaluation_result,
        "faithfulness_evaluation": faithfulness,
    }



# 5. VISION INTEGRATION
# The trained ResNet18 model lives in a separate vision-api container.
# Our backend forwards image bytes; it does not run PyTorch inference itself.
VISION_API_URL = os.getenv(
    "VISION_API_URL",
    "http://localhost:8003"
)
# Authenticate requests to the private Cloud Run Vision API.
# Local Docker Compose does not require authentication.
VISION_AUTH_ENABLED = os.getenv(
    "VISION_AUTH_ENABLED", "false"
).lower() == "true"


def get_vision_auth_headers():
    """Return an ID token for the private Vision API."""

    if not VISION_AUTH_ENABLED:
        return {}

    try:
        auth_request = google.auth.transport.requests.Request()

        token = google.oauth2.id_token.fetch_id_token(
            auth_request,
            VISION_API_URL.rstrip("/"),
        )

        return {"Authorization": f"Bearer {token}"}

    except Exception as exc:
        logger.exception("Failed to authenticate to Vision API")

        raise HTTPException(
            status_code=503,
            detail="Vision service authentication unavailable",
        ) from exc

MAX_IMAGE_BYTES = 10 * 1024 * 1024


@app.post("/vision/predict")
def predict_stool_image(
    file: Annotated[UploadFile, File()]
    ):
    """Predict an uploaded image without saving a check-in or image file.

    Use a synchronous route because the upstream Vision request is blocking.
    FastAPI executes synchronous routes in a worker thread.
    """

    try:
        # Read one byte beyond the cap to detect oversized uploads
        # without loading an arbitrarily large file into memory.
        image_bytes = file.file.read(MAX_IMAGE_BYTES + 1)

        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds 10 MiB."
            )

        if not image_bytes:
            raise HTTPException(
                status_code=422,
                detail="Image is empty."
            )

        # Forward the image to the separate Vision API container.
        response = requests.post(
            f"{VISION_API_URL.rstrip('/')}/predict",
            files={
                "file": (
                    file.filename or "image",
                    image_bytes,
                    file.content_type or "application/octet-stream"
                )
            },
            headers=get_vision_auth_headers(),
            timeout=60
        )

        # Preserve validation errors from the upstream Vision API.
        if response.status_code in (413, 422):
            raise HTTPException(
                status_code=response.status_code,
                detail=response.text
            )

        response.raise_for_status()

        return response.json()

    # Handle malformed JSON before the broader RequestException.
    # JSONDecodeError inherits from both RequestException and ValueError.
    except requests.exceptions.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid vision response: {exc}"
        ) from exc

    # Network errors, timeouts, and upstream HTTP failures.
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Vision service unavailable: {exc}"
        ) from exc

    # Handle other invalid response values.
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid vision response: {exc}"
        ) from exc

    finally:
        # Close the underlying file using its synchronous interface.
        file.file.close()


# 6. LINKED PHOTO + MODEL PREDICTION (PERSISTED)
# POST /records/{record_id}/image is the endpoint used to attach an image to
# an existing check-in, classify it, and persist BOTH the image and result.

@app.post("/records/{record_id}/image")
def upload_record_image(
    record_id: int,
    file: Annotated[UploadFile, File()]
):
    """Validate, classify, and attach one image to a check-in."""

    # 1. Verify that the check-in exists.
    with db_connection() as conn:
        checkin = fetch_one(
            conn,
            "SELECT puppy_id FROM checkins WHERE id = :record_id",
            {"record_id": record_id},
        )

        existing = fetch_one(
            conn,
            """
            SELECT id
            FROM checkin_images
            WHERE record_id = :record_id
            """,
            {"record_id": record_id},
        )

    if checkin is None:
        raise HTTPException(404, "Check-in not found")

    require_writable_journal(checkin["puppy_id"])
    if existing is not None:
        raise HTTPException(
            409,
            "This check-in already has an image"
        )

    # 2. Read the uploaded file.
    try:
        raw = file.file.read(MAX_IMAGE_BYTES + 1)
    finally:
        file.file.close()

    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 10 MiB")

    if not raw:
        raise HTTPException(422, "Empty image")

    # 3. Send image to Vision API for validation and analysis.
    try:
        response = requests.post(
            f"{VISION_API_URL.rstrip('/')}/predict",
            files={
                "file": (
                    file.filename or "image",
                    raw,
                    file.content_type or "application/octet-stream",
                )
            },
            headers=get_vision_auth_headers(),
            timeout=60,
        )

    except requests.RequestException as exc:
        raise HTTPException(
            503,
            "Vision service unavailable"
        ) from exc

    if response.status_code in (413, 422):
        raise HTTPException(
            response.status_code,
            "Vision service rejected the image"
        )

    try:
        response.raise_for_status()
        result = response.json()

    except (requests.RequestException, ValueError) as exc:
        raise HTTPException(
            502,
            "Invalid vision service response"
        ) from exc

    if not isinstance(result, dict):
        raise HTTPException(502, "Invalid vision result")

    status = result.get("status")

    if status not in ("not_analyzed", "success"):
        raise HTTPException(
            502,
            "Unexpected vision analysis status"
        )

    # 4. Determine extension from validated image bytes.
    if raw.startswith(b"\xff\xd8\xff"):
        extension = ".jpg"

    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        extension = ".png"

    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        extension = ".webp"

    else:
        raise HTTPException(422, "Unsupported image format")

    # 5. Save image to local storage or GCS.
    filename = f"{uuid.uuid4().hex}{extension}"

    save_image(filename, raw)

    # 6. Link image and analysis to the check-in.
    try:
        with db_connection() as conn:
            execute_sql(
                conn,
                """
                INSERT INTO checkin_images (
                    record_id,
                    image_filename,
                    image_sha256,
                    analysis_status,
                    predicted_label,
                    class_probabilities,
                    model_mode,
                    model_version,
                    notice
                )
                VALUES (
                    :record_id,
                    :image_filename,
                    :image_sha256,
                    :analysis_status,
                    :predicted_label,
                    :class_probabilities,
                    :model_mode,
                    :model_version,
                    :notice
                )
                """,
                {
                    "record_id": record_id,
                    "image_filename": filename,
                    "image_sha256": hashlib.sha256(raw).hexdigest(),
                    "analysis_status": status,
                    "predicted_label": result.get("predicted_label"),
                    "class_probabilities": json.dumps(
                        result.get("class_probabilities", {})
                    ),
                    "model_mode": result.get("model_mode"),
                    "model_version": result.get("model_version"),
                    "notice": result.get("notice"),
                },
            )

    except (sqlite3.IntegrityError, IntegrityError) as exc:
        # Remove the newly saved image if the database rejects it.
        try:
            delete_image(filename)
        except Exception:
            logger.exception("Failed to clean up saved image")

        raise HTTPException(
            409,
            "Image already exists for this check-in"
        ) from exc

    except Exception:
        # Best-effort cleanup after other database failures.
        try:
            delete_image(filename)
        except Exception:
            logger.exception("Failed to clean up saved image")

        raise

    return {
        "record_id": record_id,
        "image_saved": True,
        "analysis": result
    }


# 7. IMAGE RETRIEVAL
# The frontend calls GET /records/{record_id}/image to show the original photo
# next to its stored classification in the Health History tab.

@app.get("/records/{record_id}/image")
def get_record_image(record_id: int):
    """Serve a saved image from local storage or GCS."""

    with db_connection() as conn:
        row = fetch_one(
            conn,
            """
            SELECT image_filename
            FROM checkin_images
            WHERE record_id = :record_id
            """,
            {"record_id": record_id},
        )

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="No image associated with this check-in",
        )

    try:
        image_bytes, content_type = get_image(
            row["image_filename"]
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Image file not found",
        ) from exc

    return Response(
        content=image_bytes,
        media_type=content_type,
    )
