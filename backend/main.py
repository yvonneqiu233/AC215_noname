"""Persist puppy observations and coordinate the RAG and Vision services.

SQLite rows and uploaded photographs live under runtime/, which Compose mounts
as a named volume. The backend owns these records; model services only compute
results. The prototype identifies puppies by ID and has no authentication layer.
"""
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
import sqlite3
import os
import requests
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, File, UploadFile
import hashlib
import json
import uuid
from fastapi.responses import FileResponse
from llm import generate_answer
from retrieval_guard import evaluate_evidence
from faithfulness_guard import evaluate_faithfulness
import google.auth.transport.requests
import google.oauth2.id_token
import time

# 1. LOCAL PERSISTENT STORAGE
# __file__ is this Python file; runtime/ sits next to it.
# Locally: backend/runtime/pawguide.db. In Docker: /app/runtime/pawguide.db.
# Docker Compose mounts a named volume at /app/runtime so restarting/removing
# the container (without removing volumes) preserves records and image files.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "runtime"
DB_PATH = DATA_DIR / "pawguide.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Construct the backend web server.
app = FastAPI(
    title="PawGuide API",
    version="0.1.0",
    description="Backend API for puppy health monitoring"
)

# A context manager ensures that each SQLite connection is committed on success,
# rolled back when an exception occurs, and always closed.
@contextmanager
def db_connection():
    """Give each operation a connection and commit or roll back its transaction."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        # SQLite requires foreign-key enforcement to be enabled per connection.
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


# 2. DATABASE SCHEMA
# "IF NOT EXISTS" makes it safe to run again when the service restarts.
# checkins stores longitudinal health observations for a puppy.
# checkin_images stores at most one uploaded image per record, plus model output.
# The image itself is kept on disk, not inside a database BLOB.
def initialize_database():
    """Create missing tables on startup; this is not a schema migration system."""
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                puppy_id TEXT NOT NULL,
                observation_date TEXT NOT NULL,
                age_weeks INTEGER,
                weight_kg REAL,
                appetite TEXT,
                activity TEXT,
                stool_consistency TEXT,
                notes TEXT
            )
        """)
        # UNIQUE(record_id) enforces at most one image per check-in, including
        # concurrent uploads that both pass the initial existence check.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkin_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id INTEGER NOT NULL UNIQUE,
                image_filename TEXT NOT NULL,
                image_sha256 TEXT,
                analysis_status TEXT NOT NULL,
                predicted_label TEXT,
                class_probabilities TEXT,
                model_mode TEXT,
                model_version TEXT,
                notice TEXT,
                FOREIGN KEY (record_id)
                    REFERENCES checkins(id)
            )
        """)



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
    """Save an observation and return its ID for a subsequent image upload."""
    with db_connection() as conn:
        cursor = conn.execute("""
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
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record.puppy_id,
            record.observation_date.isoformat(),
            record.age_weeks,
            record.weight_kg,
            record.appetite,
            record.activity,
            record.stool_consistency,
            record.notes
        ))

        record_id = cursor.lastrowid

    return {
        "status": "saved",
        "record_id": record_id,
        "puppy_id": record.puppy_id
    }

# retrieve puppy's health history
# GET /records/{puppy_id} returns the puppy's time-ordered records.
# A LEFT JOIN keeps check-ins even if they have no uploaded photograph.
@app.get("/records/{puppy_id}")
def get_records(puppy_id: str):
    """Return newest-first observations with optional saved image analysis."""
    # LEFT JOIN preserves check-ins without an attached photograph.
    with db_connection() as conn:
        rows = conn.execute("""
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
            WHERE c.puppy_id = ?
            ORDER BY c.observation_date DESC, c.id DESC
        """, (puppy_id,)).fetchall()

    records = [dict(row) for row in rows]

    # Probabilities are stored as JSON text in SQLite but exposed as JSON objects.
    for record in records:
        if record["class_probabilities"]:
            record["class_probabilities"] = json.loads(
                record["class_probabilities"]
            )

    return {
        "puppy_id": puppy_id,
        "records": records
    }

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
        result = run_rag_workflow(request, quality)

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


def run_rag_workflow(request: AskRequest, quality: dict):
    """Retrieve, judge, optionally retry, then generate an answer.

    The quality dictionary is shared with the endpoint wrapper
    so that monitoring signals can be updated during execution.
    """

    def retrieve(top_k: int) -> list[dict]:
        try:
            response = requests.post(
                f"{RAG_API_URL.rstrip('/')}/retrieve",
                json={
                    "query": request.question,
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
                raise ValueError("Results must be a list.")

            for passage in passages:
                if not isinstance(passage, dict):
                    raise ValueError("Invalid passage.")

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

    if not passages:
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
        judgment = evaluate_evidence(request.question, passages)

    except Exception as exc:
        logging.exception("Evidence evaluation failed")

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
                    request.question, passages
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

    if not relevant_passages:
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
            request.question, relevant_passages
        )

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
        )

    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="Faithfulness evaluation unavailable",
        ) from exc

    # Record the faithfulness judgment before replacing the answer.
    quality["faithful"] = faithfulness["faithful"]

    # Keep the raw answer for offline evaluation.
    raw_answer = answer

    # Log evaluation details locally, not in the public API.
    if os.getenv("ENABLE_RAG_EVAL_LOGGING", "false").lower() == "true":
        try:
            EVAL_LOG_PATH.parent.mkdir(
                parents=True, exist_ok=True
            )

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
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
    file: UploadFile = File(...)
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

IMAGE_DIR = DATA_DIR / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

# 6. LINKED PHOTO + MODEL PREDICTION (PERSISTED)
# POST /records/{record_id}/image is the endpoint used to attach an image to
# an existing check-in, classify it, and persist BOTH the image and result.
@app.post("/records/{record_id}/image")
def upload_record_image(
    record_id: int,
    file: UploadFile = File(...)
):
    """Validate, classify, and attach one photograph to an existing check-in.

    The Vision service validates image contents before any permanent write. File
    storage and SQLite are separate resources, so a failed database insert removes
    the new file to avoid leaving an orphan photograph.
    """
    # 1. Verify the check-in exists
    with db_connection() as conn:
        checkin = conn.execute(
            "SELECT id FROM checkins WHERE id = ?",
            (record_id,)
        ).fetchone()

        existing = conn.execute(
            "SELECT id FROM checkin_images WHERE record_id = ?",
            (record_id,)
        ).fetchone()

    if checkin is None:
        raise HTTPException(404, "Check-in not found")

    if existing is not None:
        raise HTTPException(
            409,
            "This check-in already has an image"
        )

    # 2. Read the uploaded file
    try:
        raw = file.file.read(MAX_IMAGE_BYTES + 1)
    finally:
        file.file.close()

    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds 10 MiB")

    if not raw:
        raise HTTPException(422, "Empty image")

    # 3. Send image to vision API for validation and analysis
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

    # 4. Choose an extension from validated bytes, not the client-supplied name.
    if raw.startswith(b"\xff\xd8\xff"):
        extension = ".jpg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        extension = ".png"
    elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        extension = ".webp"
    else:
        raise HTTPException(422, "Unsupported image format")

    # 5. A generated filename avoids user-controlled paths and name collisions.
    filename = f"{uuid.uuid4().hex}{extension}"
    destination = IMAGE_DIR / filename
    destination.write_bytes(raw)

    # 6. Link image and analysis to check-in
    try:
        with db_connection() as conn:
            conn.execute("""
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
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                record_id,
                filename,
                hashlib.sha256(raw).hexdigest(),
                status,
                result.get("predicted_label"),
                json.dumps(
                    result.get("class_probabilities", {})
                ),
                result.get("model_mode"),
                result.get("model_version"),
                result.get("notice")
            ))

    except sqlite3.IntegrityError as exc:
        # A competing upload may have inserted the unique record_id first.
        destination.unlink(missing_ok=True)
        raise HTTPException(
            409,
            "Image already exists for this check-in"
        ) from exc

    except Exception:
        destination.unlink(missing_ok=True)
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
    """Serve the saved image by record ID, using the filename stored in SQLite."""
    with db_connection() as conn:
        row = conn.execute("""
            SELECT image_filename
            FROM checkin_images
            WHERE record_id = ?
        """, (record_id,)).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="No image associated with this check-in"
        )

    image_path = IMAGE_DIR / row["image_filename"]

    if not image_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Image file not found"
        )

    return FileResponse(image_path)

