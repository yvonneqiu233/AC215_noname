"""Persist puppy observations and coordinate the RAG and Vision services.

SQLite rows and uploaded photographs live under runtime/, which Compose mounts
as a named volume. The backend owns these records; model services only compute
results. The prototype identifies puppies by ID and has no authentication layer.
"""
from contextlib import contextmanager
from datetime import date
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

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "runtime"
DB_PATH = DATA_DIR / "pawguide.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="PawGuide API",
    version="0.1.0",
    description="Backend API for puppy health monitoring"
)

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


RAG_API_URL = os.getenv(
    "RAG_API_URL",
    "http://localhost:8001"
)


class AskRequest(BaseModel):
    """Bound the number of source passages requested from the retrieval API."""
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


@app.post("/ask")
def ask_pawguide(request: AskRequest):
    """Forward a question and return cited passages without generating an answer."""
    try:
        response = requests.post(
            f"{RAG_API_URL}/retrieve",
            json={
                "query": request.question,
                "top_k": request.top_k
            },
            timeout=60
        )

        response.raise_for_status()
        rag_result = response.json()

        return {
            "question": request.question,
            "passages": rag_result["results"]
        }

    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"RAG service unavailable: {exc}"
        )

    except (ValueError, KeyError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid RAG response: {exc}"
        )


# vision model integration
VISION_API_URL = os.getenv(
    "VISION_API_URL",
    "http://localhost:8003"
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024

@app.post("/vision/predict")
async def predict_stool_image(
    file: UploadFile = File(...)
    ):
    """Predict an uploaded image without saving a check-in or image file."""

    try:
        # Read one byte beyond the cap to detect an oversized upload without
        # loading an arbitrarily large request into memory.
        image_bytes = await file.read(MAX_IMAGE_BYTES + 1)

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

        response = requests.post(
            f"{VISION_API_URL}/predict",
            files={
                "file": (
                    file.filename or "image",
                    image_bytes,
                    file.content_type or "application/octet-stream"
                )
            },
            timeout=60
        )

        if response.status_code in (413, 422):
            raise HTTPException(
                status_code=response.status_code,
                detail=response.text
            )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Vision service unavailable: {exc}"
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid vision response: {exc}"
        )

    finally:
        await file.close()

# Linked stool image storage and vision analysis
IMAGE_DIR = DATA_DIR / "images"
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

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
            f"{VISION_API_URL}/predict",
            files={
                "file": (
                    file.filename or "image",
                    raw,
                    file.content_type or "application/octet-stream"
                )
            },
            timeout=60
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

# Retrieve a stool photograph linked to a check-in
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

