
from contextlib import contextmanager
from datetime import date
from pathlib import Path
import sqlite3
import os
import requests
from fastapi import HTTPException
from fastapi import FastAPI
from pydantic import BaseModel, Field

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
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def initialize_database():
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


initialize_database()


class CheckIn(BaseModel):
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
    return {
        "status": "ok",
        "service": "pawguide-backend"
    }

# save puppy's daily health record
@app.post("/records", status_code=201)
def create_record(record: CheckIn):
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
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM checkins
            WHERE puppy_id = ?
            ORDER BY observation_date DESC, id DESC
        """, (puppy_id,)).fetchall()

    return {
        "puppy_id": puppy_id,
        "records": [dict(row) for row in rows]
    }
    
RAG_API_URL = os.getenv(
    "RAG_API_URL",
    "http://localhost:8001"
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=20)


@app.post("/ask")
def ask_pawguide(request: AskRequest):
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