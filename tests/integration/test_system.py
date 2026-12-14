
"""System integration tests against the running PawGuide Compose stack.

Start the application with docker compose up -d before running.
The live RAG test requires valid Vertex AI credentials.
"""

import os
import struct
import zlib
from datetime import date
from uuid import uuid4

import pytest
import requests


BACKEND_URL = os.getenv(
    "TEST_BACKEND_URL", "http://127.0.0.1:8000"
)
RAG_URL = os.getenv(
    "TEST_RAG_URL", "http://127.0.0.1:8001"
)
VISION_URL = os.getenv(
    "TEST_VISION_URL", "http://127.0.0.1:8003"
)
FRONTEND_URL = os.getenv(
    "TEST_FRONTEND_URL", "http://127.0.0.1:8501"
)

QUESTION = "What should I monitor if my puppy has diarrhea?"


# --------------------------------------------------
# 1. Shared fixtures
# --------------------------------------------------

@pytest.fixture
def record():
    """Create an isolated health record through the real API."""

    puppy_id = f"integration-test-{uuid4().hex}"

    payload = {
        "puppy_id": puppy_id,
        "observation_date": date.today().isoformat(),
        "age_weeks": 12,
        "weight_kg": 4.5,
        "appetite": "Normal",
        "activity": "Normal",
        "stool_consistency": "Formed",
        "notes": "Automated integration test",
    }

    response = requests.post(
        f"{BACKEND_URL}/records",
        json=payload,
        timeout=15,
    )

    assert response.status_code == 201, response.text

    result = response.json()

    assert result["status"] == "saved"
    assert result["puppy_id"] == puppy_id
    assert isinstance(result["record_id"], int)

    return {
        "record_id": result["record_id"],
        "puppy_id": puppy_id,
        "payload": payload,
    }


@pytest.fixture
def image_bytes():
    """Generate a valid synthetic RGB PNG without extra dependencies."""

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(
                ">I",
                zlib.crc32(kind + data) & 0xFFFFFFFF,
            )
        )

    width = height = 224

    header = struct.pack(
        ">IIBBBBB",
        width,
        height,
        8,
        2,
        0,
        0,
        0,
    )

    pixels = (
        b"\x00" + bytes([120, 80, 40]) * width
    ) * height

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(pixels))
        + chunk(b"IEND", b"")
    )


# --------------------------------------------------
# 2. Service readiness
# --------------------------------------------------

@pytest.mark.parametrize(
    "url",
    [
        f"{BACKEND_URL}/health",
        f"{RAG_URL}/health",
        f"{VISION_URL}/health",
    ],
    ids=["backend", "rag-api", "vision-api"],
)
def test_api_health(url):
    response = requests.get(url, timeout=15)

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_frontend_health():
    response = requests.get(
        f"{FRONTEND_URL}/_stcore/health",
        timeout=15,
    )

    assert response.status_code == 200
    assert response.text.strip() == "ok"


def test_real_vision_model_ready():
    response = requests.get(
        f"{VISION_URL}/health",
        timeout=15,
    )

    response.raise_for_status()

    result = response.json()

    assert result["model_mode"] == "resnet18"
    assert result["model_ready"] is True


# --------------------------------------------------
# 3. RAG API -> ChromaDB
# --------------------------------------------------

def test_real_vector_retrieval():
    response = requests.post(
        f"{RAG_URL}/retrieve",
        json={
            "query": QUESTION,
            "top_k": 3,
        },
        timeout=60,
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["query"] == QUESTION

    passages = result["results"]

    assert len(passages) == 3

    for passage in passages:
        assert passage["chunk_id"]
        assert passage["source"]
        assert passage["text"].strip()
        assert "page" in passage
        assert isinstance(
            passage["distance"], (int, float)
        )


# --------------------------------------------------
# 4. Backend -> RAG API -> ChromaDB -> Gemini
# --------------------------------------------------

@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Live Gemini calls require explicit opt-in",
)
def test_live_rag_workflow():
    response = requests.post(
        f"{BACKEND_URL}/ask",
        json={
            "question": QUESTION,
            "top_k": 3,
        },
        timeout=180,
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["question"] == QUESTION
    assert isinstance(result["answer"], str)
    assert result["answer"].strip()

    assert isinstance(result["passages"], list)

    evaluation = result["retrieval_evaluation"]

    assert isinstance(
        evaluation["evidence_sufficient"], bool
    )
    assert isinstance(
        evaluation["retry_performed"], bool
    )

    # Accept either a grounded answer or a safe fallback.
    # Do not require identical LLM output on every run.
    if evaluation["evidence_sufficient"]:
        assert result["passages"]

    faithfulness = result.get("faithfulness_evaluation")

    if faithfulness is not None:
        assert isinstance(faithfulness["faithful"], bool)
        assert isinstance(
            faithfulness["unsupported_claims"], list
        )


# --------------------------------------------------
# 5. Backend -> SQLite
# --------------------------------------------------

def test_record_creation_and_retrieval(record):
    response = requests.get(
        f"{BACKEND_URL}/records/{record['puppy_id']}",
        timeout=15,
    )

    assert response.status_code == 200

    records = response.json()["records"]

    assert len(records) == 1

    saved = records[0]

    assert saved["id"] == record["record_id"]

    for field, expected in record["payload"].items():
        assert saved[field] == expected

    assert not saved["has_image"]


def test_record_isolation():
    puppy_id = f"nonexistent-{uuid4().hex}"

    response = requests.get(
        f"{BACKEND_URL}/records/{puppy_id}",
        timeout=15,
    )

    assert response.status_code == 200
    assert response.json()["records"] == []


# --------------------------------------------------
# 6. Backend -> Vision API -> ResNet18
# --------------------------------------------------

def test_backend_vision_prediction(image_bytes):
    response = requests.post(
        f"{BACKEND_URL}/vision/predict",
        files={
            "file": (
                "integration.png",
                image_bytes,
                "image/png",
            )
        },
        timeout=90,
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["model_mode"] == "resnet18"
    assert result["predicted_label"]

    probabilities = result["class_probabilities"]

    assert len(probabilities) == 4

    assert all(
        0 <= probability <= 1
        for probability in probabilities.values()
    )

    assert sum(probabilities.values()) == pytest.approx(
        1.0, abs=0.01
    )

    assert result["predicted_label"] == max(
        probabilities,
        key=probabilities.get,
    )


def test_invalid_image_rejected():
    response = requests.post(
        f"{BACKEND_URL}/vision/predict",
        files={
            "file": (
                "invalid.png",
                b"not a valid image",
                "image/png",
            )
        },
        timeout=90,
    )

    assert response.status_code == 422


# --------------------------------------------------
# 7. Complete record and image workflow
# --------------------------------------------------

def test_record_image_round_trip(record, image_bytes):
    record_id = record["record_id"]

    image_url = (
        f"{BACKEND_URL}/records/{record_id}/image"
    )

    upload = requests.post(
        image_url,
        files={
            "file": (
                "integration.png",
                image_bytes,
                "image/png",
            )
        },
        timeout=90,
    )

    assert upload.status_code in (200, 201), upload.text

    # Retrieve the original stored photograph.
    downloaded = requests.get(
        image_url,
        timeout=15,
    )

    assert downloaded.status_code == 200
    assert downloaded.content == image_bytes
    assert downloaded.headers["Content-Type"].startswith(
        "image/"
    )

    # Verify that image analysis is attached to the record.
    history = requests.get(
        f"{BACKEND_URL}/records/{record['puppy_id']}",
        timeout=15,
    )

    assert history.status_code == 200

    saved = history.json()["records"][0]

    assert saved["id"] == record_id
    assert saved["has_image"]
    assert saved["predicted_label"]
    assert saved["model_mode"] == "resnet18"

    # A second image for the same record must be rejected.
    duplicate = requests.post(
        image_url,
        files={
            "file": (
                "duplicate.png",
                image_bytes,
                "image/png",
            )
        },
        timeout=90,
    )

    assert duplicate.status_code == 409

    sibling = requests.post(f"{BACKEND_URL}/records", json=record["payload"], timeout=15)
    assert sibling.status_code == 201, sibling.text
    delete_url = f"{BACKEND_URL}/puppies/{record['puppy_id']}/records/{record_id}"
    deleted = requests.delete(delete_url, timeout=15)
    assert deleted.status_code == 204, deleted.text
    assert requests.get(image_url, timeout=15).status_code == 404
    remaining = requests.get(history.url, timeout=15)
    assert remaining.status_code == 200, remaining.text
    assert [row["id"] for row in remaining.json()["records"]] == [sibling.json()["record_id"]]


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM_TESTS") != "1",
    reason="Live Gemini calls require explicit opt-in",
)
def test_live_personalized_summary(record, image_bytes):
    """Use saved text and real Vision output in a Gemini record summary."""
    record_id = record["record_id"]
    uploaded = requests.post(
        f"{BACKEND_URL}/records/{record_id}/image",
        files={"file": ("context.png", image_bytes, "image/png")},
        timeout=90,
    )
    assert uploaded.status_code == 200, uploaded.text
    response = requests.post(
        f"{BACKEND_URL}/ask",
        json={"question": "Summarize my saved check-in and report its image model label, without medical advice.",
              "puppy_id": record["puppy_id"]},
        timeout=180,
    )
    assert response.status_code == 200, response.text
    result = response.json()
    context = result["health_context"]
    assert context["puppy_id"] == record["puppy_id"]
    assert context["record_count"] == 1
    saved = context["records"][0]
    assert saved["id"] == record_id
    assert saved["notes"] == record["payload"]["notes"]
    label = saved["image_analysis"]["predicted_label"]
    assert label == uploaded.json()["analysis"]["predicted_label"]
    assert result["faithfulness_evaluation"]["faithful"] is True
    assert label.lower() in result["answer"].lower()
    assert f"[Record {record_id}]" in result["answer"]
