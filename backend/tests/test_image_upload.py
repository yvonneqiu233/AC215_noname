
import json

import pytest
import requests
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Create an isolated database and image directory for each test.
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "test_pawguide.db")
    monkeypatch.setattr(main, "IMAGE_DIR", tmp_path / "images")

    main.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    main.initialize_database()

    # Tests should not request Google Cloud identity tokens.
    monkeypatch.setattr(main, "VISION_AUTH_ENABLED", False)

    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture
def mock_vision(monkeypatch):
    """Simulate the Vision API without making network requests."""

    def mock_post(url, files, headers, timeout):
        assert url.endswith("/predict")
        assert headers == {}

        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({
            "status": "success",
            "model_mode": "resnet18",
            "model_version": "resnet18-grouped-noaug-vertex-v2",
            "predicted_label": "SoftPoop",
            "class_probabilities": {
                "SoftPoop": 0.8,
                "Normal": 0.2,
            },
            "notice": "Exploratory image classification.",
        }).encode("utf-8")

        return response

    monkeypatch.setattr(main.requests, "post", mock_post)


def create_test_record(client):
    response = client.post(
        "/records",
        json={
            "puppy_id": "pytest-puppy",
            "observation_date": "2026-11-10",
            "age_weeks": 12,
            "weight_kg": 4.5,
            "stool_consistency": "Soft",
        },
    )

    assert response.status_code == 201
    return response.json()["record_id"]


def test_upload_and_retrieve_image(client, mock_vision):
    """A check-in stores the image and its model prediction."""

    record_id = create_test_record(client)

    # The backend forwards these bytes to mocked Vision.
    # The file begins with a JPEG signature, which the backend recognizes.
    image_bytes = b"\xff\xd8\xff" + b"mock-jpeg-content"

    upload = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", image_bytes, "image/jpeg"),
        },
    )

    assert upload.status_code == 200

    result = upload.json()
    assert result["image_saved"] is True
    assert result["analysis"]["status"] == "success"
    assert result["analysis"]["model_version"] == (
        "resnet18-grouped-noaug-vertex-v2"
    )

    # The prediction should now appear in the puppy's history.
    history = client.get("/records/pytest-puppy")

    assert history.status_code == 200

    records = history.json()["records"]
    assert len(records) == 1
    assert records[0]["predicted_label"] == "SoftPoop"
    assert records[0]["has_image"] == 1

    # The original bytes must be retrievable.
    retrieved = client.get(f"/records/{record_id}/image")

    assert retrieved.status_code == 200
    assert retrieved.content == image_bytes


def test_upload_to_missing_record(client, mock_vision):
    """Uploading to an unknown check-in returns HTTP 404."""

    response = client.post(
        "/records/99999/image",
        files={
            "file": ("sample.jpg", b"\xff\xd8\xffmock", "image/jpeg"),
        },
    )

    assert response.status_code == 404


def test_duplicate_image_rejected(client, mock_vision):
    """A check-in can have only one attached image."""

    record_id = create_test_record(client)

    image_bytes = b"\xff\xd8\xffmock-jpeg-content"

    first = client.post(
        f"/records/{record_id}/image",
        files={"file": ("sample.jpg", image_bytes, "image/jpeg")},
    )

    assert first.status_code == 200

    second = client.post(
        f"/records/{record_id}/image",
        files={"file": ("sample.jpg", image_bytes, "image/jpeg")},
    )

    assert second.status_code == 409
