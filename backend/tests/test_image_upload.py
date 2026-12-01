import json

import pytest
import requests
from fastapi.testclient import TestClient

import database
import main
import storage


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Force local storage for isolated testing.
    monkeypatch.setattr(
        database, "DATABASE_BACKEND", "sqlite"
    )

    monkeypatch.setattr(
        storage, "IMAGE_STORAGE_BACKEND", "local"
    )

    # Create an isolated database and image directory.
    monkeypatch.setattr(
        database,
        "DB_PATH",
        tmp_path / "test_pawguide.db",
    )

    monkeypatch.setattr(
        storage,
        "IMAGE_DIR",
        tmp_path / "images",
    )

    storage.IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    main.initialize_database()

    # Tests should not request Google Cloud identity tokens.
    monkeypatch.setattr(
        main, "VISION_AUTH_ENABLED", False
    )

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

def assert_no_saved_image(client):
    """Verify that a rejected upload leaves no persisted image data."""

    # Failed uploads must not create image metadata.
    with main.db_connection() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM checkin_images"
        ).fetchone()[0]

    assert count == 0

    # Failed uploads must not leave orphan image files.
    assert list(storage.IMAGE_DIR.iterdir()) == []


@pytest.mark.parametrize(
    "image_bytes, expected_status, expected_detail",
    [
        (b"", 422, "Empty image"),
        (
            b"x" * (10 * 1024 * 1024 + 1),
            413,
            "Image exceeds 10 MiB",
        ),
    ],
    ids=["empty-image", "oversized-image"],
)
def test_invalid_image_size(
    client,
    monkeypatch,
    image_bytes,
    expected_status,
    expected_detail,
):
    """Reject invalid file sizes before calling the Vision API."""

    record_id = create_test_record(client)

    def unexpected_vision_call(*args, **kwargs):
        pytest.fail("Vision API should not be called.")

    # Invalid uploads should never reach the external service.
    monkeypatch.setattr(
        main.requests,
        "post",
        unexpected_vision_call,
    )

    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", image_bytes, "image/jpeg")
        },
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail

    assert_no_saved_image(client)


def test_image_upload_vision_unavailable(client, monkeypatch):
    """Return HTTP 503 without saving data when Vision is unavailable."""

    record_id = create_test_record(client)

    def mock_post(*args, **kwargs):
        raise requests.ConnectionError("Simulated Vision outage")

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", b"\xff\xd8\xffmock", "image/jpeg")
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Vision service unavailable"

    assert_no_saved_image(client)


@pytest.mark.parametrize("vision_status", [413, 422])
def test_vision_rejects_uploaded_image(
    client, monkeypatch, vision_status
):
    """Preserve validation errors returned by the Vision API."""

    record_id = create_test_record(client)

    def mock_post(*args, **kwargs):
        response = requests.Response()
        response.status_code = vision_status
        response._content = b'{"detail": "Invalid image"}'
        return response

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", b"\xff\xd8\xffmock", "image/jpeg")
        },
    )

    assert response.status_code == vision_status
    assert (
        response.json()["detail"]
        == "Vision service rejected the image"
    )

    assert_no_saved_image(client)


@pytest.mark.parametrize(
    "vision_status, response_body, expected_detail",
    [
        (
            500,
            b'{"detail": "Internal error"}',
            "Invalid vision service response",
        ),
        (
            200,
            b"not valid JSON",
            "Invalid vision service response",
        ),
        (
            200,
            b'["invalid", "result"]',
            "Invalid vision result",
        ),
        (
            200,
            b'{"status": "unexpected"}',
            "Unexpected vision analysis status",
        ),
    ],
    ids=[
        "vision-server-error",
        "malformed-json",
        "invalid-result-type",
        "unexpected-analysis-status",
    ],
)
def test_invalid_vision_response(
    client,
    monkeypatch,
    vision_status,
    response_body,
    expected_detail,
):
    """Reject malformed upstream responses before persisting images."""

    record_id = create_test_record(client)

    def mock_post(*args, **kwargs):
        response = requests.Response()
        response.status_code = vision_status
        response._content = response_body
        return response

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", b"\xff\xd8\xffmock", "image/jpeg")
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == expected_detail

    assert_no_saved_image(client)


def test_unsupported_image_format(client, mock_vision):
    """Reject unsupported file signatures even after Vision succeeds."""

    record_id = create_test_record(client)

    # A filename and MIME type alone do not prove image validity.
    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": (
                "fake.jpg",
                b"This is not an image.",
                "image/jpeg",
            )
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unsupported image format"

    assert_no_saved_image(client)


@pytest.mark.parametrize(
    "image_bytes, expected_content_type",
    [
        (
            b"\xff\xd8\xffmock-jpeg",
            "image/jpeg",
        ),
        (
            b"\x89PNG\r\n\x1a\nmock-png",
            "image/png",
        ),
        (
            b"RIFF\x00\x00\x00\x00WEBPmock-webp",
            "image/webp",
        ),
    ],
    ids=["jpeg", "png", "webp"],
)
def test_image_format_detected_from_bytes(
    client,
    mock_vision,
    image_bytes,
    expected_content_type,
):
    """Determine the stored image format from bytes, not filenames."""

    record_id = create_test_record(client)

    # Deliberately provide a misleading filename and MIME type.
    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": (
                "misleading.txt",
                image_bytes,
                "application/octet-stream",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["image_saved"] is True

    # Retrieve the image through the public API.
    retrieved = client.get(f"/records/{record_id}/image")

    assert retrieved.status_code == 200
    assert retrieved.content == image_bytes

    assert retrieved.headers["content-type"].startswith(
        expected_content_type
    )


def test_upload_without_model_prediction(client, monkeypatch):
    """Save a validated image even when classification is disabled."""

    record_id = create_test_record(client)

    def mock_post(*args, **kwargs):
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({
            "status": "not_analyzed",
            "notice": "Model prediction is disabled.",
        }).encode("utf-8")

        return response

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", b"\xff\xd8\xffmock", "image/jpeg")
        },
    )

    assert response.status_code == 200
    assert response.json()["image_saved"] is True

    assert (
        response.json()["analysis"]["status"]
        == "not_analyzed"
    )

    # The history should distinguish an uploaded image from a prediction.
    history = client.get("/records/pytest-puppy")

    assert history.status_code == 200

    record = history.json()["records"][0]

    assert record["has_image"] == 1
    assert record["analysis_status"] == "not_analyzed"
    assert record["predicted_label"] is None


def test_get_record_without_image(client):
    """Return HTTP 404 when a valid record has no attached image."""

    record_id = create_test_record(client)

    response = client.get(f"/records/{record_id}/image")

    assert response.status_code == 404

    assert (
        response.json()["detail"]
        == "No image associated with this check-in"
    )


def test_get_missing_image_file(client, mock_vision):
    """Handle missing image content despite existing database metadata."""

    record_id = create_test_record(client)

    upload = client.post(
        f"/records/{record_id}/image",
        files={
            "file": ("sample.jpg", b"\xff\xd8\xffmock", "image/jpeg")
        },
    )

    assert upload.status_code == 200

    # Simulate a missing storage object while preserving its metadata.
    for image_path in storage.IMAGE_DIR.iterdir():
        image_path.unlink()

    response = client.get(f"/records/{record_id}/image")

    assert response.status_code == 404
    assert response.json()["detail"] == "Image file not found"
