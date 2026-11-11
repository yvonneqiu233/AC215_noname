
import io

import pytest
import requests
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(monkeypatch):
    # Prevent tests from requesting Google Cloud identity tokens.
    monkeypatch.setattr(main, "VISION_AUTH_ENABLED", False)

    with TestClient(main.app) as test_client:
        yield test_client


def test_vision_prediction_success(client, monkeypatch):
    """Backend forwards the image and returns the Vision prediction."""

    def mock_post(url, files, headers, timeout):
        assert url.endswith("/predict")
        assert files["file"][1] == b"fake-image-bytes"
        assert headers == {}

        response = requests.Response()
        response.status_code = 200
        response._content = b'''{
            "status": "success",
            "model_mode": "resnet18",
            "model_version": "resnet18-grouped-noaug-vertex-v2",
            "predicted_label": "SoftPoop",
            "class_probabilities": {
                "SoftPoop": 0.8,
                "Normal": 0.2
            }
        }'''
        return response

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={"file": ("sample.webp", b"fake-image-bytes", "image/webp")},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "success"
    assert result["predicted_label"] == "SoftPoop"
    assert result["model_version"] == "resnet18-grouped-noaug-vertex-v2"


def test_vision_empty_image(client):
    """An empty upload must be rejected before calling Vision."""

    response = client.post(
        "/vision/predict",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )

    assert response.status_code == 422


def test_vision_service_unavailable(client, monkeypatch):
    """Network failure should produce HTTP 503."""

    def mock_post(*args, **kwargs):
        raise requests.ConnectionError("Simulated Vision API outage")

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={"file": ("sample.webp", b"fake-image-bytes", "image/webp")},
    )

    assert response.status_code == 503
    assert "Vision service unavailable" in response.json()["detail"]

