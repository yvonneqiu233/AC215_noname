
import io

import pytest
import requests
from fastapi.testclient import TestClient
from unittest.mock import Mock
import main
import inspect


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


def test_vision_oversized_image(client, monkeypatch):
    """Reject oversized uploads before contacting the Vision API."""

    mock_post = Mock()
    monkeypatch.setattr(main.requests, "post", mock_post)

    # Create an upload one byte larger than the allowed limit.
    image_bytes = b"x" * (main.MAX_IMAGE_BYTES + 1)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("large.jpg", image_bytes, "image/jpeg")
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Image exceeds 10 MiB."

    # Invalid uploads must not reach the upstream service.
    mock_post.assert_not_called()


def test_vision_missing_file(client, monkeypatch):
    """Reject requests that do not contain the required file."""

    mock_post = Mock()
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post("/vision/predict")

    assert response.status_code == 422
    mock_post.assert_not_called()


@pytest.mark.parametrize("vision_status", [413, 422])
def test_vision_upstream_validation_error(
    client, monkeypatch, vision_status
):
    """Preserve validation errors returned by the Vision API."""

    upstream_response = requests.Response()
    upstream_response.status_code = vision_status
    upstream_response._content = b'{"detail": "Invalid image"}'

    mock_post = Mock(return_value=upstream_response)
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    # The backend should preserve the upstream validation status.
    assert response.status_code == vision_status
    assert response.json()["detail"] == upstream_response.text


@pytest.mark.parametrize("vision_status", [404, 500, 502, 503])
def test_vision_upstream_http_error(
    client, monkeypatch, vision_status
):
    """Convert upstream HTTP failures into service errors."""

    upstream_response = requests.Response()
    upstream_response.status_code = vision_status
    upstream_response._content = b'{"detail": "Service error"}'

    mock_post = Mock(return_value=upstream_response)
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"].startswith(
        "Vision service unavailable:"
    )


def test_vision_request_timeout(client, monkeypatch):
    """Handle an upstream Vision API timeout."""

    mock_post = Mock(
        side_effect=requests.Timeout("Simulated timeout")
    )

    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    assert response.status_code == 503
    assert "Simulated timeout" in response.json()["detail"]


def test_vision_invalid_json_response(client, monkeypatch):
    """Return HTTP 502 when Vision returns malformed JSON."""

    upstream_response = requests.Response()
    upstream_response.status_code = 200
    upstream_response._content = b"This is not valid JSON."

    mock_post = Mock(return_value=upstream_response)
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    # The upstream service responded, but its payload was invalid.
    # This is a bad gateway response, not a connection failure.
    assert response.status_code == 502

    assert response.json()["detail"].startswith(
        "Invalid vision response:"
    )


def test_vision_request_forwarding(client, monkeypatch):
    """Verify the complete request forwarded to the Vision service."""

    monkeypatch.setattr(
        main,
        "VISION_API_URL",
        "http://vision-api:8003/",
    )

    upstream_response = requests.Response()
    upstream_response.status_code = 200
    upstream_response._content = b'{"status": "success"}'

    mock_post = Mock(return_value=upstream_response)
    monkeypatch.setattr(main.requests, "post", mock_post)

    image_bytes = b"fake-image-bytes"

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.png", image_bytes, "image/png")
        },
    )

    assert response.status_code == 200

    # Verify the service URL, multipart payload, and timeout.
    mock_post.assert_called_once_with(
        "http://vision-api:8003/predict",
        files={
            "file": (
                "sample.png",
                image_bytes,
                "image/png",
            )
        },
        headers={},
        timeout=60,
    )


def test_vision_authentication_success(client, monkeypatch):
    """Attach a Google identity token when authentication is enabled."""

    monkeypatch.setattr(main, "VISION_AUTH_ENABLED", True)

    monkeypatch.setattr(
        main,
        "VISION_API_URL",
        "https://vision-api.example.com/",
    )

    # Mock Google authentication without requesting real credentials.
    mock_auth_request = Mock()
    mock_request_constructor = Mock(
        return_value=mock_auth_request
    )

    monkeypatch.setattr(
        main.google.auth.transport.requests,
        "Request",
        mock_request_constructor,
    )

    mock_fetch_token = Mock(return_value="test-identity-token")

    monkeypatch.setattr(
        main.google.oauth2.id_token,
        "fetch_id_token",
        mock_fetch_token,
    )

    upstream_response = requests.Response()
    upstream_response.status_code = 200
    upstream_response._content = b'{"status": "success"}'

    mock_post = Mock(return_value=upstream_response)
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    assert response.status_code == 200

    # Verify that the identity token uses the Vision service as audience.
    mock_fetch_token.assert_called_once_with(
        mock_auth_request,
        "https://vision-api.example.com",
    )

    # Verify that the token is attached to the outgoing HTTP request.
    assert mock_post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer test-identity-token"
    }


def test_vision_authentication_failure(client, monkeypatch):
    """Return HTTP 503 when an identity token cannot be obtained."""

    monkeypatch.setattr(main, "VISION_AUTH_ENABLED", True)

    monkeypatch.setattr(
        main.google.auth.transport.requests,
        "Request",
        Mock(),
    )

    mock_fetch_token = Mock(
        side_effect=RuntimeError("Simulated authentication failure")
    )

    monkeypatch.setattr(
        main.google.oauth2.id_token,
        "fetch_id_token",
        mock_fetch_token,
    )

    mock_post = Mock()
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Vision service authentication unavailable"
    )

    # Do not contact a private service without valid authentication.
    mock_post.assert_not_called()

def test_vision_invalid_response_value(client, monkeypatch):
    """Return HTTP 502 for other response decoding errors."""

    upstream_response = Mock(spec=requests.Response)
    upstream_response.status_code = 200

    # Simulate a generic decoding error rather than JSONDecodeError.
    upstream_response.json.side_effect = ValueError(
        "Invalid response value"
    )

    mock_post = Mock(return_value=upstream_response)
    monkeypatch.setattr(main.requests, "post", mock_post)

    response = client.post(
        "/vision/predict",
        files={
            "file": ("sample.jpg", b"fake-image", "image/jpeg")
        },
    )

    assert response.status_code == 502

    assert response.json()["detail"] == (
        "Invalid vision response: Invalid response value"
    )

def test_vision_route_is_synchronous():
    """Keep blocking Vision requests outside the async event loop."""

    # The route uses requests.post(), which is a blocking HTTP call.
    # It should remain synchronous so FastAPI uses its thread pool.
    assert not inspect.iscoroutinefunction(
        main.predict_stool_image
    )
