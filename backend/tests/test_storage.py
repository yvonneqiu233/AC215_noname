
"""Tests for local and GCS image storage."""

from unittest.mock import MagicMock

import pytest
from google.api_core.exceptions import NotFound

import storage


@pytest.fixture
def local_storage(tmp_path, monkeypatch):
    """Configure isolated local image storage."""

    monkeypatch.setattr(
        storage, "IMAGE_STORAGE_BACKEND", "local"
    )

    monkeypatch.setattr(
        storage, "IMAGE_DIR", tmp_path / "images"
    )


@pytest.fixture
def mock_gcs(monkeypatch):
    """Simulate a GCS bucket without cloud credentials."""

    monkeypatch.setattr(
        storage, "IMAGE_STORAGE_BACKEND", "gcs"
    )

    bucket = MagicMock()
    blob = MagicMock()

    bucket.blob.return_value = blob

    monkeypatch.setattr(
        storage,
        "get_bucket",
        lambda: bucket,
    )

    return bucket, blob


def test_local_save_image(local_storage):
    """Save image bytes to the local filesystem."""

    filename = "sample.jpg"
    raw = b"test-image"

    storage.save_image(filename, raw)

    assert (storage.IMAGE_DIR / filename).exists()
    assert (storage.IMAGE_DIR / filename).read_bytes() == raw


def test_local_get_image(local_storage):
    """Retrieve saved image bytes and MIME type."""

    storage.save_image("sample.png", b"test-image")

    raw, content_type = storage.get_image("sample.png")

    assert raw == b"test-image"
    assert content_type == "image/png"


def test_local_delete_image(local_storage):
    """Remove an existing image."""

    storage.save_image("sample.jpg", b"test-image")

    storage.delete_image("sample.jpg")

    assert not (storage.IMAGE_DIR / "sample.jpg").exists()


def test_local_missing_image(local_storage):
    """Raise FileNotFoundError when an image does not exist."""

    with pytest.raises(FileNotFoundError):
        storage.get_image("missing.jpg")


def test_local_delete_missing_image(local_storage):
    """Deleting an absent image should not fail."""

    storage.delete_image("missing.jpg")


@pytest.mark.parametrize(
    "filename",
    [
        "",
        ".",
        "..",
        "../sample.jpg",
        "/sample.jpg",
        "folder/sample.jpg",
        "folder\\sample.jpg",
    ],
)
def test_invalid_filename(filename, local_storage):
    """Reject unsafe filenames."""

    with pytest.raises(ValueError):
        storage.save_image(filename, b"test")


@pytest.mark.parametrize(
    "filename, expected",
    [
        ("sample.jpg", "image/jpeg"),
        ("sample.jpeg", "image/jpeg"),
        ("sample.png", "image/png"),
        ("sample.webp", "image/webp"),
        ("sample.JPG", "image/jpeg"),
        ("sample.unknown", "application/octet-stream"),
    ],
)
def test_content_type(filename, expected):
    """Determine the correct content type."""

    assert storage.get_content_type(filename) == expected


def test_gcs_save_image(mock_gcs):
    """Upload image bytes to the configured bucket."""

    bucket, blob = mock_gcs

    storage.save_image("sample.jpg", b"test-image")

    bucket.blob.assert_called_once_with("images/sample.jpg")

    blob.upload_from_string.assert_called_once_with(
        b"test-image",
        content_type="image/jpeg",
    )


def test_gcs_get_image(mock_gcs):
    """Download image bytes from GCS."""

    bucket, blob = mock_gcs

    blob.download_as_bytes.return_value = b"test-image"

    raw, content_type = storage.get_image("sample.png")

    bucket.blob.assert_called_once_with("images/sample.png")

    assert raw == b"test-image"
    assert content_type == "image/png"


def test_gcs_missing_image(mock_gcs):
    """Convert a missing GCS object into FileNotFoundError."""

    _, blob = mock_gcs

    blob.download_as_bytes.side_effect = NotFound(
        "Object not found"
    )

    with pytest.raises(FileNotFoundError):
        storage.get_image("missing.jpg")


def test_gcs_delete_image(mock_gcs):
    """Delete an existing GCS object."""

    bucket, blob = mock_gcs

    storage.delete_image("sample.jpg")

    bucket.blob.assert_called_once_with("images/sample.jpg")
    blob.delete.assert_called_once()


def test_gcs_delete_missing_image(mock_gcs):
    """Deleting a missing GCS object should not fail."""

    _, blob = mock_gcs

    blob.delete.side_effect = NotFound("Object not found")

    storage.delete_image("missing.jpg")

    blob.delete.assert_called_once()
