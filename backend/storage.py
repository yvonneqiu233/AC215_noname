"""Image storage for local development and Cloud Run."""

import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from google.api_core.exceptions import NotFound
from google.cloud import storage

# Local storage configuration.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "runtime"
IMAGE_DIR = DATA_DIR / "images"

# Select image storage backend.
IMAGE_STORAGE_BACKEND = os.getenv(
    "IMAGE_STORAGE_BACKEND", "local"
).lower()

if IMAGE_STORAGE_BACKEND not in ("local", "gcs"):
    raise ValueError("Unsupported IMAGE_STORAGE_BACKEND")

# Prevent accidental ephemeral image storage on Cloud Run.
if os.getenv("K_SERVICE") and IMAGE_STORAGE_BACKEND != "gcs":
    raise RuntimeError("Cloud Run requires GCS image storage")

CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


@lru_cache(maxsize=1)
def get_bucket():
    """Create and reuse the GCS bucket client."""

    client = storage.Client()

    return client.bucket(os.environ["UPLOAD_BUCKET"])


def get_content_type(filename):
    """Determine the image content type."""

    extension = Path(filename).suffix.lower()

    return CONTENT_TYPES.get(
        extension, "application/octet-stream"
    )


def validate_filename(filename):
    """Prevent unsafe file paths."""

    if (
        not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError("Invalid image filename")


def save_image(filename, image_bytes):
    """Save an image locally or in GCS."""

    validate_filename(filename)

    if IMAGE_STORAGE_BACKEND == "local":
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)

        destination = IMAGE_DIR / filename
        # Readers see either the old complete image or the replacement.
        with NamedTemporaryFile(dir=IMAGE_DIR, delete=False) as temp:
            staged = Path(temp.name)
        try:
            staged.write_bytes(image_bytes)
            staged.replace(destination)
        finally:
            staged.unlink(missing_ok=True)

    else:
        bucket = get_bucket()

        blob = bucket.blob(f"images/{filename}")

        blob.upload_from_string(
            image_bytes,
            content_type=get_content_type(filename),
        )

    return filename


def get_image(filename):
    """Retrieve saved image bytes and content type."""

    validate_filename(filename)

    if IMAGE_STORAGE_BACKEND == "local":
        image_path = IMAGE_DIR / filename
        image_bytes = image_path.read_bytes()

    else:
        bucket = get_bucket()

        blob = bucket.blob(f"images/{filename}")

        try:
            image_bytes = blob.download_as_bytes()

        except NotFound as exc:
            raise FileNotFoundError(filename) from exc

    return image_bytes, get_content_type(filename)


def delete_image(filename):
    """Delete an image if it exists."""

    validate_filename(filename)

    if IMAGE_STORAGE_BACKEND == "local":
        image_path = IMAGE_DIR / filename

        image_path.unlink(missing_ok=True)

    else:
        bucket = get_bucket()

        blob = bucket.blob(f"images/{filename}")

        try:
            blob.delete()

        except NotFound:
            pass