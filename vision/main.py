"""Serve image predictions over HTTP using a model loaded once at startup.

main.py owns upload validation and HTTP errors; model.py owns decoding and
prediction, and resnet.py supplies the shared architecture and preprocessing.
The backend stores photographs and results; this service does not persist them.
"""
from contextlib import asynccontextmanager
import hashlib
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from model import MAX_IMAGE_BYTES, decode_image, load_model


def create_app(mode=None, checkpoint_path=None, device=None):
    """Build the API, allowing explicit model settings for isolated tests."""
    @asynccontextmanager
    async def lifespan(app):
        # Fail startup for missing/incompatible weights in ResNet mode. Loading
        # here avoids reloading the checkpoint for every uploaded photograph.
        app.state.model = load_model(
            mode or os.getenv("VISION_MODE", "placeholder"), checkpoint_path, device,
        )
        yield

    app = FastAPI(title="PawGuide Vision API", lifespan=lifespan)

    @app.get("/health")
    def health():
        """Expose model readiness as well as basic HTTP service availability."""
        return {"status": "ok", "service": "pawguide-vision",
                "model_mode": app.state.model.mode, "model_ready": app.state.model.ready}

    @app.post("/predict")
    # Swagger UI needs format=binary to render a file picker.
    def predict(file: UploadFile = File(..., json_schema_extra={"format": "binary"})):
        """Validate uploaded bytes and return the configured model's result."""
        try:
            # The extra byte detects oversized input while bounding memory use.
            raw = file.file.read(MAX_IMAGE_BYTES + 1)
            if len(raw) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "Image exceeds 10 MiB")
            try:
                image = decode_image(raw)
            except (ValueError, OSError, Image.DecompressionBombError,
                    Image.DecompressionBombWarning) as exc:
                raise HTTPException(422, "Invalid, unsupported or oversized image") from exc
            return app.state.model.predict(image, hashlib.sha256(raw).hexdigest())
        finally:
            file.file.close()

    return app


app = create_app()
