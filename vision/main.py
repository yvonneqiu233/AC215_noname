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
import json
import logging
import time
import sys

# Send structured model-usage logs to Cloud Run.
logger = logging.getLogger("pawguide.vision")
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

logger.propagate = False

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
    def predict(file: UploadFile = File(..., json_schema_extra={"format": "binary"})):
        """Validate uploaded bytes and return the configured model's result."""
        try:
            raw = file.file.read(MAX_IMAGE_BYTES + 1)

            if len(raw) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "Image exceeds 10 MiB")

            try:
                image = decode_image(raw)
            except (
                ValueError,
                OSError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
            ) as exc:
                raise HTTPException(
                    422, "Invalid, unsupported or oversized image"
                ) from exc

            start_time = time.perf_counter()

            result = app.state.model.predict(
                image,
                hashlib.sha256(raw).hexdigest(),
            )

            inference_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )

            logger.info(
                json.dumps({
                    "event": "vision_prediction",
                    "status": result.get("status"),
                    "model_mode": result.get("model_mode"),
                    "model_version": result.get("model_version"),
                    "inference_ms": inference_ms,
                    "predicted_label": result.get("predicted_label"),
                })
            )

            return result

        finally:
            file.file.close()

    return app


app = create_app()
