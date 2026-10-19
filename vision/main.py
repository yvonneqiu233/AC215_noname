"""Image service with explicit placeholder and trained ResNet-18 modes."""
from contextlib import asynccontextmanager
import hashlib
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from model import MAX_IMAGE_BYTES, decode_image, load_model


def create_app(mode=None, checkpoint_path=None, device=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = load_model(
            mode or os.getenv("VISION_MODE", "placeholder"), checkpoint_path, device,
        )
        yield

    app = FastAPI(title="PawGuide Vision API", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "pawguide-vision",
                "model_mode": app.state.model.mode, "model_ready": app.state.model.ready}

    @app.post("/predict")
    # Swagger UI needs format=binary to render a file picker.
    def predict(file: UploadFile = File(..., json_schema_extra={"format": "binary"})):
        try:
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
