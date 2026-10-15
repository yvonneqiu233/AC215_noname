"""The model boundary. Placeholder mode never invents a classification."""
import io
import warnings

from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000


def decode_image(raw: bytes):
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Image must be nonempty and at most 10 MiB")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Supported formats: JPEG, PNG and WebP")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Please upload a single-frame image")
            if min(image.size) < 8 or image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions must be >= 8 x 8 and <= 24 megapixels")
            image.load()
            return ImageOps.exif_transpose(image).convert("RGB").copy()


class PlaceholderModel:
    mode = "placeholder"
    ready = False

    def predict(self, image, input_sha256):
        return {
            "status": "not_analyzed", "model_mode": self.mode,
            "model_version": None, "model_sha256": None,
            "dataset_snapshot_id": None, "predicted_label": None,
            "class_probabilities": {}, "input_sha256": input_sha256,
            "notice": "Image received. ResNet18 is not connected; no classification was performed.",
        }


def load_model(mode):
    if mode != "placeholder":
        raise RuntimeError("Only placeholder mode is implemented. Real inference must be added explicitly.")
    return PlaceholderModel()
