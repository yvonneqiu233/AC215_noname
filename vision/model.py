"""Decode images and adapt trained or placeholder models to one response format.

Training also imports decode_image so orientation and color handling agree with
serving. ResNet inference loads the full saved checkpoint, not fresh pretrained
weights, and includes model/data/input hashes for tracing a prediction.
"""
import hashlib
import io
import os
from pathlib import Path
import warnings

from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000


def decode_image(raw: bytes):
    """Validate actual image contents and return a detached, oriented RGB image.

    Filename extensions and client MIME types are not trusted. Byte and pixel
    limits bound input size before the image is transformed for the network.
    """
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
    """Allow integration without weights while explicitly returning no analysis."""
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


class ResNetModel:
    """Load a compatible four-class checkpoint and reuse it for predictions."""
    mode = "resnet18"
    ready = True

    def __init__(self, checkpoint_path, device="cpu"):
        import torch
        from resnet import PREPROCESSING, build_resnet, image_transform, select_device

        path = Path(checkpoint_path)
        if not path.is_file():
            raise RuntimeError(f"ResNet checkpoint not found: {path}. Train it or set VISION_CHECKPOINT.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True) # get best.pt from train.py
        if checkpoint.get("format_version") != 1 or checkpoint.get("architecture") != "resnet18":
            raise ValueError("Unsupported checkpoint format or architecture")
        if checkpoint.get("preprocessing") != PREPROCESSING:
            raise ValueError("Checkpoint preprocessing does not match this service")
        # Output positions must use the order saved during training; sorting
        # labels here would silently associate probabilities with wrong classes.
        self.class_names = checkpoint["class_names"]
        if (not isinstance(self.class_names, list) or len(self.class_names) != 4
                or not all(isinstance(name, str) and name for name in self.class_names)
                or len(set(self.class_names)) != 4):
            raise ValueError("Checkpoint must contain four unique class names")
        self.model_version = checkpoint["model_version"]
        self.dataset_snapshot_id = checkpoint["dataset_snapshot_id"]
        if not self.model_version or not self.dataset_snapshot_id:
            raise ValueError("Checkpoint is missing model or dataset provenance")
        self.model_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.device = select_device(device)
        # Full weights are in the checkpoint: serving requires no network download.
        self.model = build_resnet(len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.transform = image_transform()

    def predict(self, image, input_sha256):
        import torch

        # Add the batch dimension expected by ResNet; disable gradient tracking
        # because serving only evaluates the already-trained parameters.
        with torch.inference_mode():
            scores = self.model(self.transform(image).unsqueeze(0).to(self.device))
            probabilities = scores.softmax(dim=1)[0].cpu().tolist()
        return {
            # The existing backend and frontend use "success" for analyzed images.
            "status": "success", "model_mode": self.mode,
            "model_version": self.model_version, "model_sha256": self.model_sha256,
            "dataset_snapshot_id": self.dataset_snapshot_id,
            "predicted_label": self.class_names[max(range(len(probabilities)), key=probabilities.__getitem__)],
            "class_probabilities": dict(zip(self.class_names, probabilities)),
            "input_sha256": input_sha256,
            "notice": "Exploratory image-classification baseline; probabilities are not calibrated. Not a veterinary diagnosis.",
        }


def load_model(mode, checkpoint_path=None, device=None):
    """Resolve explicit settings before environment values and local defaults.

    Placeholder mode must be requested explicitly; a broken ResNet checkpoint
    never silently falls back to an untrained or placeholder model.
    """
    if mode == "placeholder":
        return PlaceholderModel()
    if mode == "resnet18":
        default_path = Path(__file__).resolve().parents[1] / "artifacts/vision/resnet18-v1/best.pt"
        return ResNetModel(
            checkpoint_path or os.getenv("VISION_CHECKPOINT", str(default_path)),
            device or os.getenv("VISION_DEVICE", "cpu"),
        )
    raise ValueError(f"Unknown VISION_MODE: {mode}. Choose placeholder or resnet18.")
