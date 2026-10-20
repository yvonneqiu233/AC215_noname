"""Shared ResNet-18 architecture and preprocessing for training and serving."""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
PREPROCESSING = {
    "id": "resnet18-imagenet1k-v1-rgb-v1",
    "orientation": "exif_transpose",
    "color_mode": "RGB",
    "resize_short_edge": 256,
    "center_crop": 224,
    "interpolation": "bilinear",
    "antialias": True,
    "scale": "uint8_to_float_0_1",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def image_transform():
    """Apply the same deterministic ImageNet resize/crop/normalization everywhere."""
    # This preset does not download weights. Training and inference share it.
    return WEIGHTS.transforms()


def build_resnet(num_classes, pretrained=True):
    """Build a frozen ResNet-18 backbone with a new trainable classification head.

    Training starts from ImageNet weights. Serving sets pretrained=False and
    immediately replaces all parameters with those from the saved checkpoint.
    """
    model = resnet18(weights=WEIGHTS if pretrained else None)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    # Freeze BatchNorm running statistics as well as backbone parameters.
    model.eval()
    return model


def select_device(requested="auto"):
    """Choose CUDA, then Apple MPS, then CPU; reject unavailable explicit devices."""
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return torch.device(requested)
