
"""Unit tests for vision input validation and model configuration."""

import io
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

import model
import resnet


# --------------------------------------------------
# 1. Image validation
# --------------------------------------------------

def make_image(size=(32, 32), image_format="PNG"):
    """Generate an in-memory image without external data."""
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, format=image_format)
    return buffer.getvalue()


def test_empty_image():
    with pytest.raises(ValueError, match="nonempty"):
        model.decode_image(b"")


def test_oversized_image(monkeypatch):
    monkeypatch.setattr(model, "MAX_IMAGE_BYTES", 10)

    with pytest.raises(ValueError, match="at most"):
        model.decode_image(b"x" * 11)


def test_unsupported_image_format():
    raw = make_image(image_format="BMP")

    with pytest.raises(ValueError, match="Supported formats"):
        model.decode_image(raw)


def test_multiframe_image():
    buffer = io.BytesIO()

    first = Image.new("RGB", (32, 32), "red")
    second = Image.new("RGB", (32, 32), "blue")

    first.save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=[second],
        duration=100,
        loop=0,
    )

    with pytest.raises(ValueError, match="single-frame"):
        model.decode_image(buffer.getvalue())


@pytest.mark.parametrize("size", [(7, 32), (32, 7)])
def test_image_dimensions_too_small(size):
    with pytest.raises(ValueError, match="Image dimensions"):
        model.decode_image(make_image(size=size))


def test_image_pixel_limit(monkeypatch):
    monkeypatch.setattr(model, "MAX_IMAGE_PIXELS", 100)

    with pytest.raises(ValueError, match="Image dimensions"):
        model.decode_image(make_image(size=(32, 32)))


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_supported_image_formats(image_format):
    image = model.decode_image(
        make_image(image_format=image_format)
    )

    assert image.mode == "RGB"
    assert image.size == (32, 32)


# --------------------------------------------------
# 2. Checkpoint validation
# --------------------------------------------------

@pytest.fixture
def checkpoint(monkeypatch, tmp_path):
    """Provide checkpoint metadata without loading real weights."""

    path = tmp_path / "best.pt"
    path.write_bytes(b"synthetic-checkpoint")

    payload = {
        "format_version": 1,
        "architecture": "resnet18",
        "preprocessing": resnet.PREPROCESSING,
        "class_names": ["a", "b", "c", "d"],
        "model_version": "test-model",
        "dataset_snapshot_id": "test-dataset",
    }

    monkeypatch.setattr(
        torch,
        "load",
        Mock(return_value=payload),
    )

    return path, payload


@pytest.mark.parametrize(
    "field,value",
    [
        ("format_version", 2),
        ("architecture", "resnet50"),
    ],
)
def test_invalid_checkpoint_format(checkpoint, field, value):
    path, payload = checkpoint
    payload[field] = value

    with pytest.raises(ValueError, match="Unsupported checkpoint"):
        model.ResNetModel(path)


@pytest.mark.parametrize(
    "class_names",
    [
        "abcd",
        ["a", "b", "c"],
        ["a", "b", "c", "c"],
        ["a", "b", "c", ""],
        ["a", "b", "c", 123],
    ],
)
def test_invalid_checkpoint_classes(checkpoint, class_names):
    path, payload = checkpoint
    payload["class_names"] = class_names

    with pytest.raises(ValueError, match="four unique class names"):
        model.ResNetModel(path)


@pytest.mark.parametrize(
    "field",
    ["model_version", "dataset_snapshot_id"],
)
def test_missing_checkpoint_provenance(checkpoint, field):
    path, payload = checkpoint
    payload[field] = ""

    with pytest.raises(ValueError, match="missing model or dataset"):
        model.ResNetModel(path)


# --------------------------------------------------
# 3. Model configuration
# --------------------------------------------------

def test_unknown_model_mode():
    with pytest.raises(ValueError, match="Unknown VISION_MODE"):
        model.load_model("unsupported")


def test_model_environment_settings(monkeypatch):
    constructor = Mock()

    monkeypatch.setattr(model, "ResNetModel", constructor)
    monkeypatch.setenv("VISION_CHECKPOINT", "/test/best.pt")
    monkeypatch.setenv("VISION_DEVICE", "cpu")

    result = model.load_model("resnet18")

    constructor.assert_called_once_with("/test/best.pt", "cpu")
    assert result is constructor.return_value


def test_explicit_model_settings_override_environment(monkeypatch):
    constructor = Mock()

    monkeypatch.setattr(model, "ResNetModel", constructor)
    monkeypatch.setenv("VISION_CHECKPOINT", "/env/best.pt")
    monkeypatch.setenv("VISION_DEVICE", "cuda")

    model.load_model(
        "resnet18",
        checkpoint_path="/explicit/best.pt",
        device="cpu",
    )

    constructor.assert_called_once_with("/explicit/best.pt", "cpu")


# --------------------------------------------------
# 4. ResNet configuration and preprocessing
# --------------------------------------------------

def test_unknown_augmentation():
    with pytest.raises(ValueError, match="Unknown augmentation"):
        resnet.training_transform("unsupported")


def test_no_augmentation_matches_serving_transform():
    image = Image.new("RGB", (320, 280), "red")

    training = resnet.training_transform("none")(image)
    serving = resnet.image_transform()(image)

    assert training.shape == (3, 224, 224)
    assert training.dtype == torch.float32
    assert torch.equal(training, serving)


def test_invalid_trainable_configuration():
    with pytest.raises(ValueError, match="trainable must be"):
        resnet.build_resnet(
            4,
            pretrained=False,
            trainable="unsupported",
        )


# --------------------------------------------------
# 5. Device selection
# --------------------------------------------------

@pytest.mark.parametrize(
    "cuda_available,mps_available,expected",
    [
        (True, True, "cuda"),
        (False, True, "mps"),
        (False, False, "cpu"),
    ],
)
def test_auto_device_selection(
    monkeypatch,
    cuda_available,
    mps_available,
    expected,
):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: cuda_available,
    )

    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: mps_available,
    )

    assert resnet.select_device("auto").type == expected


def test_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(
        torch.cuda,
        "is_available",
        lambda: False,
    )

    with pytest.raises(ValueError, match="CUDA was requested"):
        resnet.select_device("cuda")


def test_unavailable_mps(monkeypatch):
    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: False,
    )

    with pytest.raises(ValueError, match="MPS was requested"):
        resnet.select_device("mps")
