"""Audit a restored raw snapshot and validate shared training preprocessing.

Outputs are versioned directories, never overwritten. Tensors are checked in
memory, matching training's on-demand transform rather than storing a second
image dataset. A completion record is written only after every image passes.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch

from resnet import PREPROCESSING, image_transform
from vision import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-pointer", type=Path, required=True)
    args = parser.parse_args()
    # Require the version identifier before doing any output-producing work.
    pointer = args.snapshot_pointer.read_text()
    args.groups = None
    args.allow_image_level_split = True
    args.exclude_conflicting_labels = True
    args.seed = 42
    torch.set_num_threads(4)
    prepare(args)

    rows = json.loads((args.output / "manifest.json").read_text())
    transform = image_transform()
    example = None
    for row in rows:
        path = args.data / row["image_path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Image changed after audit: {path}")
        with Image.open(path) as image:
            tensor = transform(ImageOps.exif_transpose(image).convert("RGB"))
        if (tuple(tensor.shape) != (3, 224, 224)
                or tensor.dtype != torch.float32
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid preprocessed tensor: {path}")
        if example is None:
            example = {
                "image_path": row["image_path"],
                "input_sha256": row["sha256"],
                "label": row["label"], "split": row["split"],
                "output_shape": list(tensor.shape), "output_dtype": str(tensor.dtype),
                "output_min": tensor.min().item(), "output_max": tensor.max().item(),
            }

    result = {
        "status": "completed", "images_preprocessed": len(rows),
        "raw_snapshot_pointer": pointer,
        "manifest_sha256": hashlib.sha256((args.output / "manifest.json").read_bytes()).hexdigest(),
        "preprocessing": PREPROCESSING, "example": example,
        "tensor_storage": "Computed and validated in memory; regenerated during training.",
    }
    (args.output / "preprocessing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
