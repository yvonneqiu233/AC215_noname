
"""Create a synthetic ResNet checkpoint for integration testing only."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/app")

from resnet import PREPROCESSING, build_resnet


# Match the production class order defined in vision/vision.py.
CLASSES = ["Diarrhoea", "LackOfWater", "Normal", "SoftPoop"]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)

    output = Path("/fixtures/best.pt")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Random weights are used only to test the inference contract.
    network = build_resnet(len(CLASSES), pretrained=False)

    torch.save(
        {
            "format_version": 1,
            "architecture": "resnet18",
            "model_version": "synthetic-test-only",
            "class_names": CLASSES,
            "dataset_snapshot_id": "synthetic",
            "preprocessing": PREPROCESSING,
            "state_dict": network.state_dict(),
        },
        output,
    )

    print(f"Synthetic checkpoint created: {output}")


if __name__ == "__main__":
    main()
