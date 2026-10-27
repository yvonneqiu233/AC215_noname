"""Train and evaluate a ResNet-18 head using a previously frozen image manifest.

Only the final classifier is optimized. Validation loss selects best.pt; the
test set is evaluated after selection. Saved reports link weights, source
configuration, and dataset hashes so the serving model can be traced to a run.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from model import decode_image
from resnet import PREPROCESSING, build_resnet, image_transform, select_device
from vision import CLASSES, ROOT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load_manifest(prepared, data):
    """Reject changed data or leakage instead of silently creating another split."""
    manifest_path = prepared / "manifest.json"
    metadata = json.loads((prepared / "metadata.json").read_text()) #version, limitation
    if sha256(manifest_path) != metadata["manifest_sha256"]:
        raise ValueError("Manifest checksum does not match metadata")
    if metadata["class_order"] != CLASSES:
        raise ValueError("Unexpected dataset class order")
    rows = json.loads(manifest_path.read_text()) # image path, label, split
    seen_paths, groups, pixels = set(), {}, {}
    for row in rows:
        name, split = row["image_path"], row["split"]
        if split not in {"train", "val", "test"} or row["label"] not in CLASSES:
            raise ValueError(f"Invalid label or split: {name}")
        path = (data / name).resolve()
        if not path.is_relative_to(data.resolve()) or name in seen_paths:
            raise ValueError(f"Invalid or repeated image path: {name}")
        seen_paths.add(name)
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Image checksum changed: {name}")
        for assignments, key in [(groups, row["group_id"]), (pixels, row["pixel_sha256"])]:
            previous = assignments.setdefault(key, split)
            if previous != split:
                raise ValueError(f"Group or duplicate leakage across splits: {name}")
    for split in ("train", "val", "test"):
        if {r["label"] for r in rows if r["split"] == split} != set(CLASSES):
            raise ValueError(f"The {split} split must contain all four classes")
    return rows, metadata


class ManifestDataset(Dataset):
    """Read only the rows assigned to one split and transform images on demand."""
    def __init__(self, data, rows, split):
        self.data = data
        self.rows = [row for row in rows if row["split"] == split]
        self.transform = image_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (self.data / row["image_path"]).read_bytes()
        # Decode by content, including WebP files with a .jpg filename.
        image = decode_image(raw)
        return self.transform(image), CLASSES.index(row["label"]) # input image, answer of label


def run_epoch(model, loader, device, optimizer=None):
    """Run one pass; supplying an optimizer enables updates to the classifier.

    Return aggregate metrics plus ordered targets, predictions, and scores.
    Loss is weighted by batch size so a smaller final batch is not overcounted.
    """
    # Calling model.train() would update frozen BatchNorm running statistics.
    model.eval()
    model.fc.train(optimizer is not None)
    criterion = nn.CrossEntropyLoss()
    total_loss, targets, probabilities = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(images)
            loss = criterion(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        targets.extend(labels.cpu().tolist())
        probabilities.extend(logits.detach().softmax(dim=1).cpu().tolist())
    predicted = np.asarray(probabilities).argmax(axis=1).tolist()
    metrics = {
        "loss": total_loss / len(targets),
        "accuracy": accuracy_score(targets, predicted),
        "macro_f1": classification_report(
            targets, predicted, labels=list(range(len(CLASSES))),
            output_dict=True, zero_division=0,
        )["macro avg"]["f1-score"],
    }
    return metrics, targets, predicted, probabilities


def evaluate(model, loader, device):
    """Add per-class reports and image-level results using an unshuffled loader."""
    metrics, targets, predicted, probabilities = run_epoch(model, loader, device)
    metrics.update({
        "count": len(targets),
        "confusion_matrix": confusion_matrix(
            targets, predicted, labels=list(range(len(CLASSES))),
        ).tolist(),
        "per_class": classification_report(
            targets, predicted, labels=list(range(len(CLASSES))),
            target_names=CLASSES, output_dict=True, zero_division=0,
        ),
    })
    predictions = [
        {"image_path": row["image_path"], "true_label": CLASSES[target],
         "predicted_label": CLASSES[prediction],
         "class_probabilities": dict(zip(CLASSES, scores))}
        for row, target, prediction, scores in zip(
            loader.dataset.rows, targets, predicted, probabilities)
    ]
    return metrics, predictions


def train(args):
    """Verify the frozen data, fit the head, select weights, and save run artifacts."""
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.num_workers < 0 or args.threads < 1:
        raise ValueError("Epochs, batch size, learning rate and threads must be positive; workers >= 0")
    if args.output.exists():
        raise ValueError(f"Output already exists; choose a new run directory: {args.output}")
    # Control random initialization and shuffling. Different devices/library
    # versions may still produce different floating-point results.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = select_device(args.device)
    rows, metadata = load_manifest(args.prepared, args.data)
    datasets = {split: ManifestDataset(args.data, rows, split) for split in ("train", "val", "test")}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                          num_workers=args.num_workers, generator=generator if split == "train" else None)
        for split, dataset in datasets.items()
    }
    print(f"Device: {device}; split sizes: { {key: len(ds) for key, ds in datasets.items()} }", flush=True)
    model = build_resnet(len(CLASSES), pretrained=True).to(device)
    # Optimize only the new four-class head; backbone parameters stay frozen.
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("manifest.json", "metadata.json", "duplicates.json"):
        shutil.copy2(args.prepared / name, args.output / name)
    if (args.prepared / "conflicts.json").exists():
        shutil.copy2(args.prepared / "conflicts.json", args.output / "conflicts.json")
    config = {
        "architecture": "resnet18", "pretrained_weights": "IMAGENET1K_V1",
        "model_version": args.model_version, "class_names": CLASSES,
        "dataset_snapshot_id": metadata["manifest_sha256"],
        "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "optimizer": "Adam", "weight_decay": 0, "loss": "CrossEntropyLoss",
        "seed": args.seed, "device": str(device), "num_workers": args.num_workers,
        "threads": args.threads, "preprocessing": PREPROCESSING,
        "augmentation": "none", "batchnorm": "frozen_eval",
        "trainable_parameters": [name for name, param in model.named_parameters() if param.requires_grad],
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "selection": "minimum validation cross-entropy; earliest epoch wins ties",
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "source_sha256": {name: sha256(Path(__file__).parent / name) for name in
                          ("train.py", "resnet.py", "model.py", "vision.py", "main.py", "pyproject.toml", "uv.lock")},
    }
    write_json(args.output / "config.json", config)
    history, best_loss, best_epoch = [], float("inf"), None
    started = time.perf_counter()
    checkpoint_path = args.output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        training, *_ = run_epoch(model, loaders["train"], device, optimizer)
        validation, *_ = run_epoch(model, loaders["val"], device)
        history.append({"epoch": epoch, "train": training, "val": validation})
        write_json(args.output / "history.json", history)
        print(f"Epoch {epoch}/{args.epochs}: train loss={training['loss']:.4f}, "
              f"acc={training['accuracy']:.4f}; val loss={validation['loss']:.4f}, "
              f"acc={validation['accuracy']:.4f}", flush=True)
        # Strict improvement keeps the earlier checkpoint when losses tie.
        if validation["loss"] < best_loss:
            best_loss, best_epoch = validation["loss"], epoch
            torch.save({
                "format_version": 1, "architecture": "resnet18",
                "model_version": args.model_version, "class_names": CLASSES,
                "dataset_snapshot_id": metadata["manifest_sha256"],
                "preprocessing": PREPROCESSING, "best_epoch": epoch,
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            }, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    # The test set is evaluated only after selecting a checkpoint using validation.
    validation, val_predictions = evaluate(model, loaders["val"], device)
    test, test_predictions = evaluate(model, loaders["test"], device)
    # Select the trivial baseline from training labels, never from test labels.
    majority = Counter(row["label"] for row in datasets["train"].rows).most_common(1)[0][0]
    results = {
        "model_version": args.model_version, "model_sha256": sha256(checkpoint_path),
        "dataset_snapshot_id": metadata["manifest_sha256"], "class_order": CLASSES,
        "best_epoch": best_epoch, "validation": validation, "test": test,
        "majority_baseline": {"label_from_training": majority,
            "test_accuracy": sum(row["label"] == majority for row in datasets["test"].rows) / len(datasets["test"])},
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": metadata["limitations"] + [
            "Single fixed-seed exploratory baseline; probabilities are not calibrated."
        ],
    }
    write_json(args.output / "metrics.json", results)
    write_json(args.output / "predictions.json", {"val": val_predictions, "test": test_predictions})
    print(json.dumps({"best_epoch": best_epoch, "test_accuracy": test["accuracy"],
                      "test_macro_f1": test["macro_f1"], "checkpoint": str(checkpoint_path)}, indent=2), flush=True)
    return results


def main():
    """Expose training settings without recomputing the prepared data split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/vision/MC-SCMNet/datasets")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/vision/prepared-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/vision/resnet18-v1")
    parser.add_argument("--model-version", default="resnet18-v1")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        train(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
