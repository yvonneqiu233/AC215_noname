"""Train a ResNet-18 head or fine-tune layer4 using a frozen image manifest.

The configured validation metric selects best.pt; the
test set is evaluated after selection. Saved reports link weights, source
configuration, and dataset hashes so the serving model can be traced to a run.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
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
from resnet import (PREPROCESSING, TRAIN_AUGMENTATION, build_resnet, image_transform,
                    training_transform, select_device)
from vision import CLASSES, ROOT


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def load_initial_weights(model, path, dataset_snapshot_id):
    """Reject incompatible checkpoints before continuing supervised training."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"format_version": 1, "architecture": "resnet18", "class_names": CLASSES,
                "preprocessing": PREPROCESSING, "dataset_snapshot_id": dataset_snapshot_id}
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            raise ValueError(f"Initialization checkpoint has incompatible {key}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return {"path": str(path.resolve()), "sha256": sha256(path),
            "model_version": checkpoint["model_version"], "best_epoch": checkpoint.get("best_epoch")}


def build_optimizer(model, head_lr, backbone_lr):
    """Use a smaller learning rate for the pretrained final residual stage."""
    groups = [{"params": list(model.fc.parameters()), "lr": head_lr, "name": "fc"}]
    layer4 = [p for p in model.layer4.parameters() if p.requires_grad]
    if layer4:
        groups.append({"params": layer4, "lr": backbone_lr, "name": "layer4"})
    return torch.optim.Adam(groups)


def tracking_metrics(prefix, metrics):
    """Flatten only useful numeric metrics for W&B charts."""
    result = {f"{prefix}/{key}": metrics[key] for key in ("loss", "accuracy", "macro_f1")}
    for name in CLASSES:
        result[f"{prefix}/{name}/f1"] = metrics["per_class_f1"][name]
        result[f"{prefix}/{name}/recall"] = metrics["per_class_recall"][name]
    return result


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
    def __init__(self, data, rows, split, augmentation="none"):
        self.data = data
        self.rows = [row for row in rows if row["split"] == split]
        self.transform = training_transform(augmentation) if split == "train" else image_transform()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (self.data / row["image_path"]).read_bytes()
        # Decode by content, including WebP files with a .jpg filename.
        image = decode_image(raw)
        return self.transform(image), CLASSES.index(row["label"]) # input image, answer of label


def run_epoch(model, loader, device, optimizer=None):
    """Run one pass; supplying an optimizer updates unfrozen parameters.

    Return aggregate metrics plus ordered targets, predictions, and scores.
    Loss is weighted by batch size so a smaller final batch is not overcounted.
    """
    # Eval freezes BN running statistics, not gradients. In layer4 mode its
    # convolution and BN affine parameters still receive gradient updates.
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
    report = classification_report(targets, predicted, labels=list(range(len(CLASSES))),
                                   target_names=CLASSES, output_dict=True, zero_division=0)
    metrics = {
        "loss": total_loss / len(targets),
        "accuracy": accuracy_score(targets, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class_f1": {name: report[name]["f1-score"] for name in CLASSES},
        "per_class_recall": {name: report[name]["recall"] for name in CLASSES},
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
    """Finish experiment tracking on success or failure."""
    with ExitStack() as stack:
        return _train(args, stack)


def selection_score(metrics, selection):
    """Maximize one predeclared criterion; ties retain the earlier epoch."""
    if selection == "macro_f1":
        return metrics["macro_f1"]
    if selection == "loss":
        return -metrics["loss"]
    raise ValueError("Unknown selection metric")


def _train(args, stack):
    """Verify frozen data, train, select weights, and save run artifacts."""
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.backbone_lr <= 0 or args.num_workers < 0 or args.threads < 1:
        raise ValueError("Epochs, batch size, learning rate and threads must be positive; workers >= 0")
    if args.patience < 0:
        raise ValueError("Patience must be nonnegative; zero disables early stopping")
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
    datasets = {split: ManifestDataset(args.data, rows, split, args.augmentation)
                for split in ("train", "val", "test")}
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        split: DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                          num_workers=args.num_workers, generator=generator if split == "train" else None)
        for split, dataset in datasets.items()
    }
    print(f"Device: {device}; split sizes: { {key: len(ds) for key, ds in datasets.items()} }", flush=True)
    model = build_resnet(len(CLASSES), pretrained=args.init_checkpoint is None,
                         trainable=args.trainable)
    initialization = None
    if args.init_checkpoint is not None:
        initialization = load_initial_weights(model, args.init_checkpoint, metadata["manifest_sha256"])
    model.to(device)
    optimizer = build_optimizer(model, args.lr, args.backbone_lr)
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
        "trainable": args.trainable, "initialization_checkpoint": initialization,
        "backbone_learning_rate": args.backbone_lr if args.trainable == "layer4" else None,
        "optimizer_groups": [{"name": g["name"], "lr": g["lr"]} for g in optimizer.param_groups],
        "optimizer": "Adam", "weight_decay": 0, "loss": "CrossEntropyLoss",
        "seed": args.seed, "device": str(device), "num_workers": args.num_workers,
        "threads": args.threads, "preprocessing": PREPROCESSING,
        "augmentation": args.augmentation,
        "augmentation_parameters": TRAIN_AUGMENTATION[args.augmentation],
        "early_stopping_patience": args.patience, "batchnorm": "frozen_eval",
        "batchnorm_affine": "layer4_trainable" if args.trainable == "layer4" else "frozen",
        "wandb_mode": args.wandb_mode, "wandb_project": args.wandb_project,
        "limitations": args.limitation,
        "trainable_parameters": [name for name, param in model.named_parameters() if param.requires_grad],
        "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "selection": args.selection, "selection_ties": "earliest epoch",
        "torch_version": str(torch.__version__), "torchvision_version": str(torchvision.__version__),
        "source_sha256": {name: sha256(Path(__file__).parent / name) for name in
                          ("train.py", "resnet.py", "model.py", "vision.py", "main.py", "pyproject.toml", "uv.lock")},
    }
    write_json(args.output / "config.json", config)
    tracker = None
    if args.wandb_mode != "disabled":
        import wandb
        tracker = stack.enter_context(wandb.init(
            project=args.wandb_project, entity=args.wandb_entity, name=args.model_version,
            mode=args.wandb_mode, dir=str(args.output.resolve()), config=config,
        ))
        write_json(args.output / "tracking.json", {"provider": "wandb", "mode": args.wandb_mode,
                   "run_id": tracker.id, "directory": tracker.dir,
                   "url": tracker.url if args.wandb_mode == "online" else None})
    history, best_score, best_epoch, stale_epochs = [], -float("inf"), None, 0
    started = time.perf_counter()
    checkpoint_path = args.output / "best.pt"
    for epoch in range(1, args.epochs + 1):
        training, *_ = run_epoch(model, loaders["train"], device, optimizer)
        validation, *_ = run_epoch(model, loaders["val"], device)
        history.append({"epoch": epoch, "train": training, "val": validation})
        write_json(args.output / "history.json", history)
        if tracker is not None:
            tracker.log({"epoch": epoch, **tracking_metrics("train", training),
                         **tracking_metrics("val", validation)}, step=epoch)
        print(f"Epoch {epoch}/{args.epochs}: train loss={training['loss']:.4f}, "
              f"acc={training['accuracy']:.4f}; val loss={validation['loss']:.4f}, "
              f"acc={validation['accuracy']:.4f}", flush=True)
        # Strict improvement keeps the earlier checkpoint when losses tie.
        score = selection_score(validation, args.selection)
        if score > best_score:
            best_score, best_epoch, stale_epochs = score, epoch, 0
            torch.save({
                "format_version": 1, "architecture": "resnet18",
                "model_version": args.model_version, "class_names": CLASSES,
                "dataset_snapshot_id": metadata["manifest_sha256"],
                "preprocessing": PREPROCESSING, "best_epoch": epoch,
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            }, checkpoint_path)
        else:
            stale_epochs += 1
        if args.patience and stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}; selected epoch {best_epoch}", flush=True)
            break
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
        "epochs_completed": len(history),
        "majority_baseline": {"label_from_training": majority,
            "test_accuracy": sum(row["label"] == majority for row in datasets["test"].rows) / len(datasets["test"])},
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": metadata["limitations"] + [
            "Single fixed-seed exploratory run; probabilities are not calibrated."
        ] + args.limitation,
    }
    write_json(args.output / "metrics.json", results)
    write_json(args.output / "predictions.json", {"val": val_predictions, "test": test_predictions})
    if tracker is not None:
        tracker.log({**tracking_metrics("selected_val", validation),
                     **tracking_metrics("test", test)}, step=args.epochs + 1)
        tracker.summary.update({"best_epoch": best_epoch, "model_sha256": results["model_sha256"]})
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
    parser.add_argument("--augmentation", choices=["none", "light"], default="none")
    parser.add_argument("--selection", choices=["loss", "macro_f1"], default="loss")
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many epochs without selection-metric improvement; 0 disables")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--trainable", choices=["head", "layer4"], default="head")
    parser.add_argument("--backbone-lr", type=float, default=0.00001)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--wandb-mode", choices=["disabled", "offline", "online"], default="disabled")
    parser.add_argument("--wandb-project", default="pawguide-vision")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--limitation", action="append", default=[],
                        help="Additional known evaluation caveat recorded in the run artifacts")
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
