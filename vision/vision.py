"""Prepare a reproducible image manifest for the separate training script.

Run from any directory; default paths are relative to the PawGuide repository.
Source images remain unchanged. Outputs record retained samples, exclusions,
hashes, and fixed train/validation/test assignments; this script does not train.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import warnings
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
# This order defines class indices in training and is saved in each checkpoint.
CLASSES = ["Diarrhoea", "LackOfWater", "Normal", "SoftPoop"]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 24_000_000  # Offline dataset includes two 3936 x 5248 images.


def digest(raw: bytes) -> str:
    """Hash bytes for source-file integrity or normalized-pixel duplicate checks."""
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    """Serialize consistently so equivalent manifests produce the same hash."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()


def read_groups(path: Path | None) -> dict[str, str]:
    """Read optional image-to-dog/capture IDs used to keep related images together."""
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"image_path", "group_id"} <= set(reader.fieldnames or []):
            raise ValueError("Groups CSV needs image_path,group_id columns")
        result = {}
        for row in reader:
            name, group = row["image_path"].strip(), row["group_id"].strip()
            if not name or not group or name in result:
                raise ValueError(f"Empty or repeated group mapping: {name}")
            result[name] = group
        return result


def scan_images(data: Path, groups: dict, grouped: bool, exclude_conflicting_labels=False):
    """Validate images and return retained rows, duplicate records, and conflicts.

    Duplicate identity is based on decoded, oriented RGB pixels, so differently
    encoded copies can match. Near-duplicates are not detected. Conflicting
    labels fail by default or exclude every copy when explicitly requested.
    """
    rows, duplicates, conflicts, pixels_seen = [], [], [], {}
    image_names = set()
    for label in CLASSES:
        folder = data / label
        if not folder.is_dir():
            raise ValueError(f"Missing class directory: {folder}")
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if not path.resolve().is_relative_to(data.resolve()):
                raise ValueError(f"Image points outside dataset: {path}")
            name = path.relative_to(data).as_posix()
            image_names.add(name)
            if grouped and name not in groups:
                raise ValueError(f"No group_id for {name}")
            if path.stat().st_size > MAX_BYTES:
                raise ValueError(f"Image exceeds 10 MiB: {name}")
            raw = path.read_bytes()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(path) as original:
                        actual_format = original.format
                        if actual_format not in IMAGE_FORMATS:
                            raise ValueError("Actual file format must be JPEG, PNG or WebP")
                        if original.width * original.height > MAX_PIXELS:
                            raise ValueError(f"Image exceeds {MAX_PIXELS:,} pixels")
                        if min(original.size) < 8:
                            raise ValueError("Image is smaller than 8 x 8")
                        original.load()
                        image = ImageOps.exif_transpose(original).convert("RGB")
                        pixel_hash = digest(str(image.size).encode() + image.tobytes())
                        width, height = image.size
            except Exception as exc:
                raise ValueError(f"Invalid image {name}: {exc}") from exc
            row = {
                "image_path": name, "label": label,
                "group_id": groups[name] if grouped else f"image:{pixel_hash}",
                "sha256": digest(raw), "pixel_sha256": pixel_hash,
                "width": width, "height": height, "image_format": actual_format,
            }
            pixels_seen.setdefault(pixel_hash, []).append(row)
    if grouped and set(groups) != image_names:
        raise ValueError("Groups CSV contains paths not found in this dataset")
    for pixel_hash, copies in pixels_seen.items():
        if len({row["label"] for row in copies}) > 1:
            if not exclude_conflicting_labels:
                names = " / ".join(row["image_path"] for row in copies)
                raise ValueError(f"Conflicting duplicate labels: {names}")
            # Exclude every copy rather than arbitrarily deciding which label is true.
            conflicts.append({
                "pixel_sha256": pixel_hash,
                "reason": "identical decoded pixels with conflicting source labels",
                "excluded": copies,
            })
            continue
        if grouped and len({row["group_id"] for row in copies}) > 1:
            raise ValueError(f"Duplicate has different groups; reconcile groups first: {copies[0]['image_path']}")
        retained, *extra = copies
        rows.append(retained)
        duplicates.extend({"removed": row["image_path"], "kept": retained["image_path"]}
                          for row in extra)
    return rows, duplicates, conflicts


def split_rows(rows: list[dict], grouped: bool, seed: int) -> list[dict]:
    """Assign approximately 60/20/20 splits while preserving class coverage.

    Known groups stay in one split. Without dog/capture IDs, grouping exact
    duplicates cannot establish that validation/test contain unseen dogs.
    """
    if grouped:
        # Approx. 20% test, then 25% of the remaining 80% for validation.
        def holdout(records, folds):
            for label in CLASSES:
                count = len({r["group_id"] for r in records if r["label"] == label})
                if count < folds:
                    raise ValueError(f"Need >= {folds} groups containing {label}")
            splitter = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
            left, right = next(splitter.split(
                [0] * len(records),
                [r["label"] for r in records],
                [r["group_id"] for r in records],
            ))
            return [records[i] for i in left], [records[i] for i in right]

        train_val, test = holdout(rows, 5)
        train, val = holdout(train_val, 4)
    else:
        train_val, test = train_test_split(
            rows, test_size=0.2, random_state=seed,
            stratify=[r["label"] for r in rows],
        )
        train, val = train_test_split(
            train_val, test_size=0.25, random_state=seed,
            stratify=[r["label"] for r in train_val],
        )
    result, assignments = [], {}
    for split, records in [("train", train), ("val", val), ("test", test)]:
        if {r["label"] for r in records} != set(CLASSES):
            raise ValueError(f"{split} lacks classes; review group composition/data coverage")
        for row in records:
            group = row["group_id"]
            if group in assignments and assignments[group] != split:
                raise ValueError(f"Group leakage: {group}")
            assignments[group] = split
            result.append({**row, "split": split})
    return sorted(result, key=lambda r: r["image_path"])


def upstream_commit(data: Path):
    """Record an available Git source revision as additional dataset provenance."""
    # Do not accidentally record the enclosing PawGuide repository's revision.
    try:
        top = subprocess.check_output(
            ["git", "-C", str(data), "rev-parse", "--show-toplevel"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if Path(top).resolve() == data.parent.resolve():
            return subprocess.check_output(
                ["git", "-C", str(data), "rev-parse", "HEAD"], text=True
            ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return None


def prepare(args):
    """Validate everything before writing a new, non-overwriting manifest version."""
    if args.output.exists():
        raise ValueError(f"Output already exists; reuse it or choose a new --output: {args.output}")
    grouped = args.groups is not None
    if not grouped and not args.allow_image_level_split:
        raise ValueError(
            "Provide --groups, or explicitly use --allow-image-level-split for "
            "exploratory experiments without known dog/capture IDs."
        )
    groups = read_groups(args.groups)
    exclude_conflicts = getattr(args, "exclude_conflicting_labels", False)
    rows, duplicates, conflicts = scan_images(args.data, groups, grouped, exclude_conflicts)
    manifest = split_rows(rows, grouped, args.seed)
    manifest_raw = json_bytes(manifest)
    summary = {
        split: dict(Counter(r["label"] for r in manifest if r["split"] == split))
        for split in ["train", "val", "test"]
    }
    metadata = {
        "dataset_id": "dfml-public-subset",
        "source_url": "https://github.com/ZhouGuoXiong/MC-SCMNet",
        "source_commit": upstream_commit(args.data),
        "class_order": CLASSES, "seed": args.seed,
        "split_method": "stratified_group" if grouped else "stratified_image_exploratory",
        "group_mapping_sha256": digest(args.groups.read_bytes()) if grouped else None,
        "manifest_sha256": digest(manifest_raw),
        "class_counts": summary, "duplicates_removed": len(duplicates),
        "conflicting_label_policy": "exclude_all_copies" if exclude_conflicts else "error",
        "conflicting_pixel_groups": len(conflicts),
        "conflicting_images_excluded": sum(len(group["excluded"]) for group in conflicts),
        "image_format_counts": dict(Counter(r["image_format"] for r in manifest)),
        "limitations": [
            "Labels are inherited from source folders and have not been expert-reviewed here.",
            "Only exact decoded-pixel duplicates are detected; review near-duplicates separately.",
            "Dataset usage rights and label definitions must be confirmed with the source.",
        ] + ([
            "Group IDs are supplied externally; inferred visual groups are not verified dog identities.",
            "Grouping reduces identified overlap but cannot guarantee the absence of undetected near-duplicates."
        ] if grouped else [
            "Dog/capture identity is unknown; scores cannot establish generalization to unseen dogs."
        ]),
    }
    # No files are written until all validation and split checks succeed.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_bytes(manifest_raw) # validated image paths, labels, hashes, and fixed split
    (args.output / "metadata.json").write_bytes(json_bytes(metadata))
    (args.output / "duplicates.json").write_bytes(json_bytes(duplicates))
    (args.output / "conflicts.json").write_bytes(json_bytes(conflicts))
    if grouped:
        (args.output / "groups.csv").write_bytes(args.groups.read_bytes())
    print(json.dumps({"output": str(args.output), **metadata}, indent=2))


def main():
    """Parse the preparation command and require an explicit ungrouped-split opt-in."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/vision/MC-SCMNet/datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "data/vision/prepared-v1")
    parser.add_argument("--groups", type=Path)
    parser.add_argument("--allow-image-level-split", action="store_true")
    parser.add_argument("--exclude-conflicting-labels", action="store_true",
                        help="Exclude all copies of conflicting-label pixel duplicates and record conflicts.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        prepare(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
