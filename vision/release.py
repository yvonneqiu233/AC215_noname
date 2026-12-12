"""Approve a completed training run and verify its served model identity."""
import argparse
import json
import re
from pathlib import Path

from cloud_train import file_sha256, parse_gcs


MIN_VALIDATION_MACRO_F1 = 0.75


def approve(completion, checkpoint, version, manifest_sha256, output_uri):
    parse_gcs(output_uri)
    if completion["status"] != "succeeded" or completion["model_version"] != version:
        raise ValueError("Expected a successful training receipt for the requested model")
    if completion["dataset_snapshot_id"] != manifest_sha256:
        raise ValueError("Training used a different dataset manifest")
    score = completion["validation_macro_f1"]
    if type(score) not in (float, int) or not MIN_VALIDATION_MACRO_F1 <= score <= 1:
        raise ValueError(f"Validation macro-F1 {score!r} fails the {MIN_VALIDATION_MACRO_F1} gate")
    digest = file_sha256(checkpoint)
    if not checkpoint.stat().st_size or digest != completion["model_sha256"]:
        raise ValueError("Candidate checkpoint failed its integrity check")
    return {
        "model_version": version,
        "model_sha256": digest,
        "dataset_snapshot_id": manifest_sha256,
        "checkpoint_uri": output_uri.rstrip("/") + "/best.pt",
        "validation_macro_f1": score,
        "minimum_validation_macro_f1": MIN_VALIDATION_MACRO_F1,
    }


def verify_prediction(release, prediction):
    if prediction.get("status") != "success" or prediction.get("model_mode") != "resnet18":
        raise ValueError("Vision API did not serve a successful ResNet prediction")
    for key in ("model_version", "model_sha256", "dataset_snapshot_id"):
        if prediction.get(key) != release[key]:
            raise ValueError(f"Deployed prediction has unexpected {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    candidate = sub.add_parser("approve")
    candidate.add_argument("completion", type=Path)
    candidate.add_argument("checkpoint", type=Path)
    candidate.add_argument("version")
    candidate.add_argument("manifest_sha256")
    candidate.add_argument("output_uri")
    verify = sub.add_parser("verify")
    verify.add_argument("release", type=Path)
    verify.add_argument("prediction", type=Path)
    args = parser.parse_args()
    if args.command == "approve":
        if not re.fullmatch("[0-9a-f]{64}", args.manifest_sha256):
            parser.error("Expected a SHA-256 manifest digest")
        result = approve(json.loads(args.completion.read_text()), args.checkpoint, args.version,
                         args.manifest_sha256, args.output_uri)
        print(json.dumps(result, indent=2))
    else:
        verify_prediction(json.loads(args.release.read_text()), json.loads(args.prediction.read_text()))


if __name__ == "__main__":
    main()
