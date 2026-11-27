
"""Tests for training data packaging and cloud job orchestration.

Use temporary files and mocked cloud dependencies.
No real training jobs, GCS requests, or credentials are required.
"""

import hashlib
import json
import sys
import tarfile
from unittest.mock import Mock

import pytest
from google.cloud import storage

import cloud_train
import package_training_data as packaging


# --------------------------------------------------
# 1. Dataset packaging and integrity
# --------------------------------------------------

def test_file_sha256(tmp_path):
    path = tmp_path / "sample.txt"
    content = b"pawguide-training-data"
    path.write_bytes(content)

    expected = hashlib.sha256(content).hexdigest()

    assert cloud_train.file_sha256(path) == expected


def test_checksum_changes_when_file_changes(tmp_path):
    path = tmp_path / "sample.txt"

    path.write_bytes(b"original")
    original = cloud_train.file_sha256(path)

    path.write_bytes(b"modified")
    modified = cloud_train.file_sha256(path)

    assert original != modified


@pytest.fixture
def packaging_inputs(monkeypatch, tmp_path):
    """Create a small synthetic prepared dataset."""

    data = tmp_path / "data"
    prepared = tmp_path / "prepared"
    output = tmp_path / "bundles" / "dataset.tar"

    data.mkdir()
    prepared.mkdir()

    retained = data / "normal" / "image.jpg"
    retained.parent.mkdir()
    retained.write_bytes(b"retained-image")

    excluded = data / "normal" / "duplicate.jpg"
    excluded.write_bytes(b"excluded-image")

    rows = [{"image_path": "normal/image.jpg"}]
    metadata = {"manifest_sha256": "test-manifest-hash"}

    (prepared / "manifest.json").write_text(json.dumps(rows))
    (prepared / "metadata.json").write_text(json.dumps(metadata))

    load_manifest = Mock(return_value=(rows, metadata))

    monkeypatch.setattr(
        packaging,
        "load_manifest",
        load_manifest,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "package_training_data.py",
            "--data", str(data),
            "--prepared", str(prepared),
            "--output", str(output),
        ],
    )

    return data, prepared, output, load_manifest


def test_package_retained_images_only(packaging_inputs):
    data, prepared, output, load_manifest = packaging_inputs

    packaging.main()

    load_manifest.assert_called_once_with(prepared, data)

    with tarfile.open(output) as archive:
        names = archive.getnames()

        assert "raw/normal/image.jpg" in names
        assert "raw/normal/duplicate.jpg" not in names
        assert "prepared/manifest.json" in names
        assert "prepared/metadata.json" in names

        content = archive.extractfile(
            "raw/normal/image.jpg"
        ).read()

        assert content == b"retained-image"


def test_package_metadata(packaging_inputs):
    _, _, output, _ = packaging_inputs

    packaging.main()

    metadata = json.loads(
        output.with_suffix(".json").read_text()
    )

    assert metadata["retained_images"] == 1
    assert metadata["manifest_sha256"] == "test-manifest-hash"
    assert metadata["bytes"] == output.stat().st_size
    assert metadata["sha256"] == cloud_train.file_sha256(output)


@pytest.mark.parametrize("existing_file", ["archive", "metadata"])
def test_package_rejects_existing_output(
    packaging_inputs,
    existing_file,
):
    _, _, output, load_manifest = packaging_inputs

    output.parent.mkdir(parents=True)

    path = (
        output
        if existing_file == "archive"
        else output.with_suffix(".json")
    )

    path.write_bytes(b"existing")

    with pytest.raises(ValueError, match="Choose a new bundle"):
        packaging.main()

    load_manifest.assert_not_called()
    assert path.read_bytes() == b"existing"


# --------------------------------------------------
# 2. Mock cloud training environment
# --------------------------------------------------

@pytest.fixture
def cloud_job(monkeypatch, tmp_path):
    """Simulate GCS storage and a training subprocess."""

    work = tmp_path / "work"

    # Create a real dataset archive.
    source = tmp_path / "source"
    source.mkdir()

    image = source / "image.jpg"
    image.write_bytes(b"synthetic-image")

    archive = tmp_path / "input.tar"

    with tarfile.open(archive, "w") as tar:
        tar.add(image, arcname="raw/normal/image.jpg")

    checksum = cloud_train.file_sha256(archive)

    # Mock source and destination buckets.
    client = Mock()
    input_bucket = Mock()
    output_bucket = Mock()
    input_blob = Mock()

    input_blob.generation = 123
    input_bucket.blob.return_value = input_blob

    client.bucket.side_effect = {
        "input-bucket": input_bucket,
        "output-bucket": output_bucket,
    }.__getitem__

    # Copy the local archive instead of downloading from GCS.
    def download(destination, **kwargs):
        destination.write_bytes(archive.read_bytes())

    input_blob.download_to_filename.side_effect = download

    uploaded_blobs = {}

    def output_blob(name):
        if name not in uploaded_blobs:
            uploaded_blobs[name] = Mock()

        return uploaded_blobs[name]

    output_bucket.blob.side_effect = output_blob

    monkeypatch.setattr(
        storage,
        "Client",
        Mock(return_value=client),
    )

    # Simulate a successful training process.
    process = Mock()
    process.stdout = ["Training completed\n"]
    process.wait.return_value = 0

    def fake_popen(command, **kwargs):
        output = work / "run"
        output.mkdir()

        metrics = {
            "model_sha256": "test-model-hash",
            "dataset_snapshot_id": "test-snapshot",
            "validation": {"macro_f1": 0.80},
            "test": {"macro_f1": 0.72},
        }

        (output / "metrics.json").write_text(
            json.dumps(metrics)
        )

        (output / "best.pt").write_bytes(
            b"synthetic-weights"
        )

        return process

    popen = Mock(side_effect=fake_popen)

    monkeypatch.setattr(
        cloud_train.subprocess,
        "Popen",
        popen,
    )

    argv = [
        "cloud_train.py",
        "--bundle-uri", "gs://input-bucket/data.tar",
        "--bundle-sha256", checksum,
        "--output-uri", "gs://output-bucket/test-run",
        "--model-version", "test-v1",
        "--wandb-mode", "disabled",
        "--work", str(work),
    ]

    monkeypatch.setattr(sys, "argv", argv)

    return {
        "work": work,
        "argv": argv,
        "input_blob": input_blob,
        "uploaded_blobs": uploaded_blobs,
        "process": process,
        "popen": popen,
    }


def read_uploaded_json(job, name):
    """Read the JSON payload sent to a mocked GCS blob."""

    blob = job["uploaded_blobs"][f"test-run/{name}"]

    args = blob.upload_from_string.call_args.args

    return json.loads(args[0])


# --------------------------------------------------
# 3. Successful cloud training workflow
# --------------------------------------------------

def test_cloud_training_success(cloud_job):
    cloud_train.main()

    completion = read_uploaded_json(
        cloud_job,
        "completion.json",
    )

    assert completion["status"] == "succeeded"
    assert completion["error_type"] is None
    assert completion["model_version"] == "test-v1"
    assert completion["model_sha256"] == "test-model-hash"
    assert completion["dataset_snapshot_id"] == "test-snapshot"
    assert completion["validation_macro_f1"] == 0.80
    assert completion["test_macro_f1"] == 0.72


def test_cloud_training_download_generation(cloud_job):
    cloud_train.main()

    blob = cloud_job["input_blob"]

    blob.reload.assert_called_once()

    blob.download_to_filename.assert_called_once_with(
        cloud_job["work"] / "data.tar",
        if_generation_match=123,
    )


def test_cloud_training_command(cloud_job):
    cloud_train.main()

    command = cloud_job["popen"].call_args.args[0]

    assert command[0] == sys.executable
    assert command[1].endswith("train.py")

    expected = {
        "--model-version": "test-v1",
        "--trainable": "layer4",
        "--augmentation": "light",
        "--epochs": "10",
        "--device": "cpu",
        "--seed": "42",
        "--wandb-mode": "disabled",
    }

    for flag, value in expected.items():
        assert command[command.index(flag) + 1] == value


def test_cloud_training_uploads_artifacts(cloud_job):
    cloud_train.main()

    blobs = cloud_job["uploaded_blobs"]

    for name in [
        "cloud_context.json",
        "training.log",
        "metrics.json",
        "best.pt",
    ]:
        blob = blobs[f"test-run/{name}"]

        blob.upload_from_filename.assert_called_once()

        assert (
            blob.upload_from_filename.call_args.kwargs[
                "if_generation_match"
            ] == 0
        )

    log = cloud_job["work"] / "training.log"

    assert "Training completed" in log.read_text()


def test_cloud_training_records_start_metadata(cloud_job):
    cloud_train.main()

    started = read_uploaded_json(
        cloud_job,
        "started.json",
    )

    assert started["model_version"] == "test-v1"
    assert len(started["bundle_sha256"]) == 64

    blob = cloud_job["uploaded_blobs"]["test-run/started.json"]

    assert (
        blob.upload_from_string.call_args.kwargs[
            "if_generation_match"
        ] == 0
    )


# --------------------------------------------------
# 4. Cloud training failure handling
# --------------------------------------------------

def test_cloud_training_checksum_mismatch(cloud_job):
    argv = cloud_job["argv"]

    argv[argv.index("--bundle-sha256") + 1] = "incorrect"

    with pytest.raises(ValueError, match="checksum mismatch"):
        cloud_train.main()

    cloud_job["popen"].assert_not_called()

    completion = read_uploaded_json(
        cloud_job,
        "completion.json",
    )

    assert completion["status"] == "failed"
    assert completion["error_type"] == "ValueError"


def test_cloud_training_subprocess_failure(cloud_job):
    cloud_job["process"].wait.return_value = 1

    with pytest.raises(RuntimeError, match="subprocess failed"):
        cloud_train.main()

    completion = read_uploaded_json(
        cloud_job,
        "completion.json",
    )

    assert completion["status"] == "failed"
    assert completion["error_type"] == "RuntimeError"

    # Preserve the training log for debugging.
    blob = cloud_job["uploaded_blobs"]["test-run/training.log"]

    blob.upload_from_filename.assert_called_once()


def test_cloud_training_download_failure(cloud_job):
    cloud_job["input_blob"].download_to_filename.side_effect = (
        ConnectionError("Download failed")
    )

    with pytest.raises(ConnectionError, match="Download failed"):
        cloud_train.main()

    cloud_job["popen"].assert_not_called()

    completion = read_uploaded_json(
        cloud_job,
        "completion.json",
    )

    assert completion["status"] == "failed"
    assert completion["error_type"] == "ConnectionError"


def test_online_tracking_requires_configuration(cloud_job):
    argv = cloud_job["argv"]

    argv[argv.index("--wandb-mode") + 1] = "online"

    with pytest.raises(SystemExit) as exc:
        cloud_train.main()

    assert exc.value.code == 2

    storage.Client.assert_not_called()
