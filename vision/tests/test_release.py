"""Release decisions must bind validation performance to the actual served weights."""
import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from release import approve, verify_prediction


class VisionReleaseTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "best.pt"
        self.path.write_bytes(b"candidate model")
        self.manifest = "a" * 64
        self.completion = {
            "status": "succeeded", "model_version": "candidate",
            "model_sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "dataset_snapshot_id": self.manifest, "validation_macro_f1": 0.75,
            "test_macro_f1": 0.99,
        }

    def approve(self):
        return approve(self.completion, self.path, "candidate", self.manifest, "gs://bucket/run")

    def test_boundary_passes_with_exact_artifact_identity(self):
        self.completion["test_macro_f1"] = 0.1
        release = self.approve()
        self.assertEqual(release["checkpoint_uri"], "gs://bucket/run/best.pt")
        self.assertEqual(release["model_sha256"], self.completion["model_sha256"])
        verify_prediction(release, dict(self.completion, model_mode="resnet18", status="success"))

    def test_rejects_low_and_invalid_validation_scores(self):
        for score in (0.74999, -1, 1.01, float("nan"), float("inf"), None, True):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "macro-F1"):
                self.completion["validation_macro_f1"] = score
                self.approve()

    def test_rejects_incomplete_or_wrong_run(self):
        for field, value in (("status", "failed"), ("model_version", "old"),
                             ("dataset_snapshot_id", "old"), ("model_sha256", "wrong")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                previous = self.completion.copy()
                self.completion[field] = value
                try:
                    self.approve()
                finally:
                    self.completion = previous

    def test_rejects_empty_or_changed_checkpoint(self):
        for content in (b"", b"different weights"):
            with self.subTest(content=content), self.assertRaisesRegex(ValueError, "integrity"):
                self.path.write_bytes(content)
                self.approve()

    def test_rejects_stale_or_placeholder_prediction(self):
        release = self.approve()
        response = dict(self.completion, model_mode="resnet18", status="success")
        for key in ("model_sha256", "model_version", "dataset_snapshot_id", "model_mode", "status"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_prediction(release, dict(response, **{key: "wrong"}))
