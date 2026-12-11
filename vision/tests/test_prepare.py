"""Preparation contracts, using synthetic fixtures only (no model metrics)."""
import argparse
import csv
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import CLASSES, prepare


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "datasets"
        for c, label in enumerate(CLASSES):
            folder = self.data / label
            folder.mkdir(parents=True)
            for i in range(20):
                Image.new("RGB", (12, 12), (c * 50, i * 9, 10)).save(folder / f"{i}.png")

    def args(self, output="prepared", **kwargs):
        values = dict(data=self.data, output=self.root / output, groups=None,
                      allow_image_level_split=True, seed=42)
        values.update(kwargs)
        return argparse.Namespace(**values)

    def test_stable_split_and_no_overwrite(self):
        prepare(self.args())
        prepare(self.args("repeat"))
        manifest = self.root / "prepared/manifest.json"
        self.assertEqual(manifest.read_bytes(), (self.root / "repeat/manifest.json").read_bytes())
        rows = json.loads(manifest.read_text())
        self.assertEqual(len(rows), 80)
        for split in ["train", "val", "test"]:
            self.assertEqual({r["label"] for r in rows if r["split"] == split}, set(CLASSES))
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare(self.args())

    def test_unknown_groups_require_explicit_opt_in(self):
        with self.assertRaisesRegex(ValueError, "Provide --groups"):
            prepare(self.args(allow_image_level_split=False))

    def test_exact_duplicate_removed_and_audited(self):
        folder = self.data / CLASSES[0]
        (folder / "duplicate.png").write_bytes((folder / "0.png").read_bytes())
        prepare(self.args())
        audit = json.loads((self.root / "prepared/duplicates.json").read_text())
        self.assertEqual(len(audit), 1)
        rows = json.loads((self.root / "prepared/manifest.json").read_text())
        self.assertEqual(len(rows), 80)

    def test_conflicting_labels_stop_before_writing(self):
        source = self.data / CLASSES[0] / "0.png"
        target = self.data / CLASSES[1] / "conflict.png"
        target.write_bytes(source.read_bytes())
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate labels"):
            prepare(self.args())
        self.assertFalse((self.root / "prepared").exists())

    def test_corrupt_image_stops_before_writing(self):
        (self.data / CLASSES[0] / "broken.png").write_bytes(b"not an image")
        with self.assertRaisesRegex(ValueError, "Invalid image"):
            prepare(self.args())
        self.assertFalse((self.root / "prepared").exists())

    def test_explicit_conflict_exclusion_removes_every_copy_and_records_audit(self):
        source = self.data / CLASSES[0] / "0.png"
        (self.data / CLASSES[0] / "another-copy.png").write_bytes(source.read_bytes())
        (self.data / CLASSES[1] / "conflict.png").write_bytes(source.read_bytes())
        prepare(self.args(exclude_conflicting_labels=True))
        rows = json.loads((self.root / "prepared/manifest.json").read_text())
        self.assertEqual(len(rows), 79)
        audit = json.loads((self.root / "prepared/conflicts.json").read_text())
        self.assertEqual(len(audit), 1)
        self.assertEqual(len(audit[0]["excluded"]), 3)
        excluded_names = {row["image_path"] for row in audit[0]["excluded"]}
        self.assertTrue(excluded_names.isdisjoint({row["image_path"] for row in rows}))
        self.assertTrue(source.exists())
        metadata = json.loads((self.root / "prepared/metadata.json").read_text())
        self.assertEqual(metadata["conflicting_images_excluded"], 3)

    def test_dog_groups_never_cross_splits(self):
        groups = self.root / "groups.csv"
        with groups.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_path", "group_id"])
            # Each dog contributes images from all four categories.
            for label in CLASSES:
                for i in range(20):
                    writer.writerow([f"{label}/{i}.png", f"dog-{i}"])
        prepare(self.args(groups=groups, allow_image_level_split=False))
        rows = json.loads((self.root / "prepared/manifest.json").read_text())
        assignment = {}
        for row in rows:
            assignment.setdefault(row["group_id"], set()).add(row["split"])
        self.assertTrue(all(len(splits) == 1 for splits in assignment.values()))
        metadata = json.loads((self.root / "prepared/metadata.json").read_text())
        self.assertEqual(metadata["split_method"], "stratified_group")

    def test_webp_with_jpg_extension_is_decoded_and_recorded(self):
        folder = self.data / CLASSES[0]
        for name, color in [("disguised.jpg", (251, 21, 221)),
                            ("ordinary.webp", (240, 18, 201))]:
            Image.new("RGB", (12, 12), color).save(folder / name, format="WEBP", lossless=True)
        prepare(self.args())
        rows = json.loads((self.root / "prepared/manifest.json").read_text())
        self.assertEqual(len([r for r in rows if r["image_format"] == "WEBP"]), 2)
        self.assertEqual(len(rows), 82)
        metadata = json.loads((self.root / "prepared/metadata.json").read_text())
        self.assertEqual(metadata["image_format_counts"]["WEBP"], 2)

    def test_unsupported_format_with_jpg_extension_is_rejected(self):
        path = self.data / CLASSES[0] / "not_jpeg.jpg"
        Image.new("RGB", (12, 12)).save(path, format="BMP")
        with self.assertRaisesRegex(ValueError, "Actual file format"):
            prepare(self.args())
        self.assertFalse((self.root / "prepared").exists())

    def test_pixel_limit_is_still_enforced(self):
        with patch("vision.MAX_PIXELS", 100):
            with self.assertRaisesRegex(ValueError, "exceeds 100 pixels"):
                prepare(self.args())
        self.assertFalse((self.root / "prepared").exists())


if __name__ == "__main__":
    unittest.main()
