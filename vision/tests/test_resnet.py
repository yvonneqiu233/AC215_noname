"""Model/API contracts with synthetic inputs, separate from real-data metrics."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import create_app
from model import ResNetModel, decode_image, load_model
from resnet import PREPROCESSING, build_resnet, image_transform
from train import load_manifest, run_epoch
from vision import CLASSES


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        # Random weights are a test fixture, never a reported trained baseline.
        cls.network = build_resnet(4, pretrained=False)
        cls.checkpoint = cls.root / "fixture.pt"
        torch.save({
            "format_version": 1, "architecture": "resnet18",
            "model_version": "synthetic-test-only", "class_names": CLASSES,
            "dataset_snapshot_id": "synthetic", "preprocessing": PREPROCESSING,
            "state_dict": cls.network.state_dict(),
        }, cls.checkpoint)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_training_changes_only_head_and_preserves_batchnorm(self):
        network = build_resnet(4, pretrained=False)
        before = {name: tensor.clone() for name, tensor in network.state_dict().items()}
        loader = DataLoader(TensorDataset(torch.randn(4, 3, 64, 64), torch.arange(4)), batch_size=2)
        optimizer = torch.optim.Adam(network.fc.parameters(), lr=0.001)
        run_epoch(network, loader, torch.device("cpu"), optimizer)
        changed = {name for name, tensor in network.state_dict().items()
                   if not torch.equal(tensor, before[name])}
        self.assertEqual(changed, {"fc.weight", "fc.bias"})
        self.assertEqual([name for name, p in network.named_parameters() if p.requires_grad],
                         ["fc.weight", "fc.bias"])

    def test_inference_uses_same_transform_class_order_and_checkpoint(self):
        image = Image.new("RGB", (300, 280), (120, 80, 40))
        model = ResNetModel(self.checkpoint)
        result = model.predict(image, "input-hash")
        with torch.inference_mode():
            expected = self.network(image_transform()(image).unsqueeze(0)).softmax(dim=1)[0]
        actual = torch.tensor([result["class_probabilities"][name] for name in CLASSES])
        torch.testing.assert_close(actual, expected)
        self.assertEqual(result["predicted_label"], CLASSES[expected.argmax().item()])
        self.assertEqual(result["model_sha256"], hashlib.sha256(self.checkpoint.read_bytes()).hexdigest())
        self.assertEqual(result["input_sha256"], "input-hash")
        self.assertEqual(result["status"], "success")

    def test_real_mode_api_contract_and_disguised_webp(self):
        buffer = io.BytesIO()
        Image.new("RGB", (32, 40), (80, 90, 100)).save(buffer, format="WEBP")
        raw = buffer.getvalue()
        with TestClient(create_app("resnet18", self.checkpoint, "cpu")) as client:
            self.assertTrue(client.get("/health").json()["model_ready"])
            response = client.post("/predict", files={"file": ("image.jpg", raw, "image/jpeg")})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["status"], "success")
            self.assertEqual(set(result["class_probabilities"]), set(CLASSES))
            self.assertAlmostEqual(sum(result["class_probabilities"].values()), 1.0, places=6)
            self.assertEqual(result["input_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(client.post("/predict", files={"file": ("bad.jpg", b"bad")}).status_code, 422)
            self.assertEqual(client.post("/predict", files={"file": ("big.jpg", b"x" * (10 * 1024 * 1024 + 1))}).status_code, 413)

    def test_missing_checkpoint_and_incompatible_preprocessing_fail(self):
        with self.assertRaisesRegex(RuntimeError, "checkpoint not found"):
            load_model("resnet18", self.root / "missing.pt")
        checkpoint = torch.load(self.checkpoint, weights_only=True)
        checkpoint["preprocessing"] = {"id": "different-transform"}
        invalid = self.root / "invalid.pt"
        torch.save(checkpoint, invalid)
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            ResNetModel(invalid)

    def test_placeholder_is_still_explicitly_available(self):
        with TestClient(create_app("placeholder")) as client:
            self.assertFalse(client.get("/health").json()["model_ready"])
            buffer = io.BytesIO()
            Image.new("RGB", (10, 10)).save(buffer, format="PNG")
            result = client.post("/predict", files={"file": ("image.png", buffer.getvalue())}).json()
            self.assertEqual(result["status"], "not_analyzed")
            self.assertIsNone(result["predicted_label"])

    def test_orientation_and_rgb_conversion_are_shared(self):
        buffer = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("L", (16, 24), 120).save(buffer, format="JPEG", exif=exif)
        decoded = decode_image(buffer.getvalue())
        self.assertEqual(decoded.size, (24, 16))
        self.assertEqual(decoded.mode, "RGB")


class ManifestValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows = []
        for split in ("train", "val", "test"):
            for label in CLASSES:
                name = f"{split}-{label}.png"
                path = self.root / name
                path.write_bytes(name.encode())
                self.rows.append({"image_path": name, "split": split, "label": label,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "group_id": name, "pixel_sha256": name})
        self.save_manifest()

    def save_manifest(self):
        raw = json.dumps(self.rows).encode()
        (self.root / "manifest.json").write_bytes(raw)
        (self.root / "metadata.json").write_text(json.dumps({
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "class_order": CLASSES,
        }))

    def test_changed_image_is_rejected(self):
        load_manifest(self.root, self.root)
        (self.root / self.rows[0]["image_path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Image checksum changed"):
            load_manifest(self.root, self.root)

    def test_cross_split_dog_leakage_is_rejected(self):
        self.rows[4]["group_id"] = self.rows[0]["group_id"]
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "leakage"):
            load_manifest(self.root, self.root)

    def test_changed_manifest_is_rejected(self):
        path = self.root / "manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Manifest checksum"):
            load_manifest(self.root, self.root)


if __name__ == "__main__":
    unittest.main()
