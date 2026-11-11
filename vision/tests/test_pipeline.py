"""Check that pipeline artifacts cannot silently mix datasets/models/labels."""
import copy
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipelines.steps import validate_tensors, verify_reference
from resnet import PREPROCESSING
from vision import CLASSES


class PipelineIntegrityTests(unittest.TestCase):
    def payload(self):
        value = {'format_version': 1, 'manifest_sha256': 'frozen',
                 'class_order': CLASSES, 'preprocessing': PREPROCESSING}
        for split in ('val', 'test'):
            value[split] = {'images': torch.zeros(1, 3, 224, 224),
                            'labels': torch.tensor([0]),
                            'rows': [{'split': split, 'label': CLASSES[0]}]}
        return value

    def test_wrong_manifest_rejected(self):
        with self.assertRaisesRegex(ValueError, 'provenance'):
            validate_tensors(self.payload(), 'different')

    def test_nonfinite_tensors_rejected(self):
        payload = self.payload()
        payload['val']['images'][0, 0, 0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'tensors'):
            validate_tensors(payload, 'frozen')

    def test_misaligned_labels_rejected(self):
        payload = self.payload()
        payload['test']['labels'][0] = 1
        with self.assertRaisesRegex(ValueError, 'labels'):
            validate_tensors(payload, 'frozen')

    def test_reference_detects_changed_predictions_even_with_same_accuracy(self):
        values = {'count': 2, 'confusion_matrix': [[1, 0], [1, 0]],
                  'accuracy': .5, 'macro_f1': .333, 'loss': 1.0}
        reference = {'model_sha256': 'model', 'dataset_snapshot_id': 'data',
                     'class_order': CLASSES, 'validation': values, 'test': values}
        actual = copy.deepcopy(reference)
        actual['test']['confusion_matrix'] = [[0, 1], [0, 1]]
        with self.assertRaisesRegex(
            ValueError,
            "Confusion matrix differs from the fixed reference",
        ):
            verify_reference(actual, reference)

    def test_small_float_variation_accepted_but_wrong_model_rejected(self):
        values = {'count': 1, 'confusion_matrix': [[1]], 'accuracy': 1., 'macro_f1': 1., 'loss': .5}
        reference = {'model_sha256': 'model', 'dataset_snapshot_id': 'data',
                     'class_order': CLASSES, 'validation': values, 'test': values}
        actual = copy.deepcopy(reference)
        actual['test']['loss'] += 1e-7
        verify_reference(actual, reference)
        actual['model_sha256'] = 'other-model'
        with self.assertRaisesRegex(ValueError, 'provenance'):
            verify_reference(actual, reference)


if __name__ == '__main__':
    unittest.main()
