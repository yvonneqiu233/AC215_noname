"""Container steps for a frozen-data preprocessing and model-evaluation DAG.

No training or model selection occurs here. Every step consumes a checksum-bound
input and produces new objects under a unique output prefix. The evaluated model
is an explicit input, fixed before the pipeline starts.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import tempfile

import torch
from torch.utils.data import DataLoader, Dataset

from cloud_train import extract_bundle, file_sha256, parse_gcs
from model import decode_image
from resnet import PREPROCESSING, build_resnet, image_transform
from train import evaluate, load_initial_weights, load_manifest
from vision import CLASSES


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def download(client, uri, expected_hash, path):
    bucket, key = parse_gcs(uri)
    blob = client.bucket(bucket).blob(key)
    blob.reload()
    blob.download_to_filename(path, if_generation_match=blob.generation)
    if file_sha256(path) != expected_hash:
        raise ValueError(f"Checksum mismatch: {uri}")
    return Path(path)


def upload(client, path, uri):
    bucket, key = parse_gcs(uri)
    client.bucket(bucket).blob(key).upload_from_filename(path, if_generation_match=0)
    return {"uri": uri, "sha256": file_sha256(path)}


def validate_tensors(payload, manifest_hash):
    if (payload.get("format_version") != 1
            or payload.get("manifest_sha256") != manifest_hash
            or payload.get("class_order") != CLASSES
            or payload.get("preprocessing") != PREPROCESSING):
        raise ValueError("Incompatible preprocessed data provenance")
    for split in ("val", "test"):
        part = payload[split]
        images, labels, rows = part['images'], part['labels'], part['rows']
        if (tuple(images.shape) != (len(rows), 3, 224, 224)
                or images.dtype != torch.float32 or not torch.isfinite(images).all()
                or labels.dtype != torch.int64 or tuple(labels.shape) != (len(rows),)):
            raise ValueError("Invalid evaluation tensors")
        if not rows or any(row['split'] != split for row in rows):
            raise ValueError("Evaluation tensor split mismatch")
        expected = torch.tensor([CLASSES.index(row['label']) for row in rows])
        if not torch.equal(labels, expected):
            raise ValueError("Tensor labels do not match the frozen manifest")


class PreparedDataset(Dataset):
    def __init__(self, part):
        self.images, self.labels, self.rows = part['images'], part['labels'], part['rows']

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def verify_reference(actual, reference):
    for key in ('model_sha256', 'dataset_snapshot_id', 'class_order'):
        if actual[key] != reference[key]:
            raise ValueError(f"Reference provenance mismatch: {key}")
    for split in ('validation', 'test'):
        if actual[split]['count'] != reference[split]['count']:
            raise ValueError("Reference sample count mismatch")
        if actual[split]['confusion_matrix'] != reference[split]['confusion_matrix']:
            raise ValueError("Confusion matrix differs from the fixed reference")
        for metric in ('accuracy', 'macro_f1', 'loss'):
            if not math.isclose(actual[split][metric], reference[split][metric],
                                rel_tol=1e-5, abs_tol=1e-5):
                raise ValueError(f"Reference metric mismatch: {split}/{metric}")


def preprocess(args, client, work):
    archive = download(client, args.bundle_uri, args.bundle_sha256, work / 'raw.tar')
    data = work / 'data'
    extract_bundle(archive, data)
    rows, metadata = load_manifest(data / 'prepared', data / 'raw')
    if metadata['manifest_sha256'] != args.manifest_sha256:
        raise ValueError('Unexpected frozen manifest')
    transform = image_transform()
    payload = {'format_version': 1, 'manifest_sha256': args.manifest_sha256,
               'class_order': CLASSES, 'preprocessing': PREPROCESSING}
    for split in ('val', 'test'):
        split_rows = [row for row in rows if row['split'] == split]
        images = [transform(decode_image((data / 'raw' / row['image_path']).read_bytes()))
                  for row in split_rows]
        payload[split] = {'images': torch.stack(images), 'rows': split_rows,
                          'labels': torch.tensor([CLASSES.index(row['label']) for row in split_rows])}
    validate_tensors(payload, args.manifest_sha256)
    tensors = work / 'evaluation-tensors.pt'
    torch.save(payload, tensors)
    artifact = upload(client, tensors, args.output_prefix + '/preprocessing/evaluation-tensors.pt')
    receipt = {**artifact, 'manifest_sha256': args.manifest_sha256,
               'bundle_sha256': args.bundle_sha256, 'validated_images': len(rows),
               'split_counts': dict(Counter(row['split'] for row in rows)),
               'preprocessed_images': len(payload['val']['rows']) + len(payload['test']['rows']),
               'preprocessing': PREPROCESSING, 'random_augmentation': False}
    write_json(work / 'preprocessing.json', receipt)
    upload(client, work / 'preprocessing.json', args.output_prefix + '/preprocessing/receipt.json')
    write_json(args.receipt, receipt)
    return receipt


def evaluate_checkpoint(args, client, work):
    receipt = json.loads(args.prepared_receipt)
    tensor_path = download(client, receipt['uri'], receipt['sha256'], work / 'tensors.pt')
    payload = torch.load(tensor_path, map_location='cpu', weights_only=True)
    validate_tensors(payload, receipt['manifest_sha256'])
    checkpoint = download(client, args.checkpoint_uri, args.checkpoint_sha256, work / 'best.pt')
    reference_file = download(client, args.reference_uri, args.reference_sha256, work / 'reference.json')
    reference = json.loads(reference_file.read_text())
    model = build_resnet(len(CLASSES), pretrained=False, trainable='head')
    init = load_initial_weights(model, checkpoint, receipt['manifest_sha256'])
    model.eval()
    metrics = {'model_version': init['model_version'], 'model_sha256': args.checkpoint_sha256,
               'dataset_snapshot_id': receipt['manifest_sha256'], 'class_order': CLASSES,
               'execution': 'vertex-ai-pipelines-evaluation', 'training_performed': False}
    predictions = {}
    for split, metric_name in [('val', 'validation'), ('test', 'test')]:
        loader = DataLoader(PreparedDataset(payload[split]), batch_size=32, shuffle=False)
        metrics[metric_name], predictions[split] = evaluate(model, loader, torch.device('cpu'))
    verify_reference(metrics, reference)
    metrics['reference_metrics_verified'] = True
    write_json(work / 'metrics.json', metrics)
    write_json(work / 'predictions.json', predictions)
    result = upload(client, work / 'metrics.json', args.output_prefix + '/evaluation/metrics.json')
    result['predictions'] = upload(client, work / 'predictions.json', args.output_prefix + '/evaluation/predictions.json')
    write_json(args.receipt, result)
    return result


def publish(args, client, work):
    receipt = json.loads(args.evaluation_receipt)
    path = download(client, receipt['uri'], receipt['sha256'], work / 'metrics.json')
    metrics = json.loads(path.read_text())
    if not metrics.get('reference_metrics_verified') or metrics.get('training_performed'):
        raise ValueError('Expected a successfully verified evaluation-only result')
    lines = ['# Automated vision evaluation', '',
             'Executed as a Vertex AI Pipeline: preprocessing -> evaluation -> report.', '',
             f"Model: `{metrics['model_version']}`", f"Model SHA-256: `{metrics['model_sha256']}`", '',
             '| Split | Images | Accuracy | Macro-F1 |', '|---|---:|---:|---:|']
    for split in ('validation', 'test'):
        m = metrics[split]
        lines.append(f"| {split} | {m['count']} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} |")
    lines.extend(['', 'No training, tuning, model selection or deployment is performed by this pipeline.',
                  'The checkpoint and dataset are fixed inputs; aggregate metrics and confusion matrices match the existing reference.',
                  'Source labels and inferred visual groups retain the limitations of the training report.'])
    report = work / 'REPORT.md'
    report.write_text('\n'.join(lines) + '\n')
    result = upload(client, report, args.output_prefix + '/REPORT.md')
    result.update(status='succeeded', metrics_uri=receipt['uri'], model_sha256=metrics['model_sha256'],
                  validation_macro_f1=metrics['validation']['macro_f1'], test_macro_f1=metrics['test']['macro_f1'])
    write_json(work / 'completion.json', result)
    upload(client, work / 'completion.json', args.output_prefix + '/completion.json')
    # OutputPath(str) expects the raw string content of this file.
    Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.receipt).write_text(result['uri'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preprocess', 'evaluate', 'publish'])
    parser.add_argument('--output-prefix', required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--bundle-uri')
    parser.add_argument('--bundle-sha256')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--prepared-receipt')
    parser.add_argument('--checkpoint-uri')
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--reference-uri')
    parser.add_argument('--reference-sha256')
    parser.add_argument('--evaluation-receipt')
    args = parser.parse_args()
    parse_gcs(args.output_prefix)
    torch.set_num_threads(4)
    from google.cloud import storage
    client = storage.Client()
    with tempfile.TemporaryDirectory(prefix='pawguide-pipeline-') as temporary:
        result = {'preprocess': preprocess, 'evaluate': evaluate_checkpoint, 'publish': publish}[
            args.stage](args, client, Path(temporary))
    print(json.dumps({'stage': args.stage, 'status': 'succeeded', 'result': result}), flush=True)


if __name__ == '__main__':
    main()
