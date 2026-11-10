"""Run the frozen vision experiment on Vertex AI and persist outputs in GCS.

Credentials come from the assigned service account. W&B authentication is fetched
from Secret Manager at runtime; the secret value is never a job argument or log.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from urllib.parse import urlparse


def parse_gcs(uri):
    parsed = urlparse(uri)
    if parsed.scheme != 'gs' or not parsed.netloc or not parsed.path.strip('/'):
        raise ValueError('Expected gs://bucket/nonempty-prefix')
    return parsed.netloc, parsed.path.lstrip('/').rstrip('/')


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def extract_bundle(archive, destination):
    """Accept only ordinary files/directories inside the requested destination."""
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, 'r:*') as source:
        for member in source:
            target = (destination / member.name).resolve()
            if Path(member.name).is_absolute() or not target.is_relative_to(destination):
                raise ValueError('Archive path escapes extraction directory')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as inp, target.open('xb') as out:
                    shutil.copyfileobj(inp, out)
            else:
                raise ValueError('Archive links and special files are not allowed')


def event(name, **fields):
    print(json.dumps({'event': name, **fields}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-uri', required=True)
    p.add_argument('--bundle-sha256', required=True)
    p.add_argument('--output-uri', required=True)
    p.add_argument('--model-version', required=True)
    p.add_argument('--trainable', choices=['head', 'layer4'], default='layer4')
    p.add_argument('--augmentation', choices=['none', 'light'], default='light')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--wandb-mode', choices=['online', 'offline', 'disabled'], default='online')
    p.add_argument('--wandb-project', default='pawguide-vision')
    p.add_argument('--wandb-entity')
    p.add_argument('--wandb-secret', help='projects/.../secrets/.../versions/...; never a secret value')
    p.add_argument('--work', type=Path, default=Path('/tmp/pawguide-training'))
    args = p.parse_args()
    if args.wandb_mode == 'online' and not (args.wandb_secret and args.wandb_entity):
        p.error('Online tracking requires --wandb-secret and --wandb-entity')
    from google.cloud import storage
    client = storage.Client()
    source_bucket, source_key = parse_gcs(args.bundle_uri)
    output_bucket, output_prefix = parse_gcs(args.output_uri)
    bucket = client.bucket(output_bucket)
    # A unique run prefix makes retries explicit and prevents output replacement.
    bucket.blob(output_prefix + '/started.json').upload_from_string(
        json.dumps({'model_version': args.model_version, 'bundle_sha256': args.bundle_sha256}),
        content_type='application/json', if_generation_match=0)
    args.work.mkdir(parents=True, exist_ok=False)
    output = args.work / 'run'
    status, error_type = 'failed', None
    context = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    context['execution'] = 'vertex-ai-custom-training'
    (args.work / 'cloud_context.json').write_text(json.dumps(context, indent=2))
    try:
        archive = args.work / 'data.tar'
        event('download_started', uri=args.bundle_uri)
        blob = client.bucket(source_bucket).blob(source_key)
        blob.reload()
        blob.download_to_filename(archive, if_generation_match=blob.generation)
        if file_sha256(archive) != args.bundle_sha256:
            raise ValueError('Downloaded dataset archive checksum mismatch')
        data = args.work / 'dataset'
        extract_bundle(archive, data)
        archive.unlink()
        event('dataset_ready', bundle_sha256=args.bundle_sha256)
        environment = os.environ.copy()
        if args.wandb_mode == 'online':
            from google.cloud import secretmanager
            secret = secretmanager.SecretManagerServiceClient().access_secret_version(
                request={'name': args.wandb_secret})
            environment['WANDB_API_KEY'] = secret.payload.data.decode().strip()
        command = [sys.executable, str(Path(__file__).with_name('train.py')),
                   '--data', str(data / 'raw'), '--prepared', str(data / 'prepared'),
                   '--output', str(output), '--model-version', args.model_version,
                   '--trainable', args.trainable, '--augmentation', args.augmentation,
                   '--epochs', str(args.epochs), '--patience', '3', '--selection', 'macro_f1',
                   '--lr', '.001', '--backbone-lr', '.00001', '--batch-size', '32',
                   '--seed', '42', '--device', 'cpu', '--threads', str(args.threads),
                   '--num-workers', str(args.workers), '--wandb-mode', args.wandb_mode,
                   '--wandb-project', args.wandb_project]
        if args.wandb_entity:
            command.extend(['--wandb-entity', args.wandb_entity])
        event('training_started', model_version=args.model_version)
        with (args.work / 'training.log').open('w') as log:
            process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            if process.wait() != 0:
                raise RuntimeError('Training subprocess failed; inspect training.log')
        status = 'succeeded'
    except Exception as exc:
        error_type = type(exc).__name__
        event('training_failed', error_type=error_type)
        raise
    finally:
        # Preserve logs/partial results on ordinary failures as well as success.
        files = [args.work / 'cloud_context.json', args.work / 'training.log']
        if output.exists():
            files.extend(x for x in output.rglob('*') if x.is_file())
        for path in files:
            if not path.exists():
                continue
            relative = path.relative_to(output).as_posix() if path.is_relative_to(output) else path.name
            bucket.blob(output_prefix + '/' + relative).upload_from_filename(path, if_generation_match=0)
        completion = {'status': status, 'error_type': error_type, 'model_version': args.model_version}
        if status == 'succeeded':
            metrics = json.loads((output / 'metrics.json').read_text())
            completion.update(model_sha256=metrics['model_sha256'],
                              dataset_snapshot_id=metrics['dataset_snapshot_id'],
                              validation_macro_f1=metrics['validation']['macro_f1'],
                              test_macro_f1=metrics['test']['macro_f1'])
        bucket.blob(output_prefix + '/completion.json').upload_from_string(
            json.dumps(completion, indent=2), content_type='application/json', if_generation_match=0)
        event('artifacts_uploaded', uri=args.output_uri, status=status)


if __name__ == '__main__':
    main()
