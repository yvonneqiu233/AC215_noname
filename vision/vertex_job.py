"""Write a reviewable Vertex AI CustomJobSpec; this command does not submit it."""
import argparse
import json
from pathlib import Path

from cloud_train import parse_gcs


def job_spec(image, service_account, bundle_uri, bundle_sha256, output_uri,
             model_version, entity, project, secret, mode='online', augmentation='light'):
    if '@sha256:' not in image:
        raise ValueError('Use an immutable Artifact Registry image digest')
    parse_gcs(bundle_uri)
    parse_gcs(output_uri)
    if mode == 'online' and not (entity and secret):
        raise ValueError('Online tracking needs the W&B entity and Secret Manager version resource')
    args = ['--bundle-uri', bundle_uri, '--bundle-sha256', bundle_sha256,
            '--output-uri', output_uri, '--model-version', model_version,
            '--trainable', 'layer4', '--augmentation', augmentation, '--epochs', '10',
            '--workers', '4', '--threads', '4', '--wandb-mode', mode,
            '--wandb-project', project]
    if entity:
        args.extend(['--wandb-entity', entity])
    if secret:
        args.extend(['--wandb-secret', secret])
    return {
        'workerPoolSpecs': [{
            'machineSpec': {'machineType': 'n1-standard-8'},
            'replicaCount': '1',
            'diskSpec': {'bootDiskType': 'pd-ssd', 'bootDiskSizeGb': 100},
            'containerSpec': {'imageUri': image, 'args': args},
        }],
        'serviceAccount': service_account,
        'scheduling': {'timeout': '3600s', 'restartJobOnWorkerRestart': False},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True)
    p.add_argument('--service-account', required=True)
    p.add_argument('--bundle-uri', required=True)
    p.add_argument('--bundle-metadata', type=Path, required=True)
    p.add_argument('--output-uri', required=True)
    p.add_argument('--model-version', required=True)
    p.add_argument('--augmentation', choices=['light', 'none'], default='light')
    p.add_argument('--wandb-entity')
    p.add_argument('--wandb-project', default='pawguide-vision')
    p.add_argument('--wandb-secret')
    p.add_argument('--wandb-mode', choices=['online', 'offline'], default='online')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    metadata = json.loads(args.bundle_metadata.read_text())
    spec = job_spec(args.image, args.service_account, args.bundle_uri, metadata['sha256'],
                    args.output_uri, args.model_version, args.wandb_entity, args.wandb_project,
                    args.wandb_secret, args.wandb_mode, args.augmentation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(spec, f, indent=2)
    print(args.output)


if __name__ == '__main__':
    main()
