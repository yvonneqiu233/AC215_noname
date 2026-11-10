"""Run the three predeclared ImageNet-initialized grouped-split experiments.

Each subprocess uses the same frozen manifest. Existing run directories are
rejected; --run can resume the remaining experiments after an interruption.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "head": ("head", "none"),
    "layer4": ("layer4", "none"),
    "light": ("layer4", "light"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT / 'data/vision/raw-v1')
    p.add_argument('--prepared', type=Path, default=ROOT / 'data/vision/prepared-grouped-v2')
    p.add_argument('--output-root', type=Path, default=ROOT / 'artifacts/vision')
    p.add_argument('--run', nargs='+', choices=list(RUNS), default=list(RUNS))
    p.add_argument('--device', choices=['auto', 'mps', 'cpu', 'cuda'], default='auto')
    p.add_argument('--wandb-mode', choices=['offline', 'online', 'disabled'], default='offline')
    p.add_argument('--wandb-project', default='pawguide-vision')
    p.add_argument('--wandb-entity')
    p.add_argument('--augmentation-workers', type=int, default=4,
                   help='Parallel image loading for the full-resolution augmentation run')
    args = p.parse_args()
    if args.augmentation_workers < 0:
        p.error('augmentation-workers must be nonnegative')
    if len(set(args.run)) != len(args.run):
        p.error('Repeated experiment name')
    for name in args.run:
        if (args.output_root / f'resnet18-grouped-{name}-v2').exists():
            p.error(f'Output for {name} exists; select remaining --run names or a new --output-root')
    for name in args.run:
        trainable, augmentation = RUNS[name]
        version = f'resnet18-grouped-{name}-v2'
        cmd = [sys.executable, str(ROOT / 'vision/train.py'),
               '--data', str(args.data), '--prepared', str(args.prepared),
               '--output', str(args.output_root / version), '--model-version', version,
               '--trainable', trainable, '--augmentation', augmentation,
               '--epochs', '10', '--patience', '3', '--selection', 'macro_f1',
               '--lr', '.001', '--backbone-lr', '.00001', '--batch-size', '32',
               '--seed', '42', '--threads', '4', '--num-workers',
               str(args.augmentation_workers if name == 'light' else 0),
               '--device', args.device, '--wandb-mode', args.wandb_mode,
               '--wandb-project', args.wandb_project]
        if args.wandb_entity:
            cmd.extend(['--wandb-entity', args.wandb_entity])
        print('Starting ' + version, flush=True)
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
