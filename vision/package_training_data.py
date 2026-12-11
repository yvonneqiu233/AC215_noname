"""Package verified retained images and the frozen split for a cloud job."""
import argparse
import json
from pathlib import Path
import tarfile

from cloud_train import file_sha256
from train import load_manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise ValueError('Choose a new bundle output')
    rows, metadata = load_manifest(args.prepared, args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, 'x') as archive:
        for row in rows:
            archive.add(args.data / row['image_path'], arcname='raw/' + row['image_path'], recursive=False)
        for name in ['manifest.json', 'metadata.json', 'duplicates.json', 'conflicts.json', 'groups.csv']:
            path = args.prepared / name
            if path.exists():
                archive.add(path, arcname='prepared/' + name, recursive=False)
    result = {'sha256': file_sha256(args.output), 'bytes': args.output.stat().st_size,
              'retained_images': len(rows), 'manifest_sha256': metadata['manifest_sha256'],
              'contents': 'retained original image bytes plus frozen prepared manifest; excluded copies are not included'}
    args.output.with_suffix('.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
