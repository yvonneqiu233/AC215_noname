"""Infer conservative visual groups; these are NOT known dog/capture identities.

SIFT retrieval (including mirrored images) proposes neighbors. Pairwise ratio
matching and a spatially distributed RANSAC homography confirm edges. Connected
components stay in one split. Review the resulting contact sheets before use.
No source images are modified. Requires the optional `audit` dependency group.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


def components(count, pairs):
    parent = list(range(count))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in pairs:
        a, b = root(a), root(b)
        parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(count)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Choose a new output directory')
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    paths = sorted(x for x in args.data.rglob('*') if x.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'})
    names = [x.relative_to(args.data).as_posix() for x in paths]
    def extract(path):
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            pixel_hash = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
            gray = np.asarray(im.convert('L').resize((384, 384)))
        variants = []
        for g in (gray, cv2.flip(gray, 1)):
            kp, desc = cv2.SIFT_create(nfeatures=300, contrastThreshold=.025).detectAndCompute(g, None)
            variants.append((np.array([k.pt for k in kp], np.float32), desc))
        return pixel_hash, variants
    features = list(ThreadPoolExecutor(6).map(extract, paths))
    print('Features extracted: %d images' % len(paths), flush=True)
    descriptors, owners = [], []
    for i, (_, variants) in enumerate(features):
        for xy, desc in variants:
            if desc is not None and len(desc) >= 2:
                descriptors.append(desc)
                owners.extend([i] * len(desc))
    owners = np.array(owners)
    index = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
    index.add([np.vstack(descriptors)])
    index.train()
    candidates = set()
    for i, (_, variants) in enumerate(features):
        desc = variants[0][1]
        if desc is None:
            continue
        votes = Counter()
        for neighbors in index.knnMatch(np.ascontiguousarray(desc[::2]), k=6):
            other = [m for m in neighbors if owners[m.trainIdx] != i]
            if other:
                votes[int(owners[other[0].trainIdx])] += 1
        for j, count in votes.most_common(10):
            if count >= 4:
                candidates.add(tuple(sorted((i, j))))
        if i % 200 == 0:
            print('Retrieval %d/%d' % (i, len(paths)), flush=True)
    def verify(pair):
        i, j = pair
        if features[i][0] == features[j][0]:
            return dict(a=i, b=j, kind='exact_pixels')
        xy, desc = features[i][1][0]
        if desc is None:
            return None
        for flip, (ref_xy, ref) in enumerate(features[j][1]):
            if ref is None or len(ref) < 2:
                continue
            good = [mm[0] for mm in cv2.BFMatcher().knnMatch(desc, ref, k=2)
                    if len(mm) == 2 and mm[0].distance < .72 * mm[1].distance]
            # Do not count many query features mapped to one reference point.
            good = list({m.trainIdx: m for m in sorted(good, key=lambda m: -m.distance)}.values())
            if len(good) < 12:
                continue
            a = np.float32([xy[m.queryIdx] for m in good])
            b = np.float32([ref_xy[m.trainIdx] for m in good])
            cv2.setRNGSeed(42)
            homography, mask = cv2.findHomography(a, b, cv2.RANSAC, 3)
            if homography is None:
                continue
            mask = mask.ravel().astype(bool)
            n = int(mask.sum())
            coverage = min(cv2.contourArea(cv2.convexHull(v[mask])) / 384**2 for v in (a, b))
            if n >= 12 and n / len(good) >= .6 and coverage >= .08:
                return dict(a=i, b=j, kind='sift_homography', inliers=n,
                            inlier_fraction=n/len(good), coverage=coverage, mirrored=bool(flip))
        return None
    print('Verifying %d candidate pairs' % len(candidates), flush=True)
    matches = [r for r in ThreadPoolExecutor(6).map(verify, sorted(candidates)) if r]
    # Always connect exact copies, even if texture-free and absent from retrieval.
    pixels = defaultdict(list)
    for i, (h, _) in enumerate(features):
        pixels[h].append(i)
    for copies in pixels.values():
        matches.extend(dict(a=copies[0], b=j, kind='exact_pixels') for j in copies[1:])
    ids = components(len(paths), [(r['a'], r['b']) for r in matches])
    groups = defaultdict(list)
    for i, group in enumerate(ids):
        groups[group].append(i)
    args.output.mkdir(parents=True)
    with (args.output / 'groups.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image_path', 'group_id'])
        w.writerows((names[i], 'visual-%04d' % g) for i, g in enumerate(ids))
    for r in matches:
        r['image_a'], r['image_b'] = names[r['a']], names[r['b']]
    (args.output / 'matches.json').write_text(json.dumps(matches, indent=2))
    multi = {str(k): [names[i] for i in v] for k, v in groups.items() if len(v) > 1}
    (args.output / 'components.json').write_text(json.dumps(multi, indent=2))
    mixed = {k:v for k,v in multi.items() if len({n.split('/')[0] for n in v}) > 1}
    summary = dict(images=len(paths), groups=len(groups), non_singleton_groups=len(multi),
                   grouped_images=sum(len(v) for v in multi.values()), matches=len(matches),
                   mixed_label_groups=mixed, opencv=cv2.__version__, seed=42,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   limitations=['Visual similarity groups are inferred, not dog identities.',
                                'Candidate retrieval and matching may miss near duplicates.',
                                'Shared backgrounds may conservatively join distinct captures.',
                                'No expert label review is implied.'])
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    # Render all members, so every inferred component can be visually inspected.
    tiles = [(k, i) for k, group in groups.items() if len(group) > 1 for i in group]
    sheets = args.output / 'review'
    sheets.mkdir()
    for start in range(0, len(tiles), 48):
        canvas = Image.new('RGB', (1200, 8*150), 'white')
        draw = ImageDraw.Draw(canvas)
        for pos, (group, i) in enumerate(tiles[start:start+48]):
            x, y = pos % 6 * 200, pos // 6 * 150
            with Image.open(paths[i]) as im:
                thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert('RGB'), (196, 118))
            canvas.paste(thumb, (x, y+30))
            draw.text((x+2,y), 'G%d %s' % (group, names[i].split('/')[0]), fill='black')
            draw.text((x+2,y+14), paths[i].name[:28], fill='black')
        canvas.save(sheets / ('sheet-%02d.jpg' % (start//48+1)))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
