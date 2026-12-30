"""Rank Figshare copies in COCO train2017 without using filenames as features."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

VIEWS = ('full', 'center80', 'flip')
METHODS = ('rgb', 'edge')
K = 3


def normalize(array):
    vector = array.ravel().astype(np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def describe(image):
    pixels = np.asarray(image.resize((16, 16), Image.Resampling.BOX), dtype=np.float32)
    centered = pixels - pixels.mean(axis=(0, 1), keepdims=True)
    gray = pixels.mean(axis=2)
    edges = np.concatenate((np.diff(gray, axis=0).ravel(), np.diff(gray, axis=1).ravel()))
    return normalize(centered), normalize(edges)


def query_features(path):
    # Match the archived pilot's Figshare gallery preprocessing.
    with Image.open(path) as source, BytesIO() as buffer:
        rgb = ImageOps.exif_transpose(source).convert('RGB')
        rgb.thumbnail((600, 600), Image.Resampling.LANCZOS)
        rgb.save(buffer, format='WEBP', quality=68, method=3)
        buffer.seek(0)
        with Image.open(buffer) as image:
            return describe(image.convert('RGB'))


def reference_features(blob):
    with Image.open(BytesIO(blob)) as image:
        image.draft('RGB', (128, 128))
        rgb = ImageOps.exif_transpose(image).convert('RGB')
    x, y = round(rgb.width * .1), round(rgb.height * .1)
    crop = rgb.crop((x, y, rgb.width - x, rgb.height - y))
    return tuple(describe(photo) for photo in (rgb, crop, ImageOps.mirror(rgb)))


def retrieve(archive, queries, *, limit=None):
    scores = np.full((len(VIEWS), len(METHODS), len(queries[0]), K), -np.inf, dtype=np.float32)
    refs = np.full(scores.shape, -1, dtype=np.int64)
    with ZipFile(archive) as source, ThreadPoolExecutor(max_workers=6) as pool:
        members = [(int(Path(entry.filename).stem), entry) for entry in source.infolist()
                   if entry.filename.startswith('train2017/') and entry.filename.endswith('.jpg')]
        if len(members) != 118287 or len({key for key, _ in members}) != len(members):
            raise ValueError('Expected the full COCO train2017 archive')
        if limit is not None:
            members = members[:limit]
        stream = iter(members)
        with tqdm(total=len(members), desc='Screening COCO images') as progress:
            while batch := list(islice(stream, 512)):
                keys = np.array([key for key, _ in batch])
                features = list(pool.map(reference_features, (source.read(item) for _, item in batch)))
                take = min(K, len(batch))
                for vi in range(len(VIEWS)):
                    for mi, query in enumerate(queries):
                        bank = np.stack([entry[vi][mi] for entry in features])
                        sim = query @ bank.T
                        shortlist = np.argpartition(sim, -take, axis=1)[:, -take:]
                        merged = np.hstack((scores[vi, mi], np.take_along_axis(sim, shortlist, axis=1)))
                        best = np.argsort(-merged, axis=1, kind='stable')[:, :K]
                        scores[vi, mi] = np.take_along_axis(merged, best, axis=1)
                        refs[vi, mi] = np.take_along_axis(np.hstack((refs[vi, mi], keys[shortlist])), best, axis=1)
                progress.update(len(batch))
    return scores, refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figshare_images', type=Path, help='Extracted dataset/images directory')
    parser.add_argument('train2017_zip', type=Path)
    parser.add_argument('output_csv', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Screen only the first five queries and references')
    args = parser.parse_args()
    paths = sorted((p for p in args.figshare_images.iterdir() if p.is_file()), key=lambda p: (p.name.casefold(), p.name))
    if len(paths) != 3236:
        raise ValueError('Expected all Figshare v1 image files')
    if args.smoke:
        paths = paths[:5]
    queries = [np.stack(feature) for feature in zip(*(query_features(p) for p in tqdm(paths, desc='Figshare previews')), strict=True)]
    scores, ids = retrieve(args.train2017_zip, queries, limit=5 if args.smoke else None)
    with args.output_csv.open('x', newline='', encoding='utf-8') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(('image_id', 'coco_id', 'method', 'reference_view', 'rank', 'similarity'))
        for vi, view in enumerate(VIEWS):
            for mi, method in enumerate(METHODS):
                for i, path in enumerate(paths):
                    for rank, (key, value) in enumerate(zip(ids[vi, mi, i], scores[vi, mi, i], strict=True), 1):
                        writer.writerow((f'dataset/images/{path.name}', f'{key:012d}', method, view, rank, float(value)))


if __name__ == '__main__':
    main()
