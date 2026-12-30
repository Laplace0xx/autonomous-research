"""Normalize reviewed Figshare audit inputs and validate the released CSVs."""
import argparse
import csv
from pathlib import Path
import re

from check_figshare_coco2017_membership import split_ids

PREFIX = 'dataset/images/'
CLASSES = ('person', 'car', 'bus', 'truck')
IMAGE_FIELDS = ('image_id', 'audit_decision', 'decision_reason', 'prior_audit_flags',
                'duplicate_group', *CLASSES)
MATCH_FIELDS = ('image_id', 'coco_id', 'reference_split', 'discovery_method', 'visual_verdict',
                'review_note', 'screening_metric', 'screening_score', 'coco_image_url')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as source:
        return list(csv.DictReader(source))


def write_csv(path, fields, rows):
    with path.open('x', newline='', encoding='utf-8') as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def match_row(source, method, verdict, note):
    key = f'{int(source["coco_id"]):012d}'
    if method == 'filename':
        metric, value = 'rgb_mae_256_bilinear', source['pixel_mae_255']
    else:
        metric, value = 'centered_rgb_cosine_16_full', source['similarity']
        if (source['method'], source['reference_view']) != ('rgb', 'full'):
            raise ValueError('Unexpected retrieval metric for verified pair')
    return dict(image_id=PREFIX + source['figshare_filename'], coco_id=key, reference_split='train2017',
                discovery_method=method, visual_verdict=verdict, review_note=note,
                screening_metric=metric, screening_score=value,
                coco_image_url=f'https://s3.amazonaws.com/images.cocodataset.org/train2017/{key}.jpg')


def build(draft, queue, spot, new):
    spots = {int(row['coco_id']): row for row in spot}
    if not spots.keys() <= {int(row['coco_id']) for row in queue}:
        raise ValueError('Spot review refers to a missing filename candidate')
    matches = []
    for row in queue:
        review = spots.get(int(row['coco_id']), {})
        matches.append(match_row(row, 'filename', review.get('visual_verdict', 'not_reviewed'), review.get('review_notes', '')))
    for row in new:
        matches.append(match_row(row, 'image_similarity', row['visual_verdict'], row['visual_note']))
    by_image = {row['image_id']: row for row in matches}
    images = []
    for row in draft:
        match = by_image.get(row['image_id'])
        verified = bool(match and match['discovery_method'] == 'image_similarity')
        if verified != bool(row['coco_verified_copy_id']) or (verified and match['coco_id'] != row['coco_verified_copy_id']):
            raise ValueError(f'Reviewed copy does not agree with draft: {row["image_id"]}')
        reason = ('verified_coco_copy' if verified else 'likely_coco_overlap' if match else
                  'internal_duplicate' if row['duplicate_group'] else 'pending_annotation_review')
        flags = ';'.join(flag for flag in row['reasons'].split(';') if flag and flag != 'annotation_completeness_unverified')
        images.append(dict(image_id=row['image_id'], audit_decision='exclude' if verified else 'hold',
                           decision_reason=reason, prior_audit_flags=flags, duplicate_group=row['duplicate_group'],
                           **{name: row[name] for name in CLASSES}))
    return sorted(images, key=lambda row: row['image_id']), sorted(matches, key=lambda row: (row['discovery_method'], row['coco_id']))


def validate(images, matches, train, figshare_images=None):
    if any(tuple(row) != IMAGE_FIELDS for row in images) or any(tuple(row) != MATCH_FIELDS for row in matches):
        raise ValueError('Unexpected columns or column order')
    by_image = {row['image_id']: row for row in images}
    if len(by_image) != len(images) or len(by_image) != 3236:
        raise ValueError('Expected 3,236 unique Figshare image IDs')
    if any(not key.startswith(PREFIX) or '/' in key[len(PREFIX):] or not key[len(PREFIX):] for key in by_image):
        raise ValueError('Expected archive-relative image IDs')
    if figshare_images is not None:
        actual = {PREFIX + path.name for path in figshare_images.iterdir() if path.is_file()}
        if actual != by_image.keys():
            raise ValueError('Manifest inventory does not match the extracted archive')
    original, new = [], []
    seen = set()
    for row in matches:
        key = (row['image_id'], row['coco_id'])
        if key in seen or key[0] not in by_image or not re.fullmatch(r'[0-9]{12}', key[1]):
            raise ValueError(f'Duplicate or invalid match: {key}')
        seen.add(key)
        if row['reference_split'] != 'train2017' or int(key[1]) not in train:
            raise ValueError(f'COCO ID not in the training split: {key[1]}')
        image = by_image[key[0]]
        if row['discovery_method'] == 'filename' and row['visual_verdict'] in {'not_reviewed', 'likely_same_photo'}:
            original.append(key)
            if (image['audit_decision'], image['decision_reason']) != ('hold', 'likely_coco_overlap'):
                raise ValueError(f'Original candidate not held: {key}')
        elif row['discovery_method'] == 'image_similarity' and row['visual_verdict'] == 'same_source_photo' and row['review_note']:
            new.append(key)
            if (image['audit_decision'], image['decision_reason']) != ('exclude', 'verified_coco_copy'):
                raise ValueError(f'Verified copy not excluded: {key}')
        else:
            raise ValueError(f'Unexpected review state: {key}')
    if (len(original), len(new)) != (85, 3) or any(len({pair[i] for pair in group}) != len(group) for group in (original, new) for i in (0, 1)):
        raise ValueError('Expected 85 original and three new one-to-one pairs')
    for i, name in enumerate(('Figshare image IDs', 'COCO IDs')):
        shared = {pair[i] for pair in original} & {pair[i] for pair in new}
        if shared:
            raise ValueError(f'Original and new pairs share {name}: {sorted(shared)}')
        print(f'Original/new intersection ({name}): {len(shared)}')
    if {row['image_id'] for row in images if row['audit_decision'] == 'exclude'} != {key for key, _ in new}:
        raise ValueError('Unexpected exclusions')
    if any(row['audit_decision'] not in {'hold', 'exclude'} or any(row[name] != 'unreviewed' for name in CLASSES) for row in images):
        raise ValueError('This audit release must not approve scoring')
    print(f'Validated {len(images)} images, {len(original)} original pairs, and {len(new)} new pairs.')
    print('New COCO IDs:', ', '.join(sorted(key for _, key in new)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('labels_zip', type=Path)
    parser.add_argument('--figshare-images', type=Path)
    parser.add_argument('--build-from', type=Path, help='Directory with historical local draft and review CSVs')
    args = parser.parse_args()
    train, _ = split_ids(args.labels_zip)
    if args.build_from:
        filenames = ('figshare-test-manifest-overlap-reviewed.csv', 'figshare-coco-review-queue.csv',
                     'coco-visual-spot-check.csv', 'train2017-proposed-new-exclusions.csv')
        inputs = [read_csv(args.build_from / name) for name in filenames]
        images, matches = build(*inputs)
        for row in images:
            for name in CLASSES:
                if row[name] != 'unverified':
                    raise ValueError('Historical master is expected to contain no reviewed classes')
                row[name] = 'unreviewed'
        validate(images, matches, train, args.figshare_images)
        write_csv(args.package / 'images.csv', IMAGE_FIELDS, images)
        write_csv(args.package / 'coco_matches.csv', MATCH_FIELDS, matches)
    else:
        validate(read_csv(args.package / 'images.csv'), read_csv(args.package / 'coco_matches.csv'), train, args.figshare_images)


if __name__ == '__main__':
    main()
