"""Check COCO IDs using Ultralytics' COCO 2017 split lists (no images needed)."""
import argparse
import csv
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def split_ids(archive):
    with ZipFile(archive) as source:
        lists = []
        for split, expected in (('train2017', 118287), ('val2017', 5000)):
            member, = [name for name in source.namelist() if PurePosixPath(name).name == f'{split}.txt']
            paths = source.read(member).decode('utf-8').splitlines()
            ids = [int(PurePosixPath(line.strip()).stem) for line in paths if line.strip()]
            if len(set(ids)) != len(ids) or len(ids) != expected:
                raise ValueError(f'Unexpected size or duplicate IDs in {split}')
            lists.append(set(ids))
    if lists[0] & lists[1]:
        raise ValueError('COCO training and validation lists overlap')
    return tuple(lists)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels_zip', type=Path)
    parser.add_argument('pairs_csv', type=Path)
    parser.add_argument('output_csv', type=Path)
    args = parser.parse_args()
    train, val = split_ids(args.labels_zip)
    with args.pairs_csv.open(newline='', encoding='utf-8') as source:
        rows = list(csv.DictReader(source))
    with args.output_csv.open('x', newline='', encoding='utf-8') as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(('image_id', 'coco_id', 'in_train2017', 'in_val2017'))
        for row in rows:
            image_id = row.get('image_id') or f'dataset/images/{row["figshare_filename"]}'
            key = int(row['coco_id'])
            writer.writerow((image_id, f'{key:012d}', str(key in train).lower(), str(key in val).lower()))
    print(f'Checked {len(rows)} pair IDs.')


if __name__ == '__main__':
    main()
