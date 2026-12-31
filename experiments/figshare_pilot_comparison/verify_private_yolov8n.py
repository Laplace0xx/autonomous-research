"""Independently check private YOLOv8n mapped detections against public aggregates.

Reads a locally supplied private JSON file. It does not publish or copy predictions.
This is a pilot scoring check, not official COCOeval or checkpoint authentication.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CATEGORIES = (0, 1, 2, 4, 9)
DIRECT = (1, 2, 4, 9)


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = w * h
    return shared / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - shared)


def average_precision(samples, category, threshold):
    truth = {s['image_id']: [g['box'] for g in s['ground_truth'] if g['class_id'] == category] for s in samples}
    total = sum(map(len, truth.values()))
    if not total:
        raise ValueError(f'No ground truth for category {category}')
    predicted = sorted(
        ((p['score'], s['image_id'], j, p['box']) for s in samples
         for j, p in enumerate(s['predictions']) if p['class_id'] == category),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    matched = defaultdict(set)
    tp = fp = 0
    precision_recall = []
    for confidence, image_id, pred_index, box in predicted:
        options = [(overlap(box, gt), -i, i) for i, gt in enumerate(truth[image_id])
                   if i not in matched[image_id]]
        best = max(options, default=(-1.0, 0, -1))
        if best[0] >= threshold:
            tp += 1
            matched[image_id].add(best[2])
        else:
            fp += 1
        precision_recall.append((tp / total, tp / (tp + fp)))
    return sum(max((p for r, p in precision_recall if r >= step / 100), default=0.0)
               for step in range(101)) / 101


def operating_counts(samples, threshold, confidence=0.25):
    result = {c: {'tp': 0, 'fp': 0, 'fn': 0} for c in CATEGORIES}
    for sample in samples:
        for category in CATEGORIES:
            truth = [g['box'] for g in sample['ground_truth'] if g['class_id'] == category]
            predicted = sorted(
                ((p['score'], j, p['box']) for j, p in enumerate(sample['predictions'])
                 if p['class_id'] == category and p['score'] >= confidence),
                key=lambda x: (-x[0], x[1]),
            )
            used = set()
            for _, index, box in predicted:
                options = [(overlap(box, gt), -j, j) for j, gt in enumerate(truth) if j not in used]
                best = max(options, default=(-1.0, 0, -1))
                if best[0] >= threshold:
                    result[category]['tp'] += 1
                    used.add(best[2])
                else:
                    result[category]['fp'] += 1
            result[category]['fn'] += len(truth) - len(used)
    return result


def require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f'Mismatch: {label}: {actual!r} vs {expected!r}')


def require_close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f'Mismatch: {label}: {actual!r} vs {expected!r}')


def verify(raw_path, *, report_path=None, audit_path=None, manifest_path=None, source_zip=None):
    report = json.loads((report_path or HERE/'results/yolov8n_aggregate_report.json').read_text())
    audit = json.loads((audit_path or HERE/'results/yolov8n_raw_verification.json').read_text())
    with (manifest_path or HERE/'pilot_manifest.csv').open(newline='',encoding='utf-8-sig') as handle:
        manifest = list(csv.DictReader(handle))
    eligible = {row['image_id']: row for row in manifest if row['split'] == 'evaluation_eligible'}
    require_equal(len(eligible), 44, 'eligible pilot images')
    ident_hash = hashlib.sha256(('\n'.join(sorted(eligible))+'\n').encode()).hexdigest()
    require_equal(ident_hash, report['eligible_image_ids_sha256'], 'eligible image IDs hash')
    require_equal(ident_hash, audit['eligible_image_ids_sha256'], 'audit image IDs hash')
    require_equal(hashlib.sha256(raw_path.read_bytes()).hexdigest(),audit['raw_predictions_sha256'],'raw input checksum')
    samples = json.loads(raw_path.read_text(encoding='utf-8'))
    if not isinstance(samples,list) or len(samples)!=44:
        raise ValueError('Expected 44 image records')
    ids = [s['image_id'] for s in samples]
    require_equal(len(set(ids)), len(ids), 'unique image IDs')
    require_equal(set(ids),set(eligible),'frozen image set')
    for sample in samples:
        for field in ('ground_truth','predictions'):
            if not isinstance(sample.get(field),list):
                raise ValueError(f'Invalid {field} list')
            for entry in sample[field]:
                if type(entry.get('class_id')) is not int or entry['class_id'] not in CATEGORIES:
                    raise ValueError('Invalid class ID')
                box=entry.get('box')
                if not isinstance(box,list) or len(box)!=4 or any(type(x) not in (float,int) or not math.isfinite(x) or x<0 or x>1 for x in box) or box[2]<=box[0] or box[3]<=box[1]:
                    raise ValueError('Invalid normalized box')
                if field=='predictions':
                    score=entry.get('score')
                    if type(score) not in (int,float) or not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError('Invalid confidence')
    require_equal(sum(len(s['ground_truth']) for s in samples),audit['ground_truth_box_count'],'ground truth count')
    require_equal(sum(len(s['predictions']) for s in samples),audit['mapped_prediction_count'],'mapped detection count')
    for c in CATEGORIES:
        actual=sum(g['class_id']==c for s in samples for g in s['ground_truth'])
        require_equal(actual,report['ground_truth_count_by_class'][str(c)],f'GT class {c}')
    if source_zip is not None:
        require_equal(hashlib.sha256(source_zip.read_bytes()).hexdigest(), audit['source_pilot_zip_sha256'], 'pilot source ZIP fingerprint')
        with ZipFile(source_zip) as source:
            for sample in samples:
                row=eligible[sample['image_id']]
                text=source.read(row['label_path']).decode('utf-8-sig')
                annotations=[line for line in text.splitlines() if line.strip()]
                require_equal(len(annotations),int(row['ground_truth_boxes']),'label count')
                mapped=[]
                for line in annotations:
                    parts=line.split()
                    if len(parts)!=5: raise ValueError('Malformed label')
                    c=int(parts[0]);x,y,w,h=(float(v) for v in parts[1:])
                    if c in CATEGORIES:
                        mapped.append({'class_id':c,'box':[x-w/2,y-h/2,x+w/2,y+h/2]})
                require_equal(len(mapped),len(sample['ground_truth']),'mapped label count')
                for a,b in zip(mapped,sample['ground_truth']):
                    require_equal(a['class_id'],b['class_id'],'source GT class')
                    for i,j in zip(a['box'],b['box']): require_close(i,j,'source GT box coordinate')
    for threshold in (0.5,0.75):
        label=f'{threshold:.2f}'
        stored=report['metrics'][label]
        aps={str(c):average_precision(samples,c,threshold) for c in CATEGORIES}
        for c in CATEGORIES:
            require_close(aps[str(c)],stored['per_class_ap_101'][str(c)],f'AP {label}, class {c}')
        require_close(sum(aps[str(c)] for c in DIRECT)/4,stored['direct_four_macro_ap_101'],f'four-class AP {label}')
        require_close(sum(aps.values())/5,stored['exploratory_five_macro_ap_101'],f'five-class AP {label}')
        require_close(aps['0'],stored['grouped_two_wheeled_ap_101'],f'grouped AP {label}')
        counts=operating_counts(samples,threshold)
        for c in CATEGORIES:
            require_equal(counts[c],stored['confidence_0_25']['per_class'][str(c)],f'operating counts {label} class {c}')
        totals={k:sum(counts[c][k] for c in CATEGORIES) for k in ('tp','fp','fn')}
        require_equal(totals,stored['confidence_0_25']['micro'],f'operating totals {label}')
    return {'images':len(samples),'ground_truth_boxes':audit['ground_truth_box_count'],
            'mapped_detections':audit['mapped_prediction_count'],
            'source_ground_truth_verified':source_zip is not None,
            'metrics_reproduced':True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path,help='Private mapped_evaluation_input.json')
    p.add_argument('--source-zip',type=Path,help='Optional private 48-image pilot ZIP for label verification')
    args=p.parse_args()
    print(json.dumps(verify(args.input,source_zip=args.source_zip),indent=2))


if __name__=='__main__':
    main()
