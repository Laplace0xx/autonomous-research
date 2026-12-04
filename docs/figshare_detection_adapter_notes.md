# Figshare detection input adapter

## Purpose

`experiments/figshare_detection_adapter.py` converts predictions and annotations
for one image into the box types used by `figshare_box_matching.py`. It neither
runs model inference nor computes detection metrics.

## Inputs

- `predictions_from_ultralytics_result` reads `boxes.xyxy`, `boxes.conf`, and
  `boxes.cls` from one Ultralytics detection result. It checks the original
  image shape, class IDs, confidence values, and box geometry. Detection order
  is preserved. An empty detection result is valid; missing box output is not.
- `ground_truth_from_yolo_text` parses a Figshare YOLO label file, applies a
  supplied Figshare-to-COCO crosswalk, and converts the boxes to pixel XYXY
  coordinates. Unmapped source classes raise an error.

Both functions return immutable box records accepted by the existing matcher.
They require no additional dependencies.

## Assumptions and scope

The caller must confirm that predictions and labels refer to the same image
and use its original dimensions. Model IDs must follow the intended COCO
80-class ordering. The seven classes in `configs/baseline.yaml` are not an
equivalent mapping.

An empty label file does not establish that the image contains no relevant
objects. Dataset provenance, annotation completeness, image eligibility, and
handling of unmapped categories such as minibus require separate decisions.
Confidence filtering, non-maximum suppression, and scoring are also outside
this adapter. Do not use these outputs to report TP/FP/FN or AP/mAP until the
evaluation protocol is defined.

## Tests

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_figshare_*.py' -v
```

The adapter tests use synthetic stand-ins for Ultralytics result fields.
They do not test model inference or Figshare image-label pairing.
