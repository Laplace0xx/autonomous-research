# Figshare box matching

## Input and matching rules

`experiments/figshare_box_matching.py` matches predictions to reference boxes for one image and one explicitly selected COCO model class. Inputs use absolute XYXY coordinates and must be filtered to that class before calling `match_one_class`. Boxes, class IDs, confidence values, and the IoU threshold are validated.

Predictions are processed by descending confidence. A prediction matches the available reference box with the highest IoU, provided that IoU meets the inclusive threshold. Each reference box can be assigned once. Equal confidence values preserve prediction input order; equal IoUs select the lower reference-box index.

The result contains matched pairs with their original indices and IoUs, plus unmatched prediction and reference indices. Unmatched prediction indices follow confidence order. Unmatched reference indices are sorted by original index.

## Evaluation scope

This module returns geometric associations, not benchmark true-positive or false-positive classifications or AP/mAP scores. It does not implement COCO ignore, crowd, area, or maximum-detection rules. A scoring pipeline still needs an agreed image set, annotation-completeness review, and policy for unmapped source categories such as `minibus`.

The module does not modify the baseline evaluator or source labels.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_figshare_*.py' -v
```

The tests use synthetic inputs and verify the matching contract; they are not a dataset-level evaluation.
