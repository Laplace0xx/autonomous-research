# YOLOv8n and YOLO11n on the Figshare pilot

## Scope

Both COCO-pretrained detectors were evaluated on the same 44 images selected from a 48-image Figshare pilot. The image-set identifiers, source ZIP fingerprint, category mapping and metric definitions match between the saved reports. This is an exploratory pipeline comparison, not a finalized held-out benchmark.

The primary reporting set consists of four directly mapped Figshare classes: Car, Person, bus and truck. The grouped two-wheeled class, combining bicycle and motorcycle predictions, is supplementary.

## Aggregate results

All AP figures use confidence-ranked greedy one-to-one matching at the indicated IoU threshold, followed by 101-point interpolated precision. They are not official COCOeval AP or mAP@[0.50:0.95]. Differences below are **YOLOv8n minus YOLO11n**, in percentage points.

| Metric | YOLO11n | YOLOv8n | Difference |
| --- | ---: | ---: | ---: |
| Four-class macro AP@0.50 | 69.69% | 68.48% | -1.21 |
| Four-class macro AP@0.75 | 64.14% | 60.93% | -3.21 |
| Grouped two-wheeled AP@0.50 | 100.00% | 94.34% | -5.66 |
| Grouped two-wheeled AP@0.75 | 81.85% | 89.20% | +7.35 |
| Exploratory five-class macro AP@0.50 | 75.75% | 73.65% | -2.10 |
| Exploratory five-class macro AP@0.75 | 67.68% | 66.59% | -1.09 |

### Class-wise AP

| Figshare class | YOLO11n AP50 | YOLOv8n AP50 | YOLO11n AP75 | YOLOv8n AP75 | GT objects |
| --- | ---: | ---: | ---: | ---: | ---: |
| Car | 68.00% | 54.76% | 52.43% | 44.73% | 13 |
| Person | 75.65% | 75.16% | 75.65% | 60.04% | 13 |
| bus | 70.30% | 83.50% | 70.30% | 83.50% | 2 |
| truck | 64.79% | 60.49% | 58.17% | 55.46% | 11 |
| 2 wheeled vehicles (supplementary) | 100.00% | 94.34% | 81.85% | 89.20% | 5 |

At confidence 0.25 and IoU 0.50, the archived operating-point counts were 37 TP, 36 FP, 7 FN for YOLO11n, and 32 TP, 38 FP, 12 FN for YOLOv8n. These counts include the grouped class and are not the four-class-only totals.

## Provenance and checks

- The YOLOv8n Colab notebook records completed `yolov8n.pt` inference with Ultralytics `8.4.268`, `imgsz=640`, `conf=0.001`, `iou=0.70`, `max_det=300`, and CUDA device `0`.
- The YOLOv8n result records checkpoint SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. The hash identifies the reported file; it was not independently compared with an official release digest.
- The YOLO11n reference was regenerated from archived saved predictions. The original YOLO11n run used CPU with matching documented inference settings and the default `max_det=300`. Its checkpoint SHA-256 was not retained.
- Both saved reports identify the same 44 images and original source archive using SHA-256 fingerprints. The source archive hash was independently checked against the private input ZIP, without distributing it.
- The aggregate comparison was recalculated and checked against both reports. YOLOv8n per-image predictions were subsequently supplied privately. Their 44 image identifiers, 1,823 mapped detections and 44 ground-truth boxes were validated. An independent scorer reproduced every reported class AP and TP/FP/FN result at IoU 0.50 and 0.75. All 44 ground-truth boxes also matched the source pilot labels. The raw records remain private, with a SHA-256 fingerprint and scope record in `results/yolov8n_raw_verification.json`.

To verify the public reports:

```bash
python -m experiments.figshare_pilot_comparison.verify_aggregate_reports
python -m pytest -q tests/test_figshare_pilot_comparison.py tests/test_figshare_pilot_aggregate_reports.py
```

## Interpretation and limitations

These results describe the behavior of two standard COCO-pretrained detectors on a small, nonrandom pilot, not a Laplace-method detector comparison. The bus category has only two ground-truth boxes. Differences cannot be interpreted as statistically reliable improvements or regressions.

The underlying class annotations have not been approved as complete in the collaborative audit manifest. Predictions overlapping minibus and Tricycle annotations remain ambiguous. The pilot's scoring convention excludes unsupported target categories without an adjudicated class-wise ignore policy, so apparent false positives may depend on that decision. No scope-aware sensitivity result is presented as a model-performance gain.

This package intentionally excludes source photographs, label files, raw per-image predictions, model weights and Colab notebooks. Independent numerical replication of YOLOv8n AP has been completed against the private `mapped_evaluation_input.json`. Other researchers would need authorized access to the private input to repeat it. Independent model inference and checkpoint provenance verification have not been completed. Final evaluation also requires a frozen test set and reviewed annotation eligibility.
