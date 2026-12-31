# Figshare frozen pilot: YOLOv8n and YOLO11n

This experiment is a small, separate comparison of two COCO-pretrained models on the same 44-image Figshare pilot. It does not modify the repository's baseline configuration, source annotations, or provisional evaluation manifest.

## Verified reference

The provided YOLO11n reference was recomputed from the archived 44-image `mapped_evaluation_input.json`. Its original five-class results match the saved report exactly:

| Measure | YOLO11n result |
| --- | ---: |
| Pilot images selected | 48 |
| Images evaluated | 44 |
| Held for annotation boundary review | 4 |
| TP / FP / FN at confidence 0.25, IoU 0.50 | 37 / 36 / 7 |
| Four direct-class macro AP@0.50 | 0.6968556922 |
| Four direct-class macro AP@0.75 | 0.6413853370 |
| Grouped two-wheeled AP@0.50 | 1.0000000000 |
| Grouped two-wheeled AP@0.75 | 0.8184818482 |
| Original exploratory five-class macro AP@0.50 | 0.7574845538 |
| Original exploratory five-class macro AP@0.75 | 0.6768046392 |

The **four direct classes** are Car, Person, bus, and truck. The **grouped two-wheeled class** pools bicycle and motorcycle predictions and is reported separately, consistent with the proposed class mapping. The five-class numbers reproduce the earlier pilot, but must not be represented as the four-class result.

All AP values here use the pilot's 101-point interpolated, class-aware greedy matching procedure. They are **not** standard COCO mAP@[0.50:0.95]. The original YOLO11n inference was recorded with Ultralytics 8.4.268, `imgsz=640`, `conf=0.001`, `iou=0.70`, and CPU. The new runner specifies `max_det=300`, which was implicit in the original runner.

## Running or reproducing the YOLOv8n comparison

The actual source images and pretrained YOLOv8n checkpoint are **not distributed in the public experiment**. Use the previously saved authorized `figshare_pilot_48_source.zip` and an official COCO-pretrained `yolov8n.pt` checkpoint. From the repository root:

```bash
python -m pip install ultralytics==8.4.268
python -m experiments.figshare_pilot_comparison.check_source --pilot-zip /path/to/figshare_pilot_48_source.zip
python -m experiments.figshare_pilot_comparison.run_yolov8n --pilot-zip /path/to/figshare_pilot_48_source.zip --weights yolov8n.pt --private-output /path/to/private_yolov8n_run
python -m experiments.figshare_pilot_comparison.compare_reports --candidate /path/to/private_yolov8n_run/report.json --output /path/to/private_yolov8n_comparison.json
```

Ultralytics can retrieve its official model weights if the model file is not already present and networking is available. Check the downloaded checkpoint and retain its hash for provenance. The expected original pilot ZIP SHA-256 is recorded in `results/source_preflight_summary.json`.

To rerun metrics from archived private predictions without inference:

```bash
python -m experiments.figshare_pilot_comparison.score_saved_predictions --input /path/to/mapped_evaluation_input.json --model yolo11n.pt --output /path/to/recomputed_summary.json
```

Outputs from the inference runner include a private `mapped_evaluation_input.json` and an aggregate `report.json`. The comparison script generates an aggregate comparison report. The YOLOv8n raw detections were subsequently supplied privately and independently rescored. All per-class AP, macro AP and operating-point counts match the saved aggregates. The 44 ground-truth records also match the original source labels exactly. The raw records are not included in this package.

To repeat the numerical check using authorized private predictions, run:

```bash
python -m experiments.figshare_pilot_comparison.verify_private_yolov8n --input /path/to/mapped_evaluation_input.json
```

Optionally add `--source-zip /path/to/figshare_pilot_48_source.zip` to verify the original label coordinates. The public validation record includes the private input's SHA-256, counts and verification scope. `verify_aggregate_reports` continues to work without any private input.

## Scope and limitations

- The 44-image subset is a preliminary pipeline pilot, not a representative held-out evaluation set.
- Simon's current audit manifest still labels annotation completeness as unreviewed for person, car, bus, and truck. Pilot selection is not equivalent to a fully adjudicated image-class eligibility manifest.
- The original five-class pilot ignores unsupported-category predictions. The separate exploratory scope-aware policy is not used in this comparison. The 19 minibus/Tricycle overlaps are unresolved and are not counted as recovered true positives.
- Comparing the models on identical images and a common scorer improves pilot comparability. It does not establish generalization, uncertainty, or a statistically meaningful performance difference.
- Do not publish original images, raw predictions, model weights, or private notebook records without checking authorization and licenses.

## Repository placement

Copy the `experiments/figshare_pilot_comparison/`, `tests/test_figshare_pilot_comparison.py`, `tests/test_figshare_pilot_aggregate_reports.py`, and `docs/figshare_pilot_comparison_results.md` paths into the existing repository. No existing tracked files are replaced. The `results/` directory contains aggregate model reports, the completed exploratory comparison, and source-validation summaries. Keep the private source ZIP and model outputs outside Git.

The existing `experiments/baseline_eval.py` remains an unimplemented placeholder. This pilot is not its replacement.
