"""Pilot-only AP and operating-point metric reproduction.

This deliberately retains the original 101-point interpolated matching policy.
It is not the official COCOeval implementation and does not grant class-wise
annotation completeness or held-out benchmark eligibility.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

SUPPORTED = (0, 1, 2, 4, 9)
DIRECT = (1, 2, 4, 9)
GROUPED = (0,)
CLASS_NAMES = {0: "2 wheeled vehicles", 1: "Car", 2: "Person", 4: "bus", 9: "truck"}
EXPECTED_PILOT_SHA256 = "4be41e52c8166c4e57c854978a1d99feac4947511588783cebce02b89671f2d8"
COCO_NAME_TO_FIGSHARE = {"bicycle": 0, "motorcycle": 0, "car": 1, "person": 2, "bus": 4, "truck": 9}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> tuple[list[dict], list[dict]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"image_id", "image_path", "label_path", "ground_truth_boxes", "split"}
    if len(rows) != 48 or not rows or not required.issubset(rows[0]):
        raise ValueError("Expected the original 48-image pilot manifest")
    if len({r["image_id"] for r in rows}) != 48 or len({r["image_path"] for r in rows}) != 48:
        raise ValueError("Pilot manifest contains duplicate image IDs or paths")
    for row in rows:
        img = row["image_path"]
        lbl = row["label_path"]
        if not img.startswith("dataset/images/") or not lbl.startswith("dataset/labels/"):
            raise ValueError("Unexpected image/label archive paths")
        if Path(img).stem != Path(lbl).stem:
            raise ValueError("Image/label stem mismatch")
        if not row["ground_truth_boxes"].isdigit():
            raise ValueError("Non-integer label count in pilot manifest")
        if row["split"] not in {"evaluation_eligible", "held_for_annotation_review"}:
            raise ValueError("Unknown pilot disposition")
    eligible = [r for r in rows if r["split"] == "evaluation_eligible"]
    if len(eligible) != 44:
        raise ValueError("Expected 44 provisionally eligible pilot images")
    return rows, eligible


def eligible_image_ids_hash(eligible: list[dict]) -> str:
    ids = sorted(r["image_id"] for r in eligible)
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def _validate_box(box: object) -> None:
    if not isinstance(box, list) or len(box) != 4 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in box
    ):
        raise ValueError("Expected four finite box coordinates")
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Invalid box geometry")


def validate_samples(samples: object, eligible: list[dict]) -> list[dict]:
    if not isinstance(samples, list) or len(samples) != 44:
        raise ValueError("Expected exactly 44 saved-image records")
    allowed = {r["image_id"] for r in eligible}
    seen = set()
    for sample in samples:
        if not isinstance(sample, dict) or sample.get("image_id") not in allowed:
            raise ValueError("Saved predictions reference an unexpected image")
        if sample["image_id"] in seen:
            raise ValueError("Duplicate image in saved predictions")
        seen.add(sample["image_id"])
        for key in ("ground_truth", "predictions"):
            entries = sample.get(key)
            if not isinstance(entries, list):
                raise ValueError(f"{key} must be a list")
            for box in entries:
                if type(box.get("class_id")) is not int or box["class_id"] not in SUPPORTED:
                    raise ValueError("An unsupported category entered pilot scoring")
                _validate_box(box.get("box"))
                if key == "predictions":
                    score = box.get("score")
                    if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError("Invalid predicted confidence")
    if seen != allowed:
        raise ValueError("Saved predictions are not on the frozen 44-image subset")
    return samples


def iou(a: list[float], b: list[float]) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def operating_counts(samples: list[dict], iou_threshold: float, confidence: float = 0.25) -> dict:
    counts = {c: {"tp": 0, "fp": 0, "fn": 0} for c in SUPPORTED}
    for sample in samples:
        gt = sample["ground_truth"]
        preds = [p for p in sample["predictions"] if p["score"] >= confidence]
        used = set()
        for idx, p in sorted(enumerate(preds), key=lambda x: (-x[1]["score"], x[0])):
            options = [(iou(p["box"], g["box"]), j) for j, g in enumerate(gt)
                       if j not in used and g["class_id"] == p["class_id"]]
            best = max(options, key=lambda x: (x[0], -x[1])) if options else (0.0, None)
            if best[1] is not None and best[0] >= iou_threshold:
                used.add(best[1])
                counts[p["class_id"]]["tp"] += 1
            else:
                counts[p["class_id"]]["fp"] += 1
        for j, g in enumerate(gt):
            if j not in used:
                counts[g["class_id"]]["fn"] += 1
    micro = {name: sum(counts[c][name] for c in SUPPORTED) for name in ("tp", "fp", "fn")}
    return {"per_class": {str(c): counts[c] for c in SUPPORTED}, "micro": micro}


def ap_101(samples: list[dict], cls: int, iou_threshold: float) -> float | None:
    gt_by_image = {s["image_id"]: [g for g in s["ground_truth"] if g["class_id"] == cls] for s in samples}
    total = sum(map(len, gt_by_image.values()))
    if total == 0:
        return None
    detections = sorted(
        ((p["score"], s["image_id"], idx, p) for s in samples
         for idx, p in enumerate(s["predictions"]) if p["class_id"] == cls),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    matched = defaultdict(set)
    tp = fp = 0
    precision = []
    recall = []
    for score, image_id, idx, p in detections:
        candidates = [(iou(p["box"], g["box"]), j) for j, g in enumerate(gt_by_image[image_id])
                      if j not in matched[image_id]]
        best = max(candidates, key=lambda x: (x[0], -x[1])) if candidates else (0.0, None)
        if best[1] is not None and best[0] >= iou_threshold:
            tp += 1
            matched[image_id].add(best[1])
        else:
            fp += 1
        precision.append(tp / (tp + fp))
        recall.append(tp / total)
    return sum(max([p for p, r in zip(precision, recall) if r >= k / 100] or [0])
               for k in range(101)) / 101


def summarize(samples: list[dict], eligible: list[dict], *, model: str,
              ultralytics_version: str | None = None, checkpoint_sha256: str | None = None) -> dict:
    validate_samples(samples, eligible)
    gt_counts = {str(c): sum(g["class_id"] == c for s in samples for g in s["ground_truth"])
                 for c in SUPPORTED}
    results = {}
    for threshold in (0.50, 0.75):
        aps = {str(c): ap_101(samples, c, threshold) for c in SUPPORTED}
        five = [aps[str(c)] for c in SUPPORTED]
        four = [aps[str(c)] for c in DIRECT]
        if any(v is None for v in five):
            raise ValueError("Pilot reference requires GT for every selected class")
        results[f"{threshold:.2f}"] = {
            "per_class_ap_101": aps,
            "direct_four_macro_ap_101": sum(four) / len(four),
            "grouped_two_wheeled_ap_101": aps["0"],
            "exploratory_five_macro_ap_101": sum(five) / len(five),
            "confidence_0_25": operating_counts(samples, threshold),
        }
    return {
        "status": "completed", "model": model,
        "model_training": "COCO pretrained", "ultralytics_version": ultralytics_version,
        "checkpoint_sha256": checkpoint_sha256,
        "image_count": len(samples), "source_pilot_zip_sha256": EXPECTED_PILOT_SHA256,
        "eligible_image_ids_sha256": eligible_image_ids_hash(eligible),
        "figshare_classes": {str(c): CLASS_NAMES[c] for c in SUPPORTED},
        "direct_four_figshare_ids": list(DIRECT),
        "grouped_supplement_figshare_ids": list(GROUPED),
        "ground_truth_count_by_class": gt_counts,
        "inference_settings": {"imgsz": 640, "conf": 0.001, "nms_iou": 0.70,
                               "max_det": 300, "device": "cpu"},
        "point_metric_confidence": 0.25,
        "ap_definition": "Class-aware greedy 1:1 matching with 101 recall-point interpolation; not COCOeval AP50-95",
        "evaluation_status": "Exploratory pilot; annotations and ignore policy not frozen for held-out scoring",
        "metrics": results,
    }


def read_samples(path: Path, eligible: list[dict]) -> list[dict]:
    samples = json.loads(path.read_text(encoding="utf-8"))
    return validate_samples(samples, eligible)
