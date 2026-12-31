"""Make an aggregate-only YOLOv8n vs YOLO11n pilot comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .evaluation import DIRECT, SUPPORTED
except ImportError:
    from evaluation import DIRECT, SUPPORTED


def compare(reference: dict, candidate: dict) -> dict:
    if reference.get("model") != "yolo11n.pt" or candidate.get("model") != "yolov8n.pt":
        raise ValueError("Expected YOLO11n reference and YOLOv8n candidate, in that order")
    for key in ("image_count", "source_pilot_zip_sha256", "eligible_image_ids_sha256",
                "ap_definition", "direct_four_figshare_ids", "grouped_supplement_figshare_ids"):
        if reference.get(key) != candidate.get(key):
            raise ValueError(f"Comparison inputs disagree on {key}")
    if reference["image_count"] != 44:
        raise ValueError("Expected the same original 44-image pilot")
    out = {"status": "exploratory_pilot_comparison", "image_count": 44,
           "models": ["yolo11n.pt", "yolov8n.pt"], "same_frozen_image_ids": True,
           "source_pilot_zip_sha256": reference["source_pilot_zip_sha256"],
           "eligible_image_ids_sha256": reference["eligible_image_ids_sha256"],
           "not_a_held_out_benchmark": True, "metrics": {}}
    for threshold in ("0.50", "0.75"):
        a, b = reference["metrics"][threshold], candidate["metrics"][threshold]
        metrics = {}
        for metric in ("direct_four_macro_ap_101", "grouped_two_wheeled_ap_101", "exploratory_five_macro_ap_101"):
            metrics[metric] = {"yolo11n": a[metric], "yolov8n": b[metric],
                               "yolov8n_minus_yolo11n": b[metric] - a[metric]}
        metrics["per_class_ap_101"] = {str(c): {
            "yolo11n": a["per_class_ap_101"][str(c)],
            "yolov8n": b["per_class_ap_101"][str(c)],
            "yolov8n_minus_yolo11n": b["per_class_ap_101"][str(c)] - a["per_class_ap_101"][str(c)]
        } for c in SUPPORTED}
        out["metrics"][threshold] = metrics
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "results/yolo11n_reference_summary.json")
    parser.add_argument("--candidate", type=Path, required=True, help="YOLOv8n report.json from the private inference run")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate-only comparison JSON")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output already exists; choose a fresh path")
    obj = compare(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": obj["status"], "images": obj["image_count"]}, indent=2))


if __name__ == "__main__":
    main()
