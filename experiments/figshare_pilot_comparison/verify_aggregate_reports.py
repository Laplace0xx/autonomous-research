"""Check consistency of saved exploratory pilot reports without source images.

This checks arithmetic, class membership, and pilot identities. It does not
independently rescore YOLOv8n detections or authenticate the model checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from .evaluation import DIRECT, SUPPORTED, eligible_image_ids_hash, load_manifest, EXPECTED_PILOT_SHA256
from .compare_reports import compare

HERE = Path(__file__).resolve().parent
GT_CLASSES = tuple(str(x) for x in SUPPORTED)


def _equal(a: object, b: object, name: str) -> None:
    if a != b:
        raise ValueError(f"Mismatched {name}")


def _close(a: float, b: float, name: str) -> None:
    if not math.isclose(a, b, abs_tol=1e-12, rel_tol=0.0):
        raise ValueError(f"Inconsistent {name}: {a} != {b}")


def verify(reference: dict, candidate: dict, saved_comparison: dict, manifest_path: Path) -> None:
    _, eligible = load_manifest(manifest_path)
    for role, report, expected_model in (
        ("reference", reference, "yolo11n.pt"), ("candidate", candidate, "yolov8n.pt")
    ):
        _equal(report.get("status"), "completed", f"{role} status")
        _equal(report.get("model"), expected_model, f"{role} model")
        _equal(report.get("image_count"), len(eligible), f"{role} image count")
        _equal(report.get("source_pilot_zip_sha256"), EXPECTED_PILOT_SHA256, f"{role} source hash")
        _equal(report.get("eligible_image_ids_sha256"), eligible_image_ids_hash(eligible), f"{role} eligible IDs hash")
        _equal(report.get("direct_four_figshare_ids"), list(DIRECT), f"{role} direct classes")
        _equal(report.get("grouped_supplement_figshare_ids"), [0], f"{role} grouped class")
        _equal(set(report.get("ground_truth_count_by_class", {})), set(GT_CLASSES), f"{role} GT classes")
        _equal(set(report.get("figshare_classes", {})), set(GT_CLASSES), f"{role} class labels")
        _equal(set(report.get("metrics", {})), {"0.50", "0.75"}, f"{role} thresholds")
        _equal(report.get("point_metric_confidence"), 0.25, f"{role} fixed-confidence threshold")
        _equal(report.get("inference_settings", {}).get("imgsz"), 640, f"{role} image size")
        _equal(report.get("inference_settings", {}).get("conf"), 0.001, f"{role} confidence floor")
        _equal(report.get("inference_settings", {}).get("nms_iou"), 0.7, f"{role} NMS threshold")
        _equal(report.get("inference_settings", {}).get("max_det"), 300, f"{role} max detections")
        for threshold, values in report["metrics"].items():
            ap = values["per_class_ap_101"]
            _equal(set(ap), set(GT_CLASSES), f"{role} AP class IDs {threshold}")
            if any(type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 for x in ap.values()):
                raise ValueError(f"Invalid {role} AP values")
            _close(values["direct_four_macro_ap_101"], sum(ap[str(c)] for c in DIRECT)/len(DIRECT), f"{role} four-class macro")
            _close(values["exploratory_five_macro_ap_101"], sum(ap.values())/len(ap), f"{role} five-class macro")
            _close(values["grouped_two_wheeled_ap_101"], ap["0"], f"{role} grouped class")
            point=values["confidence_0_25"]
            _equal(set(point["per_class"]), set(GT_CLASSES), f"{role} point classes")
            for cls, counts in point["per_class"].items():
                for k in ("tp","fp","fn"):
                    v=counts[k]
                    if type(v) is not int or v<0:
                        raise ValueError(f"Invalid {role} count {cls}/{k}")
                _equal(counts["tp"]+counts["fn"], report["ground_truth_count_by_class"][cls], f"{role} GT count {threshold}/{cls}")
            for k in ("tp","fp","fn"):
                _equal(point["micro"][k], sum(v[k] for v in point["per_class"].values()), f"{role} micro {threshold}/{k}")
    for key in ("ground_truth_count_by_class", "ap_definition", "source_pilot_zip_sha256", "eligible_image_ids_sha256"):
        _equal(reference[key], candidate[key], f"cross-model {key}")
    digest=candidate.get("checkpoint_sha256")
    if not isinstance(digest,str) or re.fullmatch("[0-9a-f]{64}",digest) is None:
        raise ValueError("YOLOv8n checkpoint SHA-256 must be present")
    computed=compare(reference,candidate)
    for key in computed:
        if key!="metrics":
            _equal(saved_comparison.get(key),computed[key],f"comparison {key}")
    _equal(set(saved_comparison.get("metrics",{})), set(computed["metrics"]), "comparison thresholds")
    for threshold, reported in computed["metrics"].items():
        original=saved_comparison["metrics"][threshold]
        _equal(set(original),set(reported),f"comparison metric set {threshold}")
        for metric, obj in reported.items():
            if metric=="per_class_ap_101":
                _equal(set(original[metric]),set(obj),f"per-class comparison IDs {threshold}")
                pairs=[(f"{metric}/{cls}", original[metric][cls], values) for cls,values in obj.items()]
            else:
                pairs=[(metric,original[metric],obj)]
            for label,stored,recomputed in pairs:
                _equal(set(stored),set(recomputed),f"delta fields {threshold}/{label}")
                for k in stored:
                    _close(stored[k],recomputed[k],f"comparison {threshold}/{label}/{k}")


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=HERE/"results/yolo11n_reference_summary.json")
    p.add_argument("--candidate", type=Path, default=HERE/"results/yolov8n_aggregate_report.json")
    p.add_argument("--comparison", type=Path, default=HERE/"results/yolov8n_vs_yolo11n_comparison.json")
    p.add_argument("--manifest", type=Path, default=HERE/"pilot_manifest.csv")
    args=p.parse_args()
    verify(*[json.loads(x.read_text(encoding="utf-8")) for x in (args.reference,args.candidate,args.comparison)], args.manifest)
    print("PASS: aggregate arithmetic, model classes, and pilot identifiers")
    print("RAW CHECK: separately completed; use verify_private_yolov8n with the authorized private input")
    print("NOT CHECKED BY THIS COMMAND: raw predictions, checkpoint origin, and final benchmark eligibility")

if __name__ == "__main__":
    main()
