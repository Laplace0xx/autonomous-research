"""Run the COCO-pretrained YOLOv8n comparator on the frozen 44-image pilot.

Requires an authorized copy of the 48-image source archive. All per-image
predictions stay in --private-output; do not commit that directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

try:
    from .evaluation import (
        COCO_NAME_TO_FIGSHARE, EXPECTED_PILOT_SHA256, load_manifest,
        sha256_file, summarize,
    )
except ImportError:
    from evaluation import (
        COCO_NAME_TO_FIGSHARE, EXPECTED_PILOT_SHA256, load_manifest,
        sha256_file, summarize,
    )

THIS_DIR = Path(__file__).resolve().parent


def _label_ground_truth(blob: bytes, expected_line_count: int) -> list[dict]:
    # Keep the original pilot's geometry conversion and eligibility policy.
    lines = [line for line in blob.decode("utf-8-sig").splitlines() if line.strip()]
    if len(lines) != expected_line_count:
        raise ValueError(f"Original label count differs from manifest: {len(lines)} != {expected_line_count}")
    gt = []
    for line in lines:
        fields = line.split()
        if len(fields) != 5:
            raise ValueError("Malformed YOLO annotation")
        c_float, x, y, w, h = map(float, fields)
        if not c_float.is_integer() or not 0 <= c_float <= 10:
            raise ValueError("Invalid source class ID")
        c = int(c_float)
        if not all(-1e-9 <= v <= 1 + 1e-9 for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError("Invalid normalized YOLO annotation")
        if c in (0, 1, 2, 4, 9):
            xyxy = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
            if xyxy[0] < -1e-9 or xyxy[1] < -1e-9 or xyxy[2] > 1 + 1e-9 or xyxy[3] > 1 + 1e-9:
                raise ValueError("Scored annotation extends outside the image")
            gt.append({"class_id": c, "box": xyxy})
    return gt


def run(pilot_zip: Path, weights: str, private_output: Path, *, device: str = "cpu") -> dict:
    if Path(weights).name != "yolov8n.pt":
        raise ValueError("Expected COCO-pretrained yolov8n.pt, not another model")
    if private_output.exists():
        raise FileExistsError("Private output directory already exists; choose a new directory")
    source_sha = sha256_file(pilot_zip)
    if source_sha != EXPECTED_PILOT_SHA256:
        raise ValueError("Pilot ZIP fingerprint does not match the frozen original 48-image source")
    _, eligible = load_manifest(THIS_DIR / "pilot_manifest.csv")
    # Imported only after source validation so failure does not download weights.
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(weights)
    model_names = model.names
    names = {int(k): str(v).lower() for k, v in model_names.items()}
    required = {"bicycle", "motorcycle", "car", "person", "bus", "truck"}
    if len(names) != 80 or not required.issubset(set(names.values())):
        raise ValueError("Model does not expose the expected COCO-80 class vocabulary")

    samples = []
    with zipfile.ZipFile(pilot_zip) as source, tempfile.TemporaryDirectory() as tmp:
        names_in_zip = set(source.namelist())
        for row in eligible:
            if row["image_path"] not in names_in_zip or row["label_path"] not in names_in_zip:
                raise ValueError("Frozen manifest references missing image or label")
            local = Path(tmp) / Path(row["image_path"]).name
            local.write_bytes(source.read(row["image_path"]))
            # Predictions are produced in the original image coordinate system.
            result = model.predict(source=str(local), imgsz=640, conf=0.001,
                                   iou=0.70, max_det=300, device=device,
                                   verbose=False)[0]
            if result.boxes is None:
                raise ValueError("Detector returned no detection boxes container")
            pred = []
            for box in result.boxes:
                name = names[int(box.cls.item())]
                if name in COCO_NAME_TO_FIGSHARE:
                    score = float(box.conf.item())
                    xyxy = [float(v) for v in box.xyxyn[0].tolist()]
                    pred.append({"class_id": COCO_NAME_TO_FIGSHARE[name], "score": score, "box": xyxy})
            gt = _label_ground_truth(source.read(row["label_path"]), int(row["ground_truth_boxes"]))
            samples.append({"image_id": row["image_id"], "ground_truth": gt, "predictions": pred})
            local.unlink()
    # This hash is recorded, not taken as proof of a specific checkpoint release.
    weight_path = Path(weights)
    if not weight_path.is_file():
        ckpt = getattr(model, "ckpt_path", None)
        if ckpt is not None and Path(str(ckpt)).is_file():
            weight_path = Path(str(ckpt))
    weight_hash = sha256_file(weight_path) if weight_path.is_file() else None
    summary = summarize(samples, eligible, model="yolov8n.pt",
                        ultralytics_version=ultralytics.__version__, checkpoint_sha256=weight_hash)
    summary["inference_settings"]["device"] = device
    summary["inference_settings"]["max_det"] = 300
    # Output directory created only after successful inference and metric validation.
    private_output.mkdir(parents=True, exist_ok=False)
    (private_output / "mapped_evaluation_input.json").write_text(
        json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    (private_output / "report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-zip", required=True, type=Path)
    p.add_argument("--weights", default="yolov8n.pt", help="Trusted official COCO YOLOv8n checkpoint")
    p.add_argument("--private-output", type=Path, required=True)
    p.add_argument("--device", default="cpu", help="cpu or CUDA device (e.g. 0)")
    args = p.parse_args()
    summary = run(args.pilot_zip, args.weights, args.private_output, device=args.device)
    print(json.dumps({"status": summary["status"], "model": summary["model"],
                      "images": summary["image_count"], "private_report": str(args.private_output / "report.json")}, indent=2))


if __name__ == "__main__":
    main()
