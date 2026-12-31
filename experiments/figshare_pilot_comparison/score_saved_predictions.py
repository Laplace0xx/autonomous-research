"""Recompute aggregate pilot metrics from private mapped prediction records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from .evaluation import load_manifest, read_samples, summarize
except ImportError:
    from evaluation import load_manifest, read_samples, summarize

THIS_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Private mapped_evaluation_input.json")
    parser.add_argument("--model", required=True, choices=["yolo11n.pt", "yolov8n.pt"])
    parser.add_argument("--output", required=True, type=Path, help="Aggregate-only JSON report")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Report already exists; choose a fresh output path")
    _, eligible = load_manifest(THIS_DIR / "pilot_manifest.csv")
    samples = read_samples(args.input, eligible)
    report = summarize(samples, eligible, model=args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"model": args.model, "image_count": report["image_count"],
                      "direct_four_ap50": report["metrics"]["0.50"]["direct_four_macro_ap_101"]}, indent=2))


if __name__ == "__main__":
    main()
