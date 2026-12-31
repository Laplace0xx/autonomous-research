"""Validate the privately held Figshare pilot archive without performing inference."""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image
from io import BytesIO

try:
    from .evaluation import EXPECTED_PILOT_SHA256, load_manifest, sha256_file
    from .run_yolov8n import _label_ground_truth
except ImportError:
    from evaluation import EXPECTED_PILOT_SHA256, load_manifest, sha256_file
    from run_yolov8n import _label_ground_truth


def check_source(path: Path) -> dict:
    if sha256_file(path) != EXPECTED_PILOT_SHA256:
        raise ValueError("Pilot archive SHA-256 differs from archived source")
    rows, eligible = load_manifest(Path(__file__).parent / "pilot_manifest.csv")
    class_counts = Counter()
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for row in rows:
            for k in ("image_path", "label_path"):
                if row[k] not in names:
                    raise ValueError("Missing source image or label from pilot")
            img_bytes = z.read(row["image_path"])
            with Image.open(BytesIO(img_bytes)) as image:
                image.verify()
            lines = [l for l in z.read(row["label_path"]).decode("utf-8-sig").splitlines() if l.strip()]
            if len(lines) != int(row["ground_truth_boxes"]):
                raise ValueError("Recorded source label count disagrees with ZIP")
            if row["split"] == "evaluation_eligible":
                for gt in _label_ground_truth(z.read(row["label_path"]), len(lines)):
                    class_counts[gt["class_id"]] += 1
    return {"status": "source_validated", "pilot_image_count": 48,
            "provisional_evaluation_images": len(eligible), "held_for_box_review": 4,
            "source_pilot_zip_sha256": EXPECTED_PILOT_SHA256,
            "scored_ground_truth_boxes_by_class": {str(k): class_counts[k] for k in (0, 1, 2, 4, 9)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-zip", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check_source(args.pilot_zip), indent=2))


if __name__ == "__main__":
    main()
