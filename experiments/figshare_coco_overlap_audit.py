"""Build a review manifest from a Figshare-to-COCO image comparison.

Inputs are the two CSV files produced during the original Figshare v1 audit.
This module never reads or changes image files and does not edit dataset splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

CANDIDATE_FIELDS = ("FigshareFile", "COCOSplit", "COCOImageID", "LabelExists")
SIMILARITY_FIELDS = ("FigshareFile", "COCOImageID", "Status", "ExactSHA256", "PixelMAE")
COCO_FILENAME = re.compile(r"COCO_((?:train|val)20[0-9]{2})_([0-9]{12})\.(?:jpg|jpeg|png)$", re.IGNORECASE)
OUTPUT_FIELDS = (
    "FigshareFile", "COCOSplit", "COCOImageID", "LabelExists", "ComparisonStatus",
    "ExactSHA256", "PixelMAE", "AuditCategory", "ReviewAction",
)


class AuditError(ValueError):
    """Raised when an audit input is missing or inconsistent."""


def read_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.is_file():
        raise AuditError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise AuditError(f"CSV has no header: {path}")
        missing = [name for name in required if name not in reader.fieldnames]
        if missing:
            raise AuditError(f"CSV {path} is missing columns: {', '.join(missing)}")
        rows = list(reader)
    if not rows:
        raise AuditError(f"CSV contains no data rows: {path}")
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise AuditError(f"CSV has malformed rows: {path}")
    return rows


def normalize_figshare_path(path: str) -> str:
    """Use portable relative-path spelling when matching CSV records.

    PowerShell CSV exports and Python pathlib on Windows may emit backslashes,
    while tar archive listings use forward slashes. Keep original files intact.
    """
    normalized = path.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized


def key(row: dict[str, str]) -> tuple[str, str]:
    return (normalize_figshare_path(row["FigshareFile"]), row["COCOImageID"])


def parse_bool(value: str, context: str) -> bool:
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise AuditError(f"{context}: expected True or False, got {value!r}")


def index_unique(rows: list[dict[str, str]], label: str) -> dict[tuple[str, str], dict[str, str]]:
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        name, image_id = key(row)
        if not name or not image_id:
            raise AuditError(f"{label} contains a blank FigshareFile or COCOImageID")
        if not (len(image_id) == 12 and image_id.isascii() and image_id.isdigit()):
            raise AuditError(f"{label}: invalid COCO image ID {image_id!r}")
        if (name, image_id) in indexed:
            raise AuditError(f"{label} has duplicate entry: {name} / {image_id}")
        indexed[(name, image_id)] = row
    return indexed


def validate_candidate_source(row: dict[str, str]) -> None:
    """Check CSV provenance fields against the COCO source name in the file path."""
    filename = row["FigshareFile"]
    match = COCO_FILENAME.search(filename)
    if match is None:
        raise AuditError(f"Candidate file does not contain a supported COCO source name: {filename!r}")
    named_split, named_id = match.group(1).lower(), match.group(2)
    if row["COCOSplit"] != named_split:
        raise AuditError(
            f"{filename}: COCOSplit {row['COCOSplit']!r} does not match filename {named_split!r}"
        )
    if row["COCOImageID"] != named_id:
        raise AuditError(
            f"{filename}: COCOImageID {row['COCOImageID']!r} does not match filename {named_id!r}"
        )


def build_manifest(
    candidates: list[dict[str, str]],
    similarities: list[dict[str, str]],
    screening_mae: float = 5.0,
) -> tuple[list[dict[str, str]], dict]:
    if not math.isfinite(screening_mae) or not (0 <= screening_mae <= 255):
        raise AuditError("screening_mae must be a finite number between 0 and 255")
    cand = index_unique(candidates, "Candidates")
    for candidate in cand.values():
        validate_candidate_source(candidate)
    sims = index_unique(similarities, "Similarity results")
    if cand.keys() != sims.keys():
        missing = sorted(cand.keys() - sims.keys())
        unexpected = sorted(sims.keys() - cand.keys())
        raise AuditError(
            "Candidate/similarity rows do not match: "
            f"{len(missing)} missing, {len(unexpected)} unexpected. "
            f"First missing={missing[:1]}, first unexpected={unexpected[:1]}"
        )

    output: list[dict[str, str]] = []
    for identity, candidate in sorted(cand.items()):
        sim = sims[identity]
        has_label = parse_bool(candidate["LabelExists"], f"{identity[0]} LabelExists")
        status = sim["Status"].strip()
        if not status:
            raise AuditError(f"{identity[0]} has an empty Status")
        exact_raw = sim["ExactSHA256"].strip()
        mae_raw = sim["PixelMAE"].strip()
        if status == "Compared":
            exact = parse_bool(exact_raw, f"{identity[0]} ExactSHA256")
            try:
                mae = float(mae_raw)
            except ValueError as exc:
                raise AuditError(f"{identity[0]} has invalid PixelMAE {mae_raw!r}") from exc
            if not math.isfinite(mae) or not (0 <= mae <= 255):
                raise AuditError(f"{identity[0]} has an out-of-range PixelMAE {mae_raw!r}")
            if exact and mae != 0:
                raise AuditError(
                    f"{identity[0]} has identical file hashes but nonzero PixelMAE {mae_raw!r}"
                )
            if exact:
                category, action = "exact_file_match", "review_training_split"
            elif mae <= screening_mae:
                category, action = "high_similarity_candidate", "verify_source_identity"
            else:
                category, action = "manual_review", "inspect_image_pair"
            exact_text, mae_text = str(exact), f"{mae:.4f}"
        else:
            if exact_raw or mae_raw:
                raise AuditError(f"{identity[0]} has measurements but Status is {status!r}")
            category, action = "not_compared", "resolve_comparison_error"
            exact_text, mae_text = "", ""

        output.append({
            "FigshareFile": identity[0],
            "COCOSplit": candidate["COCOSplit"],
            "COCOImageID": identity[1],
            "LabelExists": str(has_label),
            "ComparisonStatus": status,
            "ExactSHA256": exact_text,
            "PixelMAE": mae_text,
            "AuditCategory": category,
            "ReviewAction": action,
        })

    counts = Counter(row["AuditCategory"] for row in output)
    summary = {
        "candidate_images": len(output),
        "comparison_coverage": sum(row["ComparisonStatus"] == "Compared" for row in output),
        "categories": dict(sorted(counts.items())),
        "screening_mae_threshold": screening_mae,
        "source_split_counts": dict(sorted(Counter(row["COCOSplit"] for row in output).items())),
        "automatic_exclusions_applied": False,
        "notes": [
            "Similarity is only a screening measure, not a definitive same-image test.",
            "A train2014 filename alone does not prove membership in the exact model training split.",
            "No evaluation split or original annotation was modified.",
        ],
    }
    return output, summary


def write_reports(rows: list[dict[str, str]], summary: dict, output: Path, summary_path: Path) -> None:
    if output.resolve() == summary_path.resolve():
        raise AuditError("Output CSV and summary JSON must use different paths")
    for path in (output, summary_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True, help="coco_source_candidates.csv")
    parser.add_argument("--similarity", type=Path, required=True, help="coco_similarity_report.csv")
    parser.add_argument("--output", type=Path, default=Path("outputs/coco_overlap_audit.csv"))
    parser.add_argument("--summary", type=Path, default=Path("outputs/coco_overlap_summary.json"))
    parser.add_argument("--screening-mae", type=float, default=5.0)
    args = parser.parse_args()

    try:
        if args.output.resolve() in (args.candidates.resolve(), args.similarity.resolve()):
            raise AuditError("Output CSV must not overwrite an input file")
        if args.summary.resolve() in (args.candidates.resolve(), args.similarity.resolve()):
            raise AuditError("Summary JSON must not overwrite an input file")
        candidates = read_csv(args.candidates, CANDIDATE_FIELDS)
        similarity = read_csv(args.similarity, SIMILARITY_FIELDS)
        rows, summary = build_manifest(candidates, similarity, args.screening_mae)
        write_reports(rows, summary, args.output, args.summary)
    except (AuditError, OSError) as exc:
        parser.exit(2, f"Audit failed: {exc}\n")

    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output} and {args.summary}")


if __name__ == "__main__":
    main()
