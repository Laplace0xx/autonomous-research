"""Tests for the COCO overlap manifest generator."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.figshare_coco_overlap_audit import (
    AuditError, build_manifest, parse_bool, read_csv, write_reports,
    CANDIDATE_FIELDS, SIMILARITY_FIELDS,
)


def candidate(name: str = "dataset/images/p-COCO_train2014_000000009018.jpg", **changes):
    row = {"FigshareFile": name, "COCOSplit": "train2014", "COCOImageID": "000000009018", "LabelExists": "True"}
    row.update(changes)
    return row


def similar(name: str = "dataset/images/p-COCO_train2014_000000009018.jpg", **changes):
    row = {"FigshareFile": name, "COCOImageID": "000000009018", "Status": "Compared", "ExactSHA256": "False", "PixelMAE": "2.03"}
    row.update(changes)
    return row


class AuditTests(unittest.TestCase):
    def test_windows_similarity_paths_match_archive_paths(self):
        windows_name = r"dataset\images\p-COCO_train2014_000000009018.jpg"
        rows, summary = build_manifest([candidate()], [similar(name=windows_name)])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["AuditCategory"], "high_similarity_candidate")
        self.assertEqual(rows[0]["FigshareFile"], candidate()["FigshareFile"])
        self.assertEqual(summary["comparison_coverage"], 1)

    def test_windows_candidate_path_matches_forward_similarity_path(self):
        windows_name = r"dataset\images\p-COCO_train2014_000000009018.jpg"
        rows, summary = build_manifest([candidate(name=windows_name)], [similar()])
        self.assertEqual(rows[0]["FigshareFile"], similar()["FigshareFile"])
        self.assertEqual(summary["candidate_images"], 1)

    def test_optional_relative_prefix_matches(self):
        rows, _ = build_manifest(
            [candidate(name="./dataset/images/p-COCO_train2014_000000009018.jpg")],
            [similar(name=r"dataset\images\p-COCO_train2014_000000009018.jpg")],
        )
        self.assertEqual(rows[0]["FigshareFile"], similar()["FigshareFile"])

    def test_equivalent_separator_paths_are_duplicate_records(self):
        with self.assertRaisesRegex(AuditError, "duplicate entry"):
            build_manifest(
                [candidate(), candidate(name=r"dataset\images\p-COCO_train2014_000000009018.jpg")],
                [similar()],
            )

    def test_85_windows_similarity_rows_cli_integration(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            candidate_rows, similarity_rows = [], []
            for i in range(85):
                image_id = f"{i + 1:012d}"
                stem = f"{i:08x}-COCO_train2014_{image_id}.jpg"
                posix_name = f"dataset/images/{stem}"
                windows_name = f"dataset\\images\\{stem}"
                candidate_rows.append(candidate(name=posix_name, COCOImageID=image_id))
                similarity_rows.append(similar(
                    name=windows_name, COCOImageID=image_id,
                    ExactSHA256="False", PixelMAE="2.03",
                ))

            cpath, spath = base / "candidates.csv", base / "similarity.csv"
            for path, columns, rows in (
                (cpath, CANDIDATE_FIELDS, candidate_rows),
                (spath, SIMILARITY_FIELDS, similarity_rows),
            ):
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=columns)
                    writer.writeheader()
                    writer.writerows(rows)

            summary_path = base / "summary.json"
            process = subprocess.run(
                [sys.executable, "-m", "experiments.figshare_coco_overlap_audit",
                 "--candidates", str(cpath), "--similarity", str(spath),
                 "--output", str(base / "manifest.csv"),
                 "--summary", str(summary_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(summary_path.read_text(encoding="utf8"))
            self.assertEqual(report["candidate_images"], 85)
            self.assertEqual(report["comparison_coverage"], 85)
            self.assertEqual(report["categories"], {"high_similarity_candidate": 85})

    def test_high_similarity_not_automatic_exclusion(self):
        rows, summary = build_manifest([candidate()], [similar()])
        self.assertEqual(rows[0]["AuditCategory"], "high_similarity_candidate")
        self.assertEqual(rows[0]["ReviewAction"], "verify_source_identity")
        self.assertFalse(summary["automatic_exclusions_applied"])
        self.assertEqual(summary["source_split_counts"], {"train2014": 1})

    def test_exact_match(self):
        rows, _ = build_manifest([candidate()], [similar(ExactSHA256="True", PixelMAE="0")])
        self.assertEqual(rows[0]["AuditCategory"], "exact_file_match")

    def test_higher_mae_needs_review(self):
        rows, _ = build_manifest([candidate()], [similar(PixelMAE="14.2")])
        self.assertEqual(rows[0]["AuditCategory"], "manual_review")

    def test_not_compared(self):
        rows, summary = build_manifest([candidate()], [similar(Status="ReferenceMissing", ExactSHA256="", PixelMAE="")])
        self.assertEqual(rows[0]["AuditCategory"], "not_compared")
        self.assertEqual(summary["comparison_coverage"], 0)

    def test_uncompared_with_measurement_rejected(self):
        with self.assertRaises(AuditError):
            build_manifest([candidate()], [similar(Status="ReferenceMissing")])

    def test_duplicate_candidate_rejected(self):
        with self.assertRaises(AuditError):
            build_manifest([candidate(), candidate()], [similar()])

    def test_missing_similarity_rejected(self):
        with self.assertRaises(AuditError):
            build_manifest([candidate()], [])

    def test_extra_similarity_rejected(self):
        with self.assertRaises(AuditError):
            build_manifest([candidate()], [similar(), similar(name="different.jpg")])

    def test_invalid_id_rejected(self):
        with self.assertRaises(AuditError):
            build_manifest([candidate(COCOImageID="9018")], [similar(COCOImageID="9018")])

    def test_invalid_mae_rejected(self):
        for mae in ("nan", "inf", "-1", "256", "n/a"):
            with self.subTest(mae=mae), self.assertRaises(AuditError):
                build_manifest([candidate()], [similar(PixelMAE=mae)])

    def test_invalid_bool_rejected(self):
        with self.assertRaises(AuditError):
            parse_bool("maybe", "test")

    def test_threshold_boundary(self):
        rows, _ = build_manifest([candidate()], [similar(PixelMAE="5")])
        self.assertEqual(rows[0]["AuditCategory"], "high_similarity_candidate")
        rows, _ = build_manifest([candidate()], [similar(PixelMAE="5.0001")])
        self.assertEqual(rows[0]["AuditCategory"], "manual_review")

    def test_invalid_threshold(self):
        for threshold in (-1, float("nan"), float("inf"), 256):
            with self.subTest(threshold=threshold), self.assertRaises(AuditError):
                build_manifest([candidate()], [similar()], threshold)

    def test_candidate_id_must_match_filename(self):
        with self.assertRaisesRegex(AuditError, "COCOImageID.*does not match"):
            build_manifest(
                [candidate(COCOImageID="000000009019")],
                [similar(COCOImageID="000000009019")],
            )

    def test_candidate_split_must_match_filename(self):
        with self.assertRaisesRegex(AuditError, "COCOSplit.*does not match"):
            build_manifest([candidate(COCOSplit="val2014")], [similar()])

    def test_candidate_missing_coco_source_rejected(self):
        with self.assertRaisesRegex(AuditError, "supported COCO source name"):
            build_manifest(
                [candidate(name="dataset/images/random.jpg")],
                [similar(name="dataset/images/random.jpg")],
            )

    def test_exact_file_hash_requires_zero_pixel_difference(self):
        with self.assertRaisesRegex(AuditError, "identical file hashes but nonzero"):
            build_manifest([candidate()], [similar(ExactSHA256="True", PixelMAE="1.0")])

    def test_valid_val_source_name_supported(self):
        name = "dataset/images/p-COCO_val2014_000000009018.jpg"
        rows, summary = build_manifest(
            [candidate(name=name, COCOSplit="val2014")], [similar(name=name)]
        )
        self.assertEqual(rows[0]["COCOSplit"], "val2014")
        self.assertEqual(summary["source_split_counts"], {"val2014": 1})

    def test_csv_and_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows, summary = build_manifest([candidate()], [similar()])
            out, report = root / "outputs" / "manifest.csv", root / "outputs" / "report.json"
            write_reports(rows, summary, out, report)
            with out.open(newline="", encoding="utf-8") as file:
                read_back = list(csv.DictReader(file))
            self.assertEqual(read_back[0]["AuditCategory"], "high_similarity_candidate")
            self.assertEqual(json.loads(report.read_text())["candidate_images"], 1)

    def test_csv_bom_and_field_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "input.csv"
            p.write_text("\ufeffFigshareFile,COCOSplit,COCOImageID,LabelExists\nimage,train2014,000000009018,True\n", encoding="utf-8")
            self.assertEqual(len(read_csv(p, CANDIDATE_FIELDS)), 1)
            with self.assertRaises(AuditError):
                read_csv(p, SIMILARITY_FIELDS)

    def test_cli_integration(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            paths = [base / "c.csv", base / "s.csv"]
            for path, fieldnames, row in [(paths[0], CANDIDATE_FIELDS, candidate()), (paths[1], SIMILARITY_FIELDS, similar())]:
                with path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerow(row)
            command = [sys.executable, "-m", "experiments.figshare_coco_overlap_audit", "--candidates", str(paths[0]), "--similarity", str(paths[1]), "--output", str(base / "o.csv"), "--summary", str(base / "o.json")]
            process = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn('"candidate_images": 1', process.stdout)


if __name__ == "__main__":
    unittest.main()
