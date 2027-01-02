#!/usr/bin/env python3
r"""Generate Figshare v1 and COCO-2014 image comparison reports.

Find COCO-named images in Figshare, compare them with COCO references, and write
the two CSV inputs expected by the overlap audit. Bilinear RGB resizing at
256 x 256 reproduces the recorded original scores closely; bicubic remains
available as an explicitly selected alternative.

Source images and labels are not modified. COCO references are cached
separately by download source. Requires Pillow.

PowerShell example:

    py -m pip install pillow
    py figshare_coco_pair_comparison.py `
      --dataset-root .\dataset `
      --coco-cache .\coco_references `
      --output-dir .\outputs\coco_reproduction `
      --coco-source coco-s3 `
      --resample bilinear `
      --download-coco
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import os
import re
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

COCO_FILENAME = re.compile(
    r"COCO_(train2014|val2014)_([0-9]{12})\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CANDIDATE_COLUMNS = ("FigshareFile", "COCOSplit", "COCOImageID", "LabelExists")
SIMILARITY_COLUMNS = ("FigshareFile", "COCOImageID", "Status", "ExactSHA256", "PixelMAE")
COCO_ORIGIN = "https://images.cocodataset.org"
# HTTPS path-style access to the same public COCO image bucket on Amazon S3.
# This uses a TLS hostname covered by the S3 server certificate.
COCO_S3_ORIGIN = "https://s3.amazonaws.com/images.cocodataset.org"
COCO_SOURCES = ("official", "coco-s3")
RESAMPLING = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
}
RESIZE = (256, 256)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_candidates(dataset: Path, split: str) -> list[tuple[Path, dict[str, str]]]:
    images_dir = dataset / "images"
    labels_dir = dataset / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise ValueError("Dataset must contain images/ and labels/ directories")

    found = []
    for image in sorted(images_dir.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        match = COCO_FILENAME.search(image.name)
        if match is None or match.group(1).lower() != split:
            continue

        relative = image.relative_to(images_dir)
        relative_name = (Path("dataset") / "images" / relative).as_posix()
        # Figshare v1 has corresponding labels with the same stem.
        label_exists = (labels_dir / relative.with_suffix(".txt")).is_file()
        candidate = {
            "FigshareFile": relative_name,
            "COCOSplit": match.group(1).lower(),
            "COCOImageID": match.group(2),
            "LabelExists": str(label_exists),
        }
        found.append((image, candidate))
    if not found:
        raise ValueError(f"No {split} filename candidates found under {images_dir}")
    return found


def reference_name(split: str, image_id: str) -> str:
    return f"COCO_{split}_{image_id}.jpg"


def reference_url(split: str, image_id: str, source: str = "official") -> str:
    if source == "official":
        return f"{COCO_ORIGIN}/{split}/{reference_name(split, image_id)}"
    if source == "coco-s3":
        return f"{COCO_S3_ORIGIN}/{split}/{reference_name(split, image_id)}"
    raise ValueError(f"Unsupported COCO reference source/split: {source} / {split}")


def fetch_reference(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        return
    request = urllib.request.Request(
        url, headers={"User-Agent": "figshare-coco-reproduction/1.0"}
    )
    temp_path = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(request, timeout=35) as response:
            content = response.read(25 * 1024 * 1024 + 1)
        if len(content) > 25 * 1024 * 1024:
            raise ValueError(f"COCO reference exceeds 25 MiB: {url}")
        with Image.open(io.BytesIO(content)) as test_image:
            test_image.verify()
        temp_path.write_bytes(content)
        temp_path.replace(destination)
    finally:
        temp_path.unlink(missing_ok=True)


def pixel_mae(first: Path, second: Path, resample: str = "bilinear") -> float:
    method = RESAMPLING[resample]
    with Image.open(first) as src, Image.open(second) as ref:
        a = src.convert("RGB").resize(RESIZE, resample=method)
        b = ref.convert("RGB").resize(RESIZE, resample=method)
        difference = ImageChops.difference(a, b)
        return sum(ImageStat.Stat(difference).mean) / 3.0


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace each CSV only after it has been written successfully.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8",
            dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run(dataset: Path, coco_cache: Path, output: Path, split: str,
        download_coco: bool, allow_missing: bool,
        source: str = "official", resample: str = "bilinear") -> tuple[int, int]:
    # Validate choices before accessing any files or downloading references.
    if resample not in RESAMPLING:
        raise ValueError(f"Unsupported RGB resize method: {resample}")
    reference_url(split, "000000000001", source)
    candidates = find_candidates(dataset, split)
    source_rows: list[dict[str, str]] = []
    comparison_rows: list[dict[str, str]] = []
    missing: list[str] = []
    for figshare_image, candidate in candidates:
        source_rows.append(candidate)
        image_id = candidate["COCOImageID"]
        # Keep references from different hosts separate for provenance.
        coco_image = coco_cache / source / split / reference_name(split, image_id)
        if download_coco and not coco_image.is_file():
            try:
                fetch_reference(reference_url(split, image_id, source), coco_image)
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, ssl.SSLCertVerificationError):
                    raise ValueError(
                        f"TLS certificate verification failed for {reference_url(split, image_id, source)}. "
                        "Do not disable certificate checking. "
                        "Try --coco-source coco-s3 to use the public COCO S3 bucket."
                    ) from exc
                if not allow_missing:
                    raise ValueError(
                        f"COCO download failed for {image_id} from {source}: {exc}"
                    ) from exc
                missing.append(f"{image_id}: download failed: {exc}")
            except (OSError, ValueError) as exc:
                if not allow_missing:
                    raise ValueError(
                        f"COCO download failed for {image_id} from {source}: {exc}"
                    ) from exc
                missing.append(f"{image_id}: download failed: {exc}")
        sim = {
            "FigshareFile": candidate["FigshareFile"],
            "COCOImageID": image_id,
            "Status": "ReferenceMissing",
            "ExactSHA256": "",
            "PixelMAE": "",
        }
        if coco_image.is_file():
            try:
                sim["ExactSHA256"] = str(sha256(figshare_image) == sha256(coco_image))
                sim["PixelMAE"] = f"{pixel_mae(figshare_image, coco_image, resample):.4f}"
                sim["Status"] = "Compared"
            except (OSError, ValueError) as exc:
                sim["Status"] = "ComparisonError"
                sim["ExactSHA256"] = ""
                sim["PixelMAE"] = ""
                if not allow_missing:
                    raise ValueError(f"COCO comparison failed for {image_id}: {exc}") from exc
                missing.append(f"{image_id}: comparison failed: {exc}")
        elif not any(item.startswith(image_id + ":") for item in missing):
            missing.append(f"{image_id}: reference missing")
        comparison_rows.append(sim)

    compared = sum(row["Status"] == "Compared" for row in comparison_rows)
    close = sum(
        row["Status"] == "Compared" and float(row["PixelMAE"]) < 5.0
        for row in comparison_rows
    )
    print(f"Candidate images: {len(candidates)}")
    print(f"Compared: {compared}; pixel MAE < 5: {close}; not compared: {len(candidates) - compared}")
    print(f"COCO source: {source}; URL pattern: {reference_url(split, '<12-digit-ID>', source)}")
    print(f"Method: SHA-256 on raw file bytes; RGB 256x256 {resample} resize;")
    print("        mean absolute per-channel difference in 0..255 intensity units.")
    if missing:
        print("Incomplete comparisons:", file=sys.stderr)
        for item in missing[:10]:
            print("  " + item, file=sys.stderr)
        if len(missing) > 10:
            print(f"  ...and {len(missing) - 10} more", file=sys.stderr)
    if missing and not allow_missing:
        print("ERROR: comparison incomplete; existing CSV reports were left unchanged.", file=sys.stderr)
        return 2, compared

    # PR #3 expects these exact fields. Only save a partial report when
    # --allow-missing was explicitly requested.
    write_csv(output / "coco_source_candidates.csv", CANDIDATE_COLUMNS, source_rows)
    write_csv(output / "coco_similarity_report.csv", SIMILARITY_COLUMNS, comparison_rows)
    print(f"CSV directory: {output}")
    return 0, compared


def normalize_path(value: str) -> str:
    value = value.replace("\\", "/")
    while value.startswith("./"):
        value = value[2:]
    return value


def read_indexed_csv(path: Path, required: tuple[str, ...]) -> dict[tuple[str, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(required).issubset(reader.fieldnames):
            raise ValueError(f"Missing expected CSV columns: {path}")
        indexed = {}
        for row in reader:
            if row.get("FigshareFile") is None or row.get("COCOImageID") is None:
                raise ValueError(f"Malformed CSV row: {path}")
            key = (normalize_path(row["FigshareFile"]), row["COCOImageID"])
            if key in indexed:
                raise ValueError(f"Duplicate image record in {path}: {key}")
            indexed[key] = row
        return indexed


def compare_previous(previous: Path, generated: Path, tolerance: float = 0.01) -> bool:
    """Check image coverage, status, hashes and pixel MAE against a prior CSV."""
    old = read_indexed_csv(previous, SIMILARITY_COLUMNS)
    new = read_indexed_csv(generated, SIMILARITY_COLUMNS)
    coverage_matches = old.keys() == new.keys()
    mismatches: list[str] = []
    for key in sorted(old.keys() & new.keys()):
        a, b = old[key], new[key]
        if a["Status"] != b["Status"] or a["ExactSHA256"] != b["ExactSHA256"]:
            mismatches.append(f"{key[1]}: status/hash flag differs")
            continue
        if a["Status"] == "Compared":
            try:
                delta = abs(float(a["PixelMAE"]) - float(b["PixelMAE"]))
            except ValueError:
                mismatches.append(f"{key[1]}: unparsable PixelMAE")
                continue
            if not math.isfinite(delta) or delta > tolerance:
                mismatches.append(f"{key[1]}: PixelMAE difference {delta:.5f}")
    print(f"Previous comparison row count: {len(old)}")
    print(f"Generated comparison row count: {len(new)}")
    print(f"Same image-ID/path keys: {coverage_matches}")
    print(f"Rows different beyond {tolerance} MAE units: {len(mismatches)}")
    for item in mismatches[:5]:
        print("  " + item)
    if not coverage_matches:
        print(f"Only in previous: {len(old.keys() - new.keys())}; "
              f"only in new: {len(new.keys() - old.keys())}")
    return coverage_matches and not mismatches


def compare_candidate_rows(previous: Path, generated: Path) -> bool:
    old = read_indexed_csv(previous, CANDIDATE_COLUMNS)
    new = read_indexed_csv(generated, CANDIDATE_COLUMNS)
    same_keys = old.keys() == new.keys()
    differences = [key for key in old.keys() & new.keys()
                   if (old[key]["COCOSplit"].strip().lower(), old[key]["LabelExists"].strip().lower())
                   != (new[key]["COCOSplit"].strip().lower(), new[key]["LabelExists"].strip().lower())]
    print(f"Previous candidates: {len(old)}; generated candidates: {len(new)}")
    print(f"Candidate records agree: {same_keys and not differences}")
    return same_keys and not differences


def self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dataset = root / "dataset"
        images, labels = dataset / "images", dataset / "labels"
        coco = root / "coco"
        images.mkdir(parents=True)
        labels.mkdir()
        reference_dir = coco / "official" / "train2014"
        reference_dir.mkdir(parents=True)

        for image_id, rgb in (("000000000009", (80, 50, 40)),
                              ("000000000010", (20, 90, 120))):
            src_name = f"sample-COCO_train2014_{image_id}.jpg"
            Image.new("RGB", (34, 22), rgb).save(images / src_name, quality=80)
            Image.new("RGB", (40, 29), rgb).save(
                reference_dir / reference_name("train2014", image_id), quality=95
            )
            (labels / f"{Path(src_name).stem}.txt").write_text(
                "1 0.5 0.5 0.1 0.1\n", encoding="utf-8"
            )
        output = root / "reports"
        code, compared = run(dataset, coco, output, "train2014", False, False)
        assert code == 0 and compared == 2
        with (output / "coco_source_candidates.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
            assert len(rows) == 2 and all(row["LabelExists"] == "True" for row in rows)
        with (output / "coco_similarity_report.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
            assert len(rows) == 2
            assert all(row["Status"] == "Compared" for row in rows)
            assert all(row["ExactSHA256"] == "False" for row in rows)
            assert all(float(row["PixelMAE"]) < 5.0 for row in rows)
        previous = root / "previous_similarity.csv"
        with (output / "coco_similarity_report.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        with previous.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=SIMILARITY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        assert compare_previous(previous, output / "coco_similarity_report.csv")
        rows[0]["PixelMAE"] = "nan"
        with previous.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=SIMILARITY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        assert not compare_previous(previous, output / "coco_similarity_report.csv")
        assert compare_candidate_rows(output / "coco_source_candidates.csv",
                                      output / "coco_source_candidates.csv")
        # Missing references must fail without overwriting completed reports.
        archived = (output / "coco_similarity_report.csv").read_bytes()
        (reference_dir / reference_name("train2014", "000000000009")).unlink()
        failed, count = run(dataset, coco, output, "train2014", False, False)
        assert failed == 2 and count == 1
        assert (output / "coco_similarity_report.csv").read_bytes() == archived
        assert reference_url("train2014", "000000000009", "coco-s3") == (
            COCO_S3_ORIGIN + "/train2014/COCO_train2014_000000000009.jpg"
        )
        assert reference_url("val2014", "000000000009", "coco-s3") == (
            COCO_S3_ORIGIN + "/val2014/COCO_val2014_000000000009.jpg"
        )
        print("Self-test passed (synthetic images, no network access).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, help="Figshare dataset directory containing images/ and labels/")
    parser.add_argument("--coco-cache", type=Path,
                        help="Reference-image cache; files are stored under SOURCE/SPLIT/")
    parser.add_argument("--output-dir", type=Path, help="Directory for the two generated CSVs")
    parser.add_argument("--split", choices=("train2014", "val2014"), default="train2014")
    parser.add_argument("--download-coco", action="store_true",
                        help="Download named COCO reference images over HTTPS")
    parser.add_argument("--coco-source", choices=COCO_SOURCES, default="official",
                        help="Reference host: COCO custom domain (default) or public S3 HTTPS path")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Allow incomplete comparisons (statuses identify missing references)")
    parser.add_argument("--resample", choices=tuple(RESAMPLING), default="bilinear",
                        help="RGB resize method (bilinear matches the published original score label)")
    parser.add_argument("--previous-similarity", type=Path,
                        help="Check generated similarity values against an earlier CSV")
    parser.add_argument("--previous-candidates", type=Path,
                        help="Check generated candidate rows against an earlier CSV")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.dataset_root or not args.coco_cache or not args.output_dir:
        parser.error("--dataset-root, --coco-cache and --output-dir are required")
    try:
        outputs = (args.output_dir / "coco_source_candidates.csv",
                   args.output_dir / "coco_similarity_report.csv")
        for previous in (args.previous_candidates, args.previous_similarity):
            if previous is not None and any(previous.resolve() == output.resolve() for output in outputs):
                raise ValueError("An output path would overwrite the CSV used for comparison")
        status, _ = run(
            args.dataset_root, args.coco_cache, args.output_dir,
            args.split, args.download_coco, args.allow_missing, args.coco_source, args.resample,
        )
        if status != 0:
            return status
        parity = True
        if args.previous_candidates:
            parity = compare_candidate_rows(args.previous_candidates, outputs[0]) and parity
        if args.previous_similarity:
            parity = compare_previous(args.previous_similarity, outputs[1]) and parity
        if not parity:
            print("Earlier CSV values differ; generated reports are retained for review.", file=sys.stderr)
            return 3
        return 0
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Reproduction failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
