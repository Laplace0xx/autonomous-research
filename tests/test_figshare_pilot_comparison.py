"""Synthetic tests for the isolated pilot comparison and its guardrails."""
from __future__ import annotations

import json
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.figshare_pilot_comparison import evaluation as ev
from experiments.figshare_pilot_comparison import compare_reports, run_yolov8n

PACKAGE = Path(ev.__file__).parent


def _manifest():
    return ev.load_manifest(PACKAGE / "pilot_manifest.csv")[1]


def _sample_rows():
    eligible = _manifest()
    samples = []
    for i, row in enumerate(eligible):
        c = ev.SUPPORTED[i % len(ev.SUPPORTED)]
        box = [0.1, 0.1, 0.9, 0.9]
        samples.append({"image_id": row["image_id"],
                        "ground_truth": [{"class_id": c, "box": box}],
                        "predictions": [{"class_id": c, "score": 0.9, "box": box}]})
    return samples


def test_frozen_manifest_is_48_with_44_eligible():
    rows, eligible = ev.load_manifest(PACKAGE / "pilot_manifest.csv")
    assert len(rows) == 48
    assert len(eligible) == 44
    assert len({x["image_id"] for x in eligible}) == 44


def test_matching_and_ap_synthetic_perfect():
    samples = _sample_rows()
    s = ev.summarize(samples, _manifest(), model="yolov8n.pt")
    for t in ("0.50", "0.75"):
        assert s["metrics"][t]["direct_four_macro_ap_101"] == 1
        assert s["metrics"][t]["grouped_two_wheeled_ap_101"] == 1
        assert s["metrics"][t]["confidence_0_25"]["micro"] == {"tp": 44, "fp": 0, "fn": 0}


def test_duplicate_image_is_rejected():
    samples = _sample_rows()
    samples[-1]["image_id"] = samples[0]["image_id"]
    with pytest.raises(ValueError, match="Duplicate image"):
        ev.validate_samples(samples, _manifest())


def test_other_model_class_is_rejected():
    samples = _sample_rows()
    samples[0]["predictions"][0]["class_id"] = 6
    with pytest.raises(ValueError, match="unsupported category"):
        ev.validate_samples(samples, _manifest())


def test_invalid_confidence_is_rejected():
    samples = _sample_rows()
    samples[0]["predictions"][0]["score"] = float("nan")
    with pytest.raises(ValueError, match="confidence"):
        ev.validate_samples(samples, _manifest())


def test_extra_image_is_rejected():
    samples = _sample_rows()
    samples[0]["image_id"] = "unknown"
    with pytest.raises(ValueError, match="unexpected image"):
        ev.validate_samples(samples, _manifest())


def test_held_image_cannot_be_scored():
    rows, _ = ev.load_manifest(PACKAGE / "pilot_manifest.csv")
    held = next(x for x in rows if x["split"] != "evaluation_eligible")
    samples = _sample_rows()
    samples[0]["image_id"] = held["image_id"]
    with pytest.raises(ValueError, match="unexpected image"):
        ev.validate_samples(samples, _manifest())


def test_report_comparison_is_zero_for_same_predictions():
    samples = _sample_rows()
    a = ev.summarize(samples, _manifest(), model="yolo11n.pt")
    b = ev.summarize(samples, _manifest(), model="yolov8n.pt")
    result = compare_reports.compare(a, b)
    for t in ("0.50", "0.75"):
        for metric in ("direct_four_macro_ap_101", "grouped_two_wheeled_ap_101", "exploratory_five_macro_ap_101"):
            assert result["metrics"][t][metric]["yolov8n_minus_yolo11n"] == 0


def test_comparison_rejects_wrong_images():
    samples = _sample_rows()
    a = ev.summarize(samples, _manifest(), model="yolo11n.pt")
    b = ev.summarize(samples, _manifest(), model="yolov8n.pt")
    b["eligible_image_ids_sha256"] = "different"
    with pytest.raises(ValueError, match="eligible_image_ids_sha256"):
        compare_reports.compare(a, b)


def test_unmapped_labels_are_not_scored_as_ground_truth():
    body = "6 0.5 0.5 0.5 0.5\n2 0.5 0.5 0.2 0.2\n"
    out = run_yolov8n._label_ground_truth(body.encode(), 2)
    assert len(out) == 1 and out[0]["class_id"] == 2


def test_all_44_images_through_fake_model(tmp_path, monkeypatch):
    rows, eligible = ev.load_manifest(PACKAGE / "pilot_manifest.csv")
    path = tmp_path / "synthetic_source.zip"
    with zipfile.ZipFile(path, "w") as z:
        for i, row in enumerate(rows):
            z.writestr(row["image_path"], b"synthetic file used with a fake detector")
            c = ev.SUPPORTED[i % len(ev.SUPPORTED)]
            z.writestr(row["label_path"], (f"{c} 0.5 0.5 0.4 0.4\n" * int(row["ground_truth_boxes"])))
    real_hash = ev.sha256_file(path)
    monkeypatch.setattr(run_yolov8n, "sha256_file", lambda p: ev.EXPECTED_PILOT_SHA256 if Path(p) == path else real_hash)

    class FakeBox:
        def __init__(self):
            self.cls = SimpleNamespace(item=lambda: 0)
            self.conf = SimpleNamespace(item=lambda: 0.88)
            self.xyxyn = [SimpleNamespace(tolist=lambda: [0.3, 0.3, 0.7, 0.7])]

    class FakeModel:
        names = {i: f"ignored{i}" for i in range(80)} | {
            0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

        def __init__(self, _: str):
            pass

        def predict(self, **kwargs):
            assert kwargs["imgsz"] == 640 and kwargs["conf"] == 0.001
            assert kwargs["max_det"] == 300
            return [SimpleNamespace(boxes=[FakeBox()])]

    fake = types.ModuleType("ultralytics")
    fake.YOLO = FakeModel
    fake.__version__ = "mock-test-only"
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    out = tmp_path / "private_inference"
    result = run_yolov8n.run(path, "yolov8n.pt", out)
    assert result["model"] == "yolov8n.pt"
    assert result["image_count"] == 44
    assert len(json.loads((out / "mapped_evaluation_input.json").read_text())) == 44
    with pytest.raises(FileExistsError):
        run_yolov8n.run(path, "yolov8n.pt", out)


def test_real_yolo11n_summary_stays_consistent():
    s = json.loads((PACKAGE / "results/yolo11n_reference_summary.json").read_text())
    assert s["model"] == "yolo11n.pt"
    assert s["image_count"] == 44
    assert s["metrics"]["0.50"]["confidence_0_25"]["micro"] == {"tp": 37, "fp": 36, "fn": 7}
    assert abs(s["metrics"]["0.50"]["exploratory_five_macro_ap_101"] - 0.7574845537609872) < 1e-12
    assert abs(s["metrics"]["0.75"]["exploratory_five_macro_ap_101"] - 0.6768046392397704) < 1e-12
