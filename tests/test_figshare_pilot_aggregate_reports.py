"""Tests for aggregate report consistency and tampering checks."""
import copy
import json
from pathlib import Path

import pytest

from experiments.figshare_pilot_comparison.verify_aggregate_reports import HERE, verify


def reports():
    root=HERE/"results"
    return (
        json.loads((root/"yolo11n_reference_summary.json").read_text()),
        json.loads((root/"yolov8n_aggregate_report.json").read_text()),
        json.loads((root/"yolov8n_vs_yolo11n_comparison.json").read_text()),
    )


def test_supplied_reports_are_consistent():
    verify(*reports(), HERE/"pilot_manifest.csv")


def test_wrong_image_set_is_rejected():
    a,b,c=copy.deepcopy(reports());b["eligible_image_ids_sha256"]="0"*64
    with pytest.raises(ValueError,match="eligible IDs hash"):
        verify(a,b,c,HERE/"pilot_manifest.csv")


def test_changed_ap_without_updated_average_is_rejected():
    a,b,c=copy.deepcopy(reports());b["metrics"]["0.50"]["per_class_ap_101"]["1"]+=0.1
    with pytest.raises(ValueError,match="four-class macro"):
        verify(a,b,c,HERE/"pilot_manifest.csv")


def test_missing_checkpoint_checksum_is_rejected():
    a,b,c=copy.deepcopy(reports());b["checkpoint_sha256"]=None
    with pytest.raises(ValueError,match="checkpoint SHA-256"):
        verify(a,b,c,HERE/"pilot_manifest.csv")


def test_changed_comparison_delta_is_rejected():
    a,b,c=copy.deepcopy(reports());c["metrics"]["0.75"]["direct_four_macro_ap_101"]["yolov8n_minus_yolo11n"]+=0.01
    with pytest.raises(ValueError,match="comparison"):
        verify(a,b,c,HERE/"pilot_manifest.csv")


def test_inconsistent_ground_truth_count_is_rejected():
    a,b,c=copy.deepcopy(reports());b["metrics"]["0.50"]["confidence_0_25"]["per_class"]["2"]["fn"]+=1
    with pytest.raises(ValueError,match="GT count"):
        verify(a,b,c,HERE/"pilot_manifest.csv")


def test_completion_status_matches_reports():
    status=json.loads((HERE/"results/comparison_status.json").read_text())
    assert status["status"]=="exploratory_comparison_completed"
    assert status["yolov8n_inference_report_received"] is True
    assert status["yolov8n_per_image_predictions_independently_rescored"] is True
    assert status["yolov8n_ground_truth_verified_against_source_labels"] is True
    verify(*reports(),HERE/"pilot_manifest.csv")
