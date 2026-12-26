"""Synthetic checks spanning label conversion, detection conversion, and matching.

The class crosswalks in this file are examples, not Figshare evaluation policy.
"""

import json
import unittest
from pathlib import Path

from experiments.figshare_box_matching import match_one_class
from experiments.figshare_detection_adapter import (
    ground_truth_from_yolo_text,
    predictions_from_ultralytics_result,
)
from experiments.figshare_eval_primitives import (
    AnnotationValidationError,
    UnmappedCategoryError,
)


class _Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class _Boxes:
    def __init__(self, class_ids, confidences, boxes):
        self.cls = _Array(class_ids)
        self.conf = _Array(confidences)
        self.xyxy = _Array(boxes)


class _Result:
    def __init__(self, class_ids=(), confidences=(), boxes=(), shape=(100, 200)):
        self.orig_shape = shape
        self.boxes = _Boxes(list(class_ids), list(confidences), list(boxes))


class PipelineSmokeTests(unittest.TestCase):
    width = 200
    height = 100

    def _ground_truth(self, text, crosswalk):
        return ground_truth_from_yolo_text(
            text, image_width=self.width, image_height=self.height,
            crosswalk=crosswalk,
        )

    def _predictions(self, result):
        return predictions_from_ultralytics_result(
            result, image_width=self.width, image_height=self.height,
        )

    def test_prediction_fixture_roundtrip(self):
        """Reproduce one complete conversion/matching case without model weights."""
        fixture_path = Path(__file__).parent / "fixtures" / "figshare_prediction_example.json"
        example = json.loads(fixture_path.read_text(encoding="utf-8"))
        width, height = example["image_width"], example["image_height"]
        crosswalk = {int(key): value for key, value in example["example_crosswalk"].items()}

        gt = ground_truth_from_yolo_text(
            example["figshare_yolo_labels"],
            image_width=width,
            image_height=height,
            crosswalk=crosswalk,
        )
        boxes = example["ultralytics_boxes"]
        result = _Result(boxes["cls"], boxes["conf"], boxes["xyxy"], shape=(height, width))
        predictions = predictions_from_ultralytics_result(
            result, image_width=width, image_height=height,
        )
        matched = match_one_class(
            predictions, gt,
            class_id=example["match_class_id"],
            iou_threshold=example["iou_threshold"],
        )
        expected = example["expected"]
        self.assertEqual([m.prediction_index for m in matched.matches], expected["matched_prediction_indices"])
        self.assertEqual([m.ground_truth_index for m in matched.matches], expected["matched_ground_truth_indices"])
        self.assertEqual([m.iou for m in matched.matches], expected["matched_ious"])
        self.assertEqual(list(matched.unmatched_prediction_indices), expected["unmatched_prediction_indices"])
        self.assertEqual(list(matched.unmatched_ground_truth_indices), expected["unmatched_ground_truth_indices"])

    def test_exact_match_through_both_adapters(self):
        # Synthetic mapping. Not a dataset-approved class policy.
        gt = self._ground_truth("1 0.5 0.5 0.2 0.4", {1: 2})
        preds = self._predictions(
            _Result([2.0], [0.9], [[80, 30, 120, 70]])
        )
        match = match_one_class(preds, gt, class_id=2, iou_threshold=0.5)
        self.assertEqual([(m.prediction_index, m.ground_truth_index, m.iou)
                          for m in match.matches], [(0, 0, 1.0)])
        self.assertEqual(match.unmatched_prediction_indices, ())
        self.assertEqual(match.unmatched_ground_truth_indices, ())

    def test_duplicate_detections_keep_only_highest_confidence_match(self):
        gt = self._ground_truth("1 0.5 0.5 0.2 0.4", {1: 2})
        preds = self._predictions(_Result(
            [2.0, 2.0], [0.2, 0.9],
            [[80, 30, 120, 70], [80, 30, 120, 70]],
        ))
        match = match_one_class(preds, gt, class_id=2, iou_threshold=0.5)
        self.assertEqual([m.prediction_index for m in match.matches], [1])
        self.assertEqual(match.unmatched_prediction_indices, (0,))

    def test_two_classes_must_be_matched_separately(self):
        gt = self._ground_truth(
            "1 0.25 0.5 0.2 0.4\n2 0.75 0.5 0.2 0.4",
            {1: 2, 2: 0},
        )
        preds = self._predictions(_Result(
            [0.0, 2.0], [0.6, 0.8],
            [[130, 30, 170, 70], [30, 30, 70, 70]],
        ))
        with self.assertRaisesRegex(ValueError, "expected 2"):
            match_one_class(preds, gt, class_id=2, iou_threshold=0.5)
        for class_id in (0, 2):
            class_preds = tuple(p for p in preds if p.model_class_id == class_id)
            class_gt = tuple(g for g in gt if g.model_class_id == class_id)
            match = match_one_class(
                class_preds, class_gt, class_id=class_id, iou_threshold=0.5,
            )
            self.assertEqual(len(match.matches), 1)
            self.assertEqual(match.matches[0].iou, 1.0)

    def test_nonoverlapping_prediction_stays_unmatched(self):
        gt = self._ground_truth("1 0.5 0.5 0.2 0.4", {1: 2})
        preds = self._predictions(_Result([2.0], [0.9], [[0, 0, 20, 20]]))
        match = match_one_class(preds, gt, class_id=2, iou_threshold=0.5)
        self.assertEqual(match.matches, ())
        self.assertEqual(match.unmatched_prediction_indices, (0,))
        self.assertEqual(match.unmatched_ground_truth_indices, (0,))

    def test_empty_annotations_are_not_assumed_complete(self):
        # An empty file is parsable; this test makes no background/FP claim.
        gt = self._ground_truth("", {})
        preds = self._predictions(_Result([2.0], [0.9], [[80, 30, 120, 70]]))
        match = match_one_class(preds, gt, class_id=2, iou_threshold=0.5)
        self.assertEqual(match.matches, ())
        self.assertEqual(match.unmatched_prediction_indices, (0,))

    def test_unmapped_label_fails_before_matching(self):
        with self.assertRaises(UnmappedCategoryError):
            self._ground_truth(
                "1 0.5 0.5 0.2 0.4\n9 0.25 0.25 0.2 0.2",
                {1: 2},
            )

    def test_invalid_label_fails_before_matching(self):
        with self.assertRaises(AnnotationValidationError):
            self._ground_truth("1 0.99 0.5 0.2 0.4", {1: 2})

    def test_shape_mismatch_fails_before_matching(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self._predictions(_Result([2.0], [0.9], [[80, 30, 120, 70]], shape=(99, 200)))


if __name__ == "__main__":
    unittest.main()
