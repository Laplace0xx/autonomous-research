"""Synthetic tests of the Figshare detection input adapter."""

import unittest

from experiments.figshare_box_matching import match_one_class
from experiments.figshare_detection_adapter import (
    ground_truth_from_yolo_text,
    predictions_from_ultralytics_result,
)
from experiments.figshare_eval_primitives import AnnotationValidationError, UnmappedCategoryError


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class Boxes:
    def __init__(self, cls=None, conf=None, xyxy=None):
        self.cls = Array([] if cls is None else cls)
        self.conf = Array([] if conf is None else conf)
        self.xyxy = Array([] if xyxy is None else xyxy)


class Result:
    def __init__(self, boxes=None, orig_shape=(100, 200)):
        self.boxes = Boxes() if boxes is None else boxes
        self.orig_shape = orig_shape


class DetectionAdapterTests(unittest.TestCase):
    def test_empty_detections(self):
        self.assertEqual(
            predictions_from_ultralytics_result(
                Result(), image_width=200, image_height=100
            ),
            (),
        )

    def test_prediction_conversion_keeps_order_and_precision(self):
        result = Result(Boxes(cls=[2.0, 0.0], conf=[0.9, 0.1], xyxy=[[1,2,21,32], [5,6,15,16]]))
        items = predictions_from_ultralytics_result(result, image_width=200, image_height=100)
        self.assertEqual([p.model_class_id for p in items], [2,0])
        self.assertEqual(items[0].xyxy, (1.0, 2.0, 21.0, 32.0))
        self.assertEqual(items[1].confidence, 0.1)

    def test_rejects_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            predictions_from_ultralytics_result(Result(), image_width=100, image_height=200)

    def test_rejects_none_boxes(self):
        result = Result()
        result.boxes = None
        with self.assertRaisesRegex(ValueError, "Results.boxes"):
            predictions_from_ultralytics_result(result, image_width=200, image_height=100)

    def test_rejects_missing_box_fields(self):
        result = Result()
        result.boxes = object()
        with self.assertRaisesRegex(ValueError, "expected boxes"):
            predictions_from_ultralytics_result(result, image_width=200, image_height=100)

    def test_rejects_inconsistent_array_lengths(self):
        result = Result(Boxes(cls=[2.0], conf=[], xyxy=[[1,2,3,4]]))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            predictions_from_ultralytics_result(result, image_width=200, image_height=100)

    def test_rejects_invalid_class(self):
        for value in (-1., 80., 2.5, float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                result = Result(Boxes(cls=[value], conf=[0.7], xyxy=[[1,2,3,4]]))
                predictions_from_ultralytics_result(result, image_width=200, image_height=100)

    def test_rejects_invalid_confidence(self):
        for value in (-.1, 1.1, float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                result = Result(Boxes(cls=[2.], conf=[value], xyxy=[[1,2,3,4]]))
                predictions_from_ultralytics_result(result, image_width=200, image_height=100)

    def test_rejects_invalid_box(self):
        for value in ([1,2,3], [1,2,1,4], [1,2,float('inf'),4], ['1',2,3,4]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                result = Result(Boxes(cls=[2.], conf=[0.8], xyxy=[value]))
                predictions_from_ultralytics_result(result, image_width=200, image_height=100)

    def test_rejects_boolean_image_dimension(self):
        with self.assertRaisesRegex(ValueError, "positive integers"):
            predictions_from_ultralytics_result(Result(), image_width=True, image_height=100)

    def test_ground_truth_conversion(self):
        items = ground_truth_from_yolo_text(
            "1 0.5 0.5 0.2 0.4",
            image_width=200,
            image_height=100,
            crosswalk={1: 2},
        )
        self.assertEqual(items[0].model_class_id, 2)
        self.assertEqual(items[0].xyxy, (80.0, 30.0, 120.0, 70.0))

    def test_ground_truth_fails_on_unmapped_class(self):
        with self.assertRaises(UnmappedCategoryError):
            ground_truth_from_yolo_text(
                "6 0.5 0.5 0.2 0.4",
                image_width=200,
                image_height=100,
                crosswalk={1: 2},
            )

    def test_ground_truth_fails_on_bad_annotations(self):
        with self.assertRaises(AnnotationValidationError):
            ground_truth_from_yolo_text(
                "1 0.95 0.5 0.2 0.4",
                image_width=200,
                image_height=100,
                crosswalk={1: 2},
            )

    def test_empty_ground_truth_is_not_an_error(self):
        items = ground_truth_from_yolo_text('', image_width=200, image_height=100, crosswalk={})
        self.assertEqual(items, ())

    def test_rejects_ground_truth_bad_dimensions(self):
        with self.assertRaises(ValueError):
            ground_truth_from_yolo_text('', image_width=200, image_height=0, crosswalk={})

    def test_matches_with_existing_primitive(self):
        items = ground_truth_from_yolo_text(
            "1 0.5 0.5 0.2 0.4",
            image_width=200,
            image_height=100,
            crosswalk={1: 2},
        )
        result = Result(Boxes(cls=[2.0], conf=[0.9], xyxy=[[80, 30, 120, 70]]))
        preds = predictions_from_ultralytics_result(result, image_width=200, image_height=100)
        matched = match_one_class(preds, items, class_id=2, iou_threshold=0.5)
        self.assertEqual(len(matched.matches), 1)
        self.assertEqual(matched.matches[0].iou, 1.0)


if __name__ == '__main__':
    unittest.main()
