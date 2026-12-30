"""Synthetic regression tests only; does not compute dataset scores."""
import tempfile
import unittest
from pathlib import Path

from experiments.figshare_eval_primitives import (
    AnnotationValidationError,
    UnmappedCategoryError,
    map_direct_annotations,
    parse_yolo_text,
    read_yolo_file,
    to_pixel_xyxy,
    xyxy_iou,
)


class ParseLabelsTests(unittest.TestCase):
    def test_normalized_label(self):
        items = parse_yolo_text("1 0.50 0.50 0.20 0.40\n")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].figshare_id, 1)

    def test_multiple_classes_and_blank_lines(self):
        items = parse_yolo_text("\n1 0.50 0.50 0.20 0.40\n\n6 0.25 0.25 0.10 0.10\n")
        self.assertEqual([item.figshare_id for item in items], [1, 6])

    def test_empty_annotation_file_is_valid(self):
        self.assertEqual(parse_yolo_text("\n  \n"), [])

    def test_wrong_field_count_fails(self):
        with self.assertRaisesRegex(AnnotationValidationError, "5 fields"):
            parse_yolo_text("1 0.5 0.5 0.2")

    def test_nonfinite_fails(self):
        with self.assertRaisesRegex(AnnotationValidationError, "nonfinite"):
            parse_yolo_text("1 nan 0.5 0.2 0.2")

    def test_negative_class_fails(self):
        with self.assertRaisesRegex(AnnotationValidationError, "nonnegative"):
            parse_yolo_text("-1 0.5 0.5 0.2 0.2")

    def test_zero_width_fails(self):
        with self.assertRaisesRegex(AnnotationValidationError, "nonpositive"):
            parse_yolo_text("1 0.5 0.5 0 0.2")

    def test_outside_box_fails_without_clipping(self):
        with self.assertRaisesRegex(AnnotationValidationError, "extends outside"):
            parse_yolo_text("7 0.95 0.50 0.20 0.20")

    def test_full_width_or_height_rounding_is_valid(self):
        for text in (
            "6 0.5000000000000001 0.454963235294118 1.0000000000000002 0.6268382352941181",
            "5 0.6011029411764698 0.5000000000000001 0.7977941176470574 1.0000000000000002",
            "8 0.5000000000000001 0.38235294117647084 1.0000000000000002 0.3602941176470593",
        ):
            with self.subTest(text=text):
                self.assertEqual(len(parse_yolo_text(text)), 1)

    def test_materially_oversized_box_still_fails(self):
        with self.assertRaisesRegex(AnnotationValidationError, "nonpositive or oversized box"):
            parse_yolo_text("6 0.5 0.5 1.00001 0.2")

    def test_center_outside_fails(self):
        with self.assertRaisesRegex(AnnotationValidationError, "center outside"):
            parse_yolo_text("1 -0.1 0.5 0.2 0.2")

    def test_utf8_sig_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            label_path = Path(tmp) / "box.txt"
            label_path.write_text("\ufeff2 0.5 0.5 0.2 0.4", encoding="utf-8")
            self.assertEqual(read_yolo_file(label_path)[0].figshare_id, 2)


class GeometryTests(unittest.TestCase):
    def test_yolo_to_pixel_coords(self):
        box = parse_yolo_text("1 0.5 0.5 0.2 0.4")[0]
        self.assertEqual(to_pixel_xyxy(box, 100, 200), (40.0, 60.0, 60.0, 140.0))

    def test_bad_dimensions(self):
        box = parse_yolo_text("1 0.5 0.5 0.2 0.4")[0]
        with self.assertRaises(ValueError):
            to_pixel_xyxy(box, 0, 200)

    def test_boolean_image_dimension_fails(self):
        box = parse_yolo_text("1 0.5 0.5 0.2 0.4")[0]
        with self.assertRaisesRegex(ValueError, "positive integers"):
            to_pixel_xyxy(box, True, 200)

    def test_large_finite_identical_box_iou(self):
        box = (0.0, 0.0, 1e154, 1e154)
        self.assertEqual(xyxy_iou(box, box), 1.0)

    def test_identical_iou(self):
        self.assertEqual(xyxy_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_nonoverlapping_iou(self):
        self.assertEqual(xyxy_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_partial_iou(self):
        self.assertAlmostEqual(xyxy_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1 / 3)

    def test_zero_area_iou_fails(self):
        with self.assertRaises(ValueError):
            xyxy_iou((1, 1, 1, 3), (0, 0, 4, 4))

    def test_overflowed_iou_area_fails_cleanly(self):
        box = (0.0, 0.0, 1e200, 1e200)
        with self.assertRaisesRegex(ValueError, "area"):
            xyxy_iou(box, box)

    def test_underflowed_iou_area_fails_cleanly(self):
        box = (0.0, 0.0, 1e-200, 1e-200)
        with self.assertRaisesRegex(ValueError, "area"):
            xyxy_iou(box, box)


class ExplicitMappingTests(unittest.TestCase):
    DIRECT = {1: 2, 2: 0, 4: 5, 9: 7}  # local test fixture, not an approved benchmark

    def test_known_figshare_to_yolo_model_ids(self):
        items = parse_yolo_text("1 0.5 0.5 0.2 0.2\n2 0.2 0.2 0.1 0.1\n4 0.5 0.5 0.2 0.2\n9 0.5 0.5 0.2 0.2")
        self.assertEqual([model_id for model_id, _ in map_direct_annotations(items, self.DIRECT)], [2, 0, 5, 7])

    def test_minibus_is_not_silently_ignored(self):
        items = parse_yolo_text("1 0.5 0.5 0.2 0.2\n6 0.2 0.2 0.1 0.1")
        with self.assertRaisesRegex(UnmappedCategoryError, "class 6"):
            map_direct_annotations(items, self.DIRECT)

    def test_no_counterpart_is_not_silently_ignored(self):
        items = parse_yolo_text("7 0.5 0.5 0.2 0.2")
        with self.assertRaisesRegex(UnmappedCategoryError, "class 7"):
            map_direct_annotations(items, self.DIRECT)

    def test_grouped_mapping_is_not_assumed(self):
        items = parse_yolo_text("0 0.5 0.5 0.2 0.2")
        with self.assertRaises(UnmappedCategoryError):
            map_direct_annotations(items, self.DIRECT)

    def test_invalid_crosswalk_target_fails(self):
        items = parse_yolo_text("1 0.5 0.5 0.2 0.2")
        with self.assertRaises(ValueError):
            map_direct_annotations(items, {1: [2]})


if __name__ == "__main__":
    unittest.main()
