"""Synthetic tests for geometry association only; not AP evaluation."""

import unittest

from experiments.figshare_box_matching import (
    GroundTruthBox,
    PredictedBox,
    match_one_class,
)

C = 2
A = (0.0, 0.0, 10.0, 10.0)
B = (20.0, 20.0, 30.0, 30.0)


def p(box=A, score=0.9, class_id=C):
    return PredictedBox(class_id, box, score)


def g(box=A, class_id=C):
    return GroundTruthBox(class_id, box)


class MatchingTests(unittest.TestCase):
    def test_empty_inputs(self):
        r = match_one_class([], [], class_id=C, iou_threshold=0.5)
        self.assertEqual((r.matches, r.unmatched_prediction_indices, r.unmatched_ground_truth_indices), ((), (), ()))

    def test_only_predictions(self):
        r = match_one_class([p()], [], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.unmatched_prediction_indices, (0,))
        self.assertEqual(r.matches, ())

    def test_only_ground_truth(self):
        r = match_one_class([], [g()], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.unmatched_ground_truth_indices, (0,))

    def test_exact_match(self):
        r = match_one_class([p()], [g()], class_id=C, iou_threshold=0.5)
        self.assertEqual((r.matches[0].prediction_index, r.matches[0].ground_truth_index, r.matches[0].iou), (0, 0, 1.0))

    def test_below_iou_threshold_is_unmatched(self):
        r = match_one_class([p(A)], [g(B)], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.matches, ())
        self.assertEqual(r.unmatched_prediction_indices, (0,))
        self.assertEqual(r.unmatched_ground_truth_indices, (0,))

    def test_threshold_is_inclusive(self):
        r = match_one_class([p((0.0, 0.0, 5.0, 10.0))], [g(A)], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.matches[0].iou, 0.5)

    def test_one_ground_truth_is_matched_once_by_higher_confidence(self):
        r = match_one_class([p(A, 0.1), p(A, 0.9)], [g(A)], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.matches[0].prediction_index, 1)
        self.assertEqual(r.unmatched_prediction_indices, (0,))

    def test_prefers_highest_iou_among_available_gt(self):
        r = match_one_class([p(A)], [g((1.0, 0.0, 11.0, 10.0)), g(A)], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.matches[0].ground_truth_index, 1)
        self.assertEqual(r.unmatched_ground_truth_indices, (0,))

    def test_equal_confidence_preserves_prediction_order(self):
        r = match_one_class([p(A, 0.7), p(A, 0.7)], [g(A)], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.matches[0].prediction_index, 0)

    def test_iou_ties_select_first_gt(self):
        r = match_one_class([p(A)], [g(A), g(A)], class_id=C, iou_threshold=0.5)
        self.assertEqual(r.matches[0].ground_truth_index, 0)
        self.assertEqual(r.unmatched_ground_truth_indices, (1,))

    def test_indices_refer_to_original_inputs(self):
        r = match_one_class([p(B, 0.2), p(A, 0.9)], [g(A), g(B)], class_id=C, iou_threshold=0.5)
        self.assertEqual([(m.prediction_index, m.ground_truth_index) for m in r.matches], [(1, 0), (0, 1)])

    def test_mismatched_prediction_class_fails(self):
        with self.assertRaisesRegex(ValueError, "prediction 0 has class"):
            match_one_class([p(class_id=5)], [g()], class_id=C, iou_threshold=0.5)

    def test_mismatched_ground_truth_class_fails(self):
        with self.assertRaisesRegex(ValueError, "ground truth 0 has class"):
            match_one_class([p()], [g(class_id=5)], class_id=C, iou_threshold=0.5)

    def test_invalid_prediction_confidence_fails(self):
        for score in (-0.1, 1.01, float('nan'), float('inf'), True):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    match_one_class([p(score=score)], [g()], class_id=C, iou_threshold=0.5)

    def test_invalid_box_fails(self):
        with self.assertRaisesRegex(ValueError, "invalid XYXY"):
            match_one_class([p((0, 0, 0, 10))], [g()], class_id=C, iou_threshold=0.5)

    def test_invalid_gt_box_fails(self):
        with self.assertRaisesRegex(ValueError, "invalid XYXY"):
            match_one_class([p()], [g((0, 0, float('nan'), 10))], class_id=C, iou_threshold=0.5)

    def test_extremely_large_box_fails_cleanly(self):
        box = (0.0, 0.0, 1e200, 1e200)
        with self.assertRaisesRegex(ValueError, "invalid XYXY"):
            match_one_class([p(box)], [g(box)], class_id=C, iou_threshold=0.5)

    def test_extremely_small_box_fails_cleanly(self):
        box = (0.0, 0.0, 1e-200, 1e-200)
        with self.assertRaisesRegex(ValueError, "invalid XYXY"):
            match_one_class([p(box)], [g(box)], class_id=C, iou_threshold=0.5)

    def test_invalid_threshold_fails(self):
        for threshold in (0, -0.01, 1.01, float('nan'), True, None):
            with self.subTest(threshold=threshold):
                with self.assertRaises(ValueError):
                    match_one_class([p()], [g()], class_id=C, iou_threshold=threshold)

    def test_invalid_target_class_fails(self):
        for cls in (-1, 80, True):
            with self.subTest(cls=cls):
                with self.assertRaises(ValueError):
                    match_one_class([p()], [g()], class_id=cls, iou_threshold=0.5)

    def test_requires_explicitly_filtered_predictions(self):
        with self.assertRaises(ValueError):
            match_one_class([p(class_id=C), p(class_id=5)], [g()], class_id=C, iou_threshold=0.5)


if __name__ == '__main__':
    unittest.main()
