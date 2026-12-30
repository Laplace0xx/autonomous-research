"""Single-image, single-class box association for evaluator development.

This is a geometric matching primitive, NOT a dataset scorer. Its caller must
explicitly supply one model class at a time. Mixed/unmapped Figshare classes,
annotation completeness, image eligibility, and ignore-region policy must be
resolved separately before using any matches for evaluation metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

from experiments.figshare_eval_primitives import xyxy_iou

XYXY = tuple[float, float, float, float]


@dataclass(frozen=True)
class PredictedBox:
    model_class_id: int
    xyxy: XYXY
    confidence: float


@dataclass(frozen=True)
class GroundTruthBox:
    model_class_id: int
    xyxy: XYXY


@dataclass(frozen=True)
class MatchedPair:
    prediction_index: int
    ground_truth_index: int
    iou: float


@dataclass(frozen=True)
class BoxMatchResult:
    matches: tuple[MatchedPair, ...]
    unmatched_prediction_indices: tuple[int, ...]
    unmatched_ground_truth_indices: tuple[int, ...]


def _check_class_id(value: int, *, name: str) -> None:
    if type(value) is not int or value < 0 or value >= 80:
        raise ValueError(f"{name} must be an integer model class ID in [0, 79]")


def _check_box(box: XYXY, *, name: str) -> None:
    try:
        xyxy_iou(box, box)  # Reuse the existing geometry validation.
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} has invalid XYXY geometry") from exc


def match_one_class(
    predictions: Sequence[PredictedBox],
    ground_truth: Sequence[GroundTruthBox],
    *,
    class_id: int,
    iou_threshold: float,
) -> BoxMatchResult:
    """Greedily associate boxes by confidence, then highest available IoU.

    Predictions are sorted by descending confidence; equal confidence values
    preserve input order. Each ground-truth box can match at most one prediction.
    An IoU equal to the threshold qualifies. IoU ties select the lower original
    ground-truth index. Returned indices refer to original input sequences.

    Inputs must already be restricted to exactly one explicitly selected model
    class: other classes raise rather than being silently discarded. The result
    contains only box associations, not AP or benchmark TP/FP/FN labels.
    """
    _check_class_id(class_id, name="class_id")
    if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (float, int)):
        raise ValueError("iou_threshold must be a number in (0, 1]")
    if not isfinite(iou_threshold) or not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be a number in (0, 1]")

    for i, pred in enumerate(predictions):
        if not isinstance(pred, PredictedBox):
            raise TypeError(f"prediction {i} must be a PredictedBox")
        _check_class_id(pred.model_class_id, name=f"prediction {i} class ID")
        if pred.model_class_id != class_id:
            raise ValueError(f"prediction {i} has class {pred.model_class_id}; expected {class_id}")
        if isinstance(pred.confidence, bool) or not isinstance(pred.confidence, (int, float)):
            raise ValueError(f"prediction {i} has invalid confidence")
        if not isfinite(pred.confidence) or not 0.0 <= pred.confidence <= 1.0:
            raise ValueError(f"prediction {i} has invalid confidence")
        _check_box(pred.xyxy, name=f"prediction {i}")

    for i, gt in enumerate(ground_truth):
        if not isinstance(gt, GroundTruthBox):
            raise TypeError(f"ground truth {i} must be a GroundTruthBox")
        _check_class_id(gt.model_class_id, name=f"ground truth {i} class ID")
        if gt.model_class_id != class_id:
            raise ValueError(f"ground truth {i} has class {gt.model_class_id}; expected {class_id}")
        _check_box(gt.xyxy, name=f"ground truth {i}")

    candidates = sorted(
        enumerate(predictions), key=lambda item: (-item[1].confidence, item[0])
    )
    remaining_ground_truth = set(range(len(ground_truth)))
    matches = []
    unmatched_predictions = []

    for prediction_index, prediction in candidates:
        best_ground_truth_index = None
        best_iou = -1.0
        for ground_truth_index in sorted(remaining_ground_truth):
            iou = xyxy_iou(prediction.xyxy, ground_truth[ground_truth_index].xyxy)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_ground_truth_index = ground_truth_index
        if best_ground_truth_index is None:
            unmatched_predictions.append(prediction_index)
        else:
            remaining_ground_truth.remove(best_ground_truth_index)
            matches.append(MatchedPair(prediction_index, best_ground_truth_index, best_iou))

    return BoxMatchResult(
        matches=tuple(matches),
        unmatched_prediction_indices=tuple(unmatched_predictions),
        unmatched_ground_truth_indices=tuple(sorted(remaining_ground_truth)),
    )
