"""Convert single-image detections and Figshare labels to matching inputs.

No image selection, category ignore policy, or evaluation metrics are defined here.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from experiments.figshare_box_matching import GroundTruthBox, PredictedBox
from experiments.figshare_eval_primitives import (
    map_direct_annotations,
    parse_yolo_text,
    to_pixel_xyxy,
    xyxy_iou,
)


def _dimensions(width: int, height: int) -> None:
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive integers")


def _model_class_id(value: Any, *, position: int) -> int:
    # Ultralytics stores class IDs in floating-point tensors.
    if type(value) not in (int, float) or not isfinite(value) or value != int(value):
        raise ValueError(f"detection {position}: class ID must be a finite integer")
    class_id = int(value)
    if not 0 <= class_id < 80:
        raise ValueError(f"detection {position}: class ID must be in [0, 79]")
    return class_id


def _confidence(value: Any, *, position: int) -> float:
    if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"detection {position}: confidence must be in [0, 1]")
    return float(value)


def _pixel_box(value: Any, *, position: int) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"detection {position}: expected four XYXY coordinates")
    if any(type(v) not in (int, float) or not isfinite(v) for v in value):
        raise ValueError(f"detection {position}: coordinates must be finite numbers")
    box = tuple(float(v) for v in value)
    try:
        xyxy_iou(box, box)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"detection {position}: invalid XYXY geometry") from exc
    return box


def predictions_from_ultralytics_result(
    result: Any, *, image_width: int, image_height: int
) -> tuple[PredictedBox, ...]:
    """Adapt a single Ultralytics detection ``Results`` object.

    ``result.orig_shape`` must match the annotation image as (height, width).
    ``boxes.xyxy`` must be pixel coordinates in that original image space.
    This function does not apply a confidence cutoff or remap class IDs.
    The caller must establish that the model uses the intended COCO ID space.
    """
    _dimensions(image_width, image_height)
    if getattr(result, "orig_shape", None) != (image_height, image_width):
        raise ValueError("prediction image shape does not match the annotation image")
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        raise ValueError("expected detection Results.boxes, got None")
    try:
        class_ids = boxes.cls.tolist()
        confidences = boxes.conf.tolist()
        coordinates = boxes.xyxy.tolist()
    except (AttributeError, TypeError) as exc:
        raise ValueError("expected boxes.cls, boxes.conf, and boxes.xyxy arrays") from exc
    if not all(isinstance(x, list) for x in (class_ids, confidences, coordinates)):
        raise ValueError("detection arrays must be lists after tolist()")
    if not (len(class_ids) == len(confidences) == len(coordinates)):
        raise ValueError("detection arrays have inconsistent lengths")
    return tuple(
        PredictedBox(
            model_class_id=_model_class_id(class_id, position=i),
            confidence=_confidence(confidence, position=i),
            xyxy=_pixel_box(box, position=i),
        )
        for i, (class_id, confidence, box) in enumerate(
            zip(class_ids, confidences, coordinates, strict=True)
        )
    )


def ground_truth_from_yolo_text(
    text: str,
    *,
    image_width: int,
    image_height: int,
    crosswalk: Mapping[int, int],
    source: str = "<text>",
) -> tuple[GroundTruthBox, ...]:
    """Convert one Figshare YOLO label file with a caller-approved crosswalk.

    Unmapped categories raise; neither missing annotations nor ignored classes
    are inferred. The caller must verify image-label identity and completeness.
    """
    _dimensions(image_width, image_height)
    annotations = parse_yolo_text(text, source=source)
    mapped = map_direct_annotations(annotations, crosswalk)
    boxes = []
    for class_id, annotation in mapped:
        box = to_pixel_xyxy(annotation, image_width, image_height)
        # The matcher also validates geometry. Validate here to fail early.
        xyxy_iou(box, box)
        boxes.append(GroundTruthBox(model_class_id=class_id, xyxy=box))
    return tuple(boxes)
