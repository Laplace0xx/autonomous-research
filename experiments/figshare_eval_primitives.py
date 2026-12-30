"""Small, policy-neutral helpers for a future Figshare detection evaluator.

Does not score predictions, select images, infer geography, or decide which
Figshare categories to ignore. All crosswalks must be passed explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class YoloAnnotation:
    figshare_id: int
    x_center: float
    y_center: float
    width: float
    height: float


class AnnotationValidationError(ValueError):
    """Raised when a YOLO label cannot be trusted for geometry conversion."""


class UnmappedCategoryError(ValueError):
    """Raised when a scoring conversion lacks an explicit category mapping."""


def parse_yolo_text(text: str, *, source: str = "<text>") -> list[YoloAnnotation]:
    """Parse strict normalized YOLO labels without clipping invalid boxes.

    Each nonblank line is: class_id x_center y_center width height.
    Boxes extending outside the image are rejected (not silently clipped).
    This validation does NOT establish that annotations are complete.
    """
    annotations: list[YoloAnnotation] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        loc = f"{source}:{number}"
        if len(fields) != 5:
            raise AnnotationValidationError(f"{loc}: expected exactly 5 fields")
        try:
            class_id = int(fields[0])
            values = tuple(float(field) for field in fields[1:])
        except ValueError as exc:
            raise AnnotationValidationError(f"{loc}: invalid class ID or coordinate") from exc
        if class_id < 0:
            raise AnnotationValidationError(f"{loc}: class ID must be nonnegative")
        if not all(isfinite(value) for value in values):
            raise AnnotationValidationError(f"{loc}: nonfinite coordinates")
        xc, yc, w, h = values
        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            raise AnnotationValidationError(f"{loc}: center outside normalized image")
        eps = 1e-9
        if not (0.0 < w <= 1.0 + eps and 0.0 < h <= 1.0 + eps):
            raise AnnotationValidationError(f"{loc}: nonpositive or oversized box")
        if xc - w / 2 < -eps or yc - h / 2 < -eps or xc + w / 2 > 1 + eps or yc + h / 2 > 1 + eps:
            raise AnnotationValidationError(f"{loc}: box extends outside image")
        annotations.append(YoloAnnotation(class_id, xc, yc, w, h))
    return annotations


def read_yolo_file(path: str | Path) -> list[YoloAnnotation]:
    """Read and validate one source annotation file."""
    path = Path(path)
    return parse_yolo_text(path.read_text(encoding="utf-8-sig"), source=str(path))


def to_pixel_xyxy(box: YoloAnnotation, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Convert normalized YOLO center/size to absolute (x1,y1,x2,y2)."""
    if (
        type(image_width) is not int
        or type(image_height) is not int
        or image_width <= 0
        or image_height <= 0
    ):
        raise ValueError("image dimensions must be positive integers")
    return (
        (box.x_center - box.width / 2) * image_width,
        (box.y_center - box.height / 2) * image_height,
        (box.x_center + box.width / 2) * image_width,
        (box.y_center + box.height / 2) * image_height,
    )


def map_direct_annotations(
    annotations: list[YoloAnnotation],
    crosswalk: Mapping[int, int],
) -> list[tuple[int, YoloAnnotation]]:
    """Map only explicitly approved Figshare IDs to model-class IDs.

    Fail closed on any unmapped source ID. This intentionally prevents a
    minibus, tricycle, animal, or road defect from silently becoming
    unannotated background. A future evaluator must define appropriate
    image/category/region ignore policies before scoring mixed images.
    """
    result: list[tuple[int, YoloAnnotation]] = []
    for annotation in annotations:
        if annotation.figshare_id not in crosswalk:
            raise UnmappedCategoryError(
                f"Figshare class {annotation.figshare_id} has no approved direct mapping"
            )
        target = crosswalk[annotation.figshare_id]
        if type(target) is not int or not 0 <= target < 80:
            raise ValueError(f"invalid COCO-model ID for Figshare class {annotation.figshare_id}: {target!r}")
        result.append((target, annotation))
    return result


def xyxy_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU of two valid absolute XYXY boxes (unit-test primitive, not AP)."""
    for name, box in (("a", a), ("b", b)):
        if len(box) != 4 or not all(isfinite(value) for value in box):
            raise ValueError(f"{name} must contain four finite coordinates")
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"{name} has invalid or zero-area geometry")
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if not (isfinite(area_a) and area_a > 0 and isfinite(area_b) and area_b > 0):
        raise ValueError("box area cannot be represented as finite and positive")

    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    # Subtract the shared area first to avoid overflow in area_a + area_b
    # when the final union is still representable (e.g. identical large boxes).
    union = area_a + (area_b - intersection)
    if not (isfinite(intersection) and isfinite(union) and union > 0):
        raise ValueError("IoU cannot be represented for these coordinates")
    iou = intersection / union
    if not isfinite(iou) or not 0.0 <= iou <= 1.0:
        raise ValueError("IoU cannot be represented for these coordinates")
    return iou
