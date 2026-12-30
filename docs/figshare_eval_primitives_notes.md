# Figshare evaluation primitives

## Scope

`experiments/figshare_eval_primitives.py` provides the following building blocks:

- `parse_yolo_text` and `read_yolo_file` read normalized YOLO annotations and validate their geometry. The parser allows a tolerance of `1e-9` at image boundaries for floating-point rounding; it does not clip boxes.
- `to_pixel_xyxy` converts normalized boxes to absolute pixel coordinates using positive integer image dimensions.
- `map_direct_annotations` applies a caller-supplied mapping from Figshare IDs to COCO model-class IDs. It raises `UnmappedCategoryError` rather than dropping unmapped objects.
- `xyxy_iou` computes box intersection over union. It rejects invalid boxes and calculations with non-finite or unrepresentable areas or unions.

These functions use only the Python standard library.

## Evaluation decisions still required

The code does not select evaluation images, establish dataset provenance, check annotation completeness, or compute AP/mAP. Category handling also remains unresolved, including `minibus` and other source classes without a direct model counterpart. A valid label file is not evidence that all objects in an image are annotated.

The test mapping `{1: 2, 2: 0, 4: 5, 9: 7}` is a fixture, not an adopted scoring policy.

## Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_figshare_*.py' -v
```

The tests cover individual parsing, mapping, and geometry behaviors. They do not validate an end-to-end benchmark.
