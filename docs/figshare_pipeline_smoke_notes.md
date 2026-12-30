# Figshare pipeline smoke tests

`tests/test_figshare_pipeline_smoke.py` checks the existing label parser,
Ultralytics input adapter, and one-class matcher together using synthetic data.
It adds no production code and does not modify the dataset or the baseline runner.

The examples check matching across the two adapters, duplicate detections,
class separation, unmatched boxes, and rejection of invalid or unmapped labels.
All class mappings inside the tests are artificial fixtures, not proposed Figshare
scoring rules.

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_figshare_*.py" -v
```

These checks do not run YOLO inference, verify the image manifest, decide whether
annotations are complete, or calculate AP/mAP. The four invalid source labels,
Figshare-to-model class mapping, minibus treatment, and dataset provenance remain
separate evaluation questions.

## Reproducible prediction example

`tests/fixtures/figshare_prediction_example.json` contains **synthetic**, single-image
YOLO-style labels and Ultralytics-shaped prediction arrays. The corresponding
`test_prediction_fixture_roundtrip` checks conversion and confidence-ordered,
one-to-one matching at an illustrative IoU threshold of 0.5. From the repository
root, run the smoke-test module (including the fixture example) with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_figshare_pipeline_smoke.py" -v
```

This example does **not** contain saved outputs from the separate eight-image
YOLOv8 pilot, run actual inference, validate a test-set manifest, or establish
an approved class mapping or scoring rule. The test's crosswalk is only an
illustrative input. It intentionally demonstrates that a higher-confidence
duplicate gets the match while other predictions remain unmatched.
