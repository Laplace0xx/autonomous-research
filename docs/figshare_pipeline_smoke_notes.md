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
