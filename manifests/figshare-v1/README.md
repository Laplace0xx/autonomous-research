# Figshare v1 COCO overlap audit

This package records overlap decisions for [issue #2](https://github.com/Laplace0xx/autonomous-research/issues/2). It is an audit manifest, not a frozen test split. No image or class is approved for scoring here.

- `images.csv` has one row per Figshare image. `image_id` is the path inside the Figshare archive. `audit_decision` holds the current image decision; `prior_audit_flags` preserves earlier flags. The four class columns record annotation review separately and are all `unreviewed`.
- `coco_matches.csv` has one row per Figshare–COCO pair. Import `coco_id` as text in spreadsheets to preserve the leading zeros. `discovery_method` distinguishes the original 85 filename candidates from the three new filename-independent matches. The original candidates are held as a precaution; only five received a visual spot-check. The three new pairs were visually verified and excluded.
- `datapackage.json` defines the two table schemas and their join on `image_id`.

## Inspect the three new pairs

Filter `coco_matches.csv` to `discovery_method=image_similarity`. Open its `image_id` from the extracted Figshare release and its `coco_image_url` in a browser. Review notes describe the matching details.

| COCO `train2017` ID | Figshare filename prefix | Subject |
|---|---|---|
| [`000000129781`](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000129781.jpg) | `6765e915-` | Elephant group on a road |
| [`000000137056`](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000137056.jpg) | `f95e5162-` | Elephants crossing a road |
| [`000000387666`](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000387666.jpg) | `490f23b2-` | Goat being fed |

The validator checks that the original and new groups share neither a COCO ID nor a Figshare image ID. The two screening scores use different preprocessing and units: `rgb_mae_256_bilinear` measures resized RGB error on a 0–255 scale (lower is closer); `centered_rgb_cosine_16_full` measures similarity of centered RGB descriptors (higher is closer). Do not compare those numbers directly.

## Reproduce the checks

Use Python 3.12. From the repository root, extract the [Figshare v1 archive](https://doi.org/10.6084/m9.figshare.31241572.v1) so `DATASET_ROOT/` contains `images/` and `labels/`. Download the [Ultralytics COCO 2017 split lists](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip). For retrieval, also download the [COCO train2017 ZIP](https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip) (about 18 GiB); it does not need extraction.

```sh
python experiments/build_figshare_audit_manifest.py manifests/figshare-v1 /path/to/coco2017labels.zip --figshare-images /path/to/DATASET_ROOT/images
python experiments/check_figshare_coco2017_membership.py /path/to/coco2017labels.zip manifests/figshare-v1/coco_matches.csv /tmp/figshare-split-membership.csv
```

To reproduce the automated filename-independent ranking, install `numpy`, `Pillow`, and `tqdm` in your environment, then run:

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python experiments/screen_figshare_coco_train2017.py /path/to/DATASET_ROOT/images /path/to/train2017.zip /tmp/figshare-coco-shortlist.csv
```

Use `--smoke` to check the environment on five queries and five references. The full run retains the top three COCO IDs per query for each descriptor (centered RGB and grayscale gradients) and reference view (full frame, center crop, horizontal flip). Match the shortlist to `coco_matches.csv` by `(image_id, coco_id)`. JPEG and WebP versions and numerical libraries can affect last digits and ties. `coco_matches.csv` preserves the recorded human judgments; a fresh retrieval run does not by itself reproduce a visual verdict. A review of the highest-ranked new pairs found three new copies; this screen cannot rule out further overlap or establish exactly which images the checkpoint saw.

For the original filename-matched comparison, see [the existing audit workflow](../../docs/figshare_coco_overlap_audit.md) and `experiments/figshare_coco_pair_comparison.py`. For maintainers with the historical local audit CSVs, `build_figshare_audit_manifest.py NEW_OUTPUT_DIR LABELS_ZIP --build-from AUDIT_INPUT_DIR` imports the revised draft, queue, spot-review decisions, and new-exclusions file. Source images, previews, and bulk retrieval outputs are intentionally not included.
