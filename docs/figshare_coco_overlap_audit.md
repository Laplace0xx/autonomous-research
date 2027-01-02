# Figshare v1 COCO overlap audit

This utility combines two locally generated CSV files into a review manifest for potential COCO pretraining-image overlap. It supports the evaluation audit tracked in [issue #2](https://github.com/Laplace0xx/autonomous-research/issues/2).

## Inputs

- `coco_source_candidates.csv` records the Figshare image path, its source-like COCO filename, COCO image ID, and whether a corresponding Figshare annotation exists.
- `coco_similarity_report.csv` records whether each Figshare image was compared with the COCO reference, whether the file hashes match, and the mean absolute RGB pixel difference after resizing both images to 256 × 256.

The input CSVs were produced from the Figshare v1 archive at DOI `10.6084/m9.figshare.31241572.v1`. The candidate collection only includes images recognizable by `COCO_train2014` in their filenames; it is not an exhaustive duplicate audit.

The archived original pixel-MAE scores in `manifests/figshare-v1/coco_matches.csv` are labeled `rgb_mae_256_bilinear`. Independent checks of the 85 corresponding image pairs reproduce 79 scores within 1e-8 and the remaining six within 0.008 intensity units using bilinear resizing. This does not reproduce the full train2017 retrieval search. The image-comparison utility defaults to `--resample bilinear` to match this metric label. Use `--resample bicubic` only for a separately identified analysis. The similarity CSV schema does not record the resize method, so retain the selected method alongside each generated report.

## Run locally

Place both input CSVs in your current working directory. With Python 3.11 or later, run:

```powershell
py -m experiments.figshare_coco_overlap_audit `
  --candidates .\coco_source_candidates.csv `
  --similarity .\coco_similarity_report.csv `
  --output .\outputs\coco_overlap_audit.csv `
  --summary .\outputs\coco_overlap_summary.json
```

Run the standard-library unit tests:

```powershell
py -m unittest discover -s tests -p "test_figshare_coco_overlap_audit.py" -v
```

No new packages are needed. The output files belong in `outputs/`, which the research repository ignores in Git.

## Input checks

The script matches candidate and similarity rows by Figshare path and COCO image ID. It normalizes Windows backslashes and forward slashes (and an optional leading `./`) when matching, while leaving the original CSV files unchanged. It rejects duplicate or missing records and checks that each candidate's COCO split and image ID agree with its filename. This checks **internal consistency**, not whether the filename is truthful about the image's origin.

## Review categories

- `exact_file_match`: both files have identical SHA-256 hashes; check whether the corresponding image was used in the selected model's training split.
- `high_similarity_candidate`: different file bytes, with pixel MAE at most 5/255. This is a **screening criterion**, not proof of identical content or training exposure. Verify source-image identity and training-split membership.
- `manual_review`: pixel MAE above 5/255. Inspect the image pair; a crop or letterbox may hide a genuine duplicate.
- `not_compared`: the comparison did not succeed. No conclusion about overlap can be drawn.

The script **does not exclude images automatically**, alter annotations, generate a train/test split, or run YOLOv8n. It produces a proposed audit manifest for review. Any final exclusion list should identify the exact checkpoint and pretraining dataset, and should be tested against the eventual evaluation split. Additional filename-independent duplicate checks remain necessary.

## Repository scope

Commit the script, tests, and documentation on a dedicated branch. Do not commit original images, annotations, the downloaded COCO reference images, or the generated CSV and JSON reports. Keep the work separate from the provisional class-mapping pull request.
