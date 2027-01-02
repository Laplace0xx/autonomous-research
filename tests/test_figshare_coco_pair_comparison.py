"""Regression tests for Figshare/COCO original-score resize settings."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops, ImageStat
from experiments.figshare_coco_pair_comparison import RESAMPLING, pixel_mae, run


class PairComparisonResamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.fig = root / "source.jpg"
        self.ref = root / "reference.jpg"
        # Differently sized, textured images distinguish resize methods.
        one = Image.new("RGB", (41, 23))
        two = Image.new("RGB", (38, 29))
        for y in range(one.height):
            for x in range(one.width):
                one.putpixel((x, y), ((x * 37 + y * 53) % 256,
                                          (x * 19 + y * 11) % 256,
                                          (x * 3 + y * 67) % 256))
        for y in range(two.height):
            for x in range(two.width):
                two.putpixel((x, y), ((x * 41 + y * 7) % 256,
                                          (x * 13 + y * 59) % 256,
                                          (x * 17 + y * 31) % 256))
        one.save(self.fig)
        two.save(self.ref)
        self.root = root

    def test_default_is_bilinear_and_matches_independent_pillow_calculation(self):
        a = Image.open(self.fig).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        b = Image.open(self.ref).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        expected = sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3
        self.assertAlmostEqual(pixel_mae(self.fig, self.ref), expected, places=12)
        self.assertEqual(RESAMPLING["bilinear"], Image.Resampling.BILINEAR)

    def test_bicubic_explicitly_differs_from_bilinear(self):
        self.assertGreater(abs(pixel_mae(self.fig, self.ref, "bicubic") - pixel_mae(self.fig, self.ref)), 0.01)

    def test_run_uses_selected_method_in_generated_csv(self):
        dataset = self.root / "dataset"
        (dataset / "images").mkdir(parents=True)
        (dataset / "labels").mkdir()
        cache = self.root / "cache" / "official" / "train2014"
        cache.mkdir(parents=True)
        image_id = "000000000001"
        name = f"sample-COCO_train2014_{image_id}.jpg"
        (dataset / "images" / name).write_bytes(self.fig.read_bytes())
        (dataset / "labels" / f"{Path(name).stem}.txt").write_text("", encoding="utf8")
        (cache / f"COCO_train2014_{image_id}.jpg").write_bytes(self.ref.read_bytes())
        for method in ("bilinear", "bicubic"):
            out = self.root / method
            status, count = run(dataset, self.root / "cache", out, "train2014", False, False,
                                "official", method)
            self.assertEqual((status, count), (0, 1))
            with (out / "coco_similarity_report.csv").open(newline="", encoding="utf8") as handle:
                row = next(csv.DictReader(handle))
            expected = pixel_mae(self.fig, self.ref, method)
            self.assertAlmostEqual(float(row["PixelMAE"]), expected, delta=0.00005)
        self.assertNotEqual(
            (self.root / "bilinear" / "coco_similarity_report.csv").read_bytes(),
            (self.root / "bicubic" / "coco_similarity_report.csv").read_bytes(),
        )

    def test_invalid_method_rejected_before_reading_data(self):
        with self.assertRaisesRegex(ValueError, "Unsupported RGB resize method"):
            run(self.root / "does-not-exist", self.root / "none", self.root / "out",
                "train2014", False, False, "official", "lanczos")


if __name__ == "__main__":
    unittest.main()
