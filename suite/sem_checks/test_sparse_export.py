"""Guard weak peaks, retention of manual settings, and full-resolution XLSX attachments."""

from __future__ import annotations

import sys
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import evidence, filters, images, measurement, reports, storage, workers
from test_sem import make_cfg
from verify_fine import scene
from verify_pockets import make_case
from verify_sections import measure


class SparseUpperTests(unittest.TestCase):
    def test_weak_upper_contrast_does_not_split_sic(self):
        for kind, seed in [("rotated", 832160), ("rotated", 832161), ("control", 832169)]:
            with self.subTest(kind=kind, seed=seed):
                raw, gt, _, _ = scene(kind, 5, seed)
                before = evidence.provisional(raw, filters._noise_sigma(raw), lambda: None)
                self.assertIsNone(before)
                tentative = evidence.provisional(raw, filters._noise_sigma(raw), lambda: None, review=True)
                self.assertTrue(tentative[2]["sparse_peak"])
                labels, record = measure(raw)
                self.assertEqual(record["state"], "hold")
                self.assertEqual(record["bounds"], tentative[1])
                for j in range(3):
                    self.assertLess(abs((gt == j).mean() - (labels == j).mean()), 0.015)

    def test_bright_pockets_not_a_shoulder_of_the_dominant_phase(self):
        # Weak separated peaks, with and without a misleading intermediate ripple.
        for k in (159, 231):
            with self.subTest(k=k):
                gt, raw, _ = make_case(k)
                labels, record = measure(raw)
                self.assertEqual(record["state"], "hold")
                for j in range(3):
                    self.assertLess(abs((gt == j).mean() - (labels == j).mean()), 0.012)

    def test_sparse_peak_requires_separate_bright_interiors(self):
        raw = np.full((208, 270), 80, "B")
        raw[56:108, 130:180] = 120
        h = np.zeros(256)
        h[80], h[120] = 500, 20

        def candidate():
            return evidence._sparse_upper_peak(raw, raw, h, np.array([80, 120]), 80, 114, 16)

        self.assertIsNone(candidate())
        raw[110:130, 16:26] = 120
        raw[140:160, 192:218] = 120
        self.assertEqual(candidate(), 120)
        h[80:120] = np.linspace(500, 19, 40)
        self.assertIsNone(candidate())
        h[80:120] = 0
        h[80] = 500
        raw[:] = 80
        raw[::6, :] = 120
        self.assertIsNone(candidate())


class IndexedExportTests(unittest.TestCase):
    def test_mask_painting_exact_rgb_on_full_size_and_offsets(self):
        image = np.tile(np.arange(256, dtype=np.uint8), (161, 1))
        for rect in ((0, 0, 256, 161), (12, 7, 189, 134)):
            x, y, r, b = rect
            u = image[y:b, x:r]
            for colors in (
                ((0, 0, 0), (128, 128, 128), (255, 255, 255)),
                ((35, 36, 37), (0, 0, 0), (11, 250, 58)),
            ):
                data = images.ImageData(u, 8, 1, 255, u, "")
                rgb, labels, rows = measurement.analyze_threshold(data, 39, 160, 0, class_colors=colors)
                prev = labels.copy()
                target = measurement.dim_background(image)
                target[y:b, x:r] = rgb
                pil = measurement.indexed_attachment(image, rect, labels, rows)
                self.assertEqual(pil.mode, "P")
                np.testing.assert_array_equal(target, np.asarray(pil.convert("RGB")))
                np.testing.assert_array_equal(prev, labels)
                with self.assertRaises(ValueError):
                    measurement.indexed_attachment(image, rect, labels[1:], rows)

    def test_deferred_png_matches_the_viewer_and_keeps_phase_colors(self):
        with TemporaryDirectory() as tmp, closing(storage.ImageCache()) as cache:
            cfg = make_cfg(cache)
            cfg.update(
                cache_images=False,
                kind=filters.BEST,
                whole=False,
                measure=True,
                colors=[(0, 13, 51), (128, 122, 2), (226, 32, 119)],
            )
            src = Path(tmp) / "작은 밝은 상.png"
            raw, *_ = scene("rotated", 5, 832160)
            Image.fromarray(raw).save(src)
            paths = [src]
            stop = Event()
            row = workers._measure_group_file(src, (0, 0, 640, 480), cfg, stop, lambda _: None)
            self.assertFalse(row.reviewable)
            report = reports.GroupReport(paths, list("ABCDEFGHI"), cfg, {0: row})
            path = Path(tmp) / "상분율.xlsx"
            with patch.object(workers, "select_preprocessing", side_effect=AssertionError("re-ran grid")):
                _, preview = workers.comparison_images(src, row, cfg, stop)
                report.write(path, True)
            self.assertFalse(list(cache.directory.iterdir()))
            with ZipFile(path) as z, Image.open(BytesIO(z.read("xl/media/image1.png"))) as image:
                self.assertEqual(image.size, (640, 480))
                np.testing.assert_array_equal(np.asarray(preview), np.asarray(image.convert("RGB")))
            from openpyxl import load_workbook

            w = load_workbook(BytesIO(path.read_bytes()))
            try:
                tab = w.active
                self.assertIn("선택 보류", tab["F2"].value)
                self.assertTrue(tab["F2"].alignment.wrap_text)
                self.assertIsNone(tab["C4"].value)
                self.assertAlmostEqual(tab["C6"].value, tab["C2"].value)
            finally:
                w.close()


if __name__ == "__main__":
    unittest.main()
