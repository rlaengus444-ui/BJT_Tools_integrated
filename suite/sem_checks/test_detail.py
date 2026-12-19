"""Image-independent checks for black-level shifts, orientation and thin bright structures."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from section_cases import dual, sample
from semkit import evidence, filters, optimizer, recovery, thresholds
from verify_fine import CONDITIONS, scene


def line_cases(seed=302):
    for index, (sd, _, gap) in enumerate(CONDITIONS):
        im, gt, thin, _ = scene("straight", index, seed)
        f = cv2.GaussianBlur(im, (0, 0), 0.8)
        yield im, f, gt, thin, sd, gap


def line_scores(seed=302):
    for im, sm, gt, thin, sd, gap in line_cases(seed):
        pair = (62, 110 + round(0.55 * gap))
        out = recovery._restore_blurred(im, sm, (20, 110, 110 + gap), sd, 0, pair, lambda: None)
        detected = out >= pair[1]
        yield float(detected[thin].mean()), float((detected != (gt == 2)).mean())


class OpticalChecks(unittest.TestCase):
    def test_line_controls(self):
        # Isolate restoration, with known reference levels and fixed cuts.
        rows = np.asarray(list(line_scores()))
        self.assertGreater(rows[:, 0].mean(), 0.40)
        self.assertLess(rows[:, 1].mean(), 0.035)

    def test_sparse_bright_tail_is_not_a_noise_ripple(self):
        a, truth, _, (_, mid, bright) = scene("control", 5, 9941)
        z, pair, proof = evidence.provisional(a, filters._noise_sigma(a), lambda: None)
        self.assertGreater(proof["high"], mid + 0.8 * (bright - mid))
        self.assertTrue(mid + 0.30 * (bright - mid) < pair[1] < mid + 0.65 * (bright - mid))
        self.assertLess(abs((z >= pair[1]).mean() - (truth == 2).mean()), 0.01)

    def test_dark_supported_and_isolated_controls(self):
        hits = size = extra = plane = 0
        for raw, sm, gt, _, sd, gap in line_cases():
            pair = (62, 110 + round(0.55 * gap))
            z = recovery._restore_blurred(raw, sm, (20, 110, 110 + gap), sd, 0, pair, lambda: None)
            interior = cv2.dilate(np.uint8(gt == 0), np.ones((7, 7), "B")) == 0
            hits += int(np.count_nonzero((gt == 0) & (z < pair[0])))
            size += int((gt == 0).sum())
            extra += int(np.count_nonzero(interior & (z < pair[0])))
            plane += int(interior.sum())
        self.assertGreater(hits / size, 0.80)
        self.assertLess(extra / plane, 0.0001)
        a = np.full((80, 100), 110, "B")
        a[10:-10:9, 10:-10:9] = 0
        for sd in (3, 16, 33):
            z = recovery._restore_blurred(
                a, np.full_like(a, 110), (20, 110, 165), sd, 0, (62, 140), lambda: None
            )
            self.assertFalse((z < 62).any())

    def test_review_only_weak_dark_patches(self):
        gt, _, (raw, _) = dual(1, 4)
        noise = filters._noise_sigma(raw)
        z, before, first = evidence.provisional(raw, noise, lambda: None)
        after, bounds, proof = evidence.provisional(raw, noise, lambda: None, review=True)
        self.assertIsNone(first["dark"])
        self.assertTrue(proof["faint"])
        self.assertEqual(before[1], bounds[1])
        self.assertLess(abs((after < bounds[0]).mean() - (gt == 0).mean()), 0.012)
        self.assertLess(
            abs((after < bounds[0]).mean() - (gt == 0).mean()),
            abs((z < before[0]).mean() - (gt == 0).mean()),
        )
        # Underexposure and a few outliers without a patch must not introduce C.
        for site, case in [(1, 3), (5, 5)]:
            gt, _, (raw, _) = dual(site, case)
            self.assertFalse((gt == 0).any())
            z, cut, info = evidence.provisional(raw, filters._noise_sigma(raw), lambda: None, review=True)
            self.assertIsNone(info["dark"])
            self.assertLess((z < cut[0]).mean(), 0.0001)

    def test_held_upper_shoulder_does_not_move_dark_cut(self):
        gt, raw, _ = sample(17, 1)
        noise = filters._noise_sigma(raw)
        z, before, info = evidence.provisional(raw, noise, lambda: None)
        modified, bounds, proof = evidence.provisional(raw, noise, lambda: None, review=True)
        self.assertEqual(info["upper_step"], 0)
        self.assertGreater(proof["upper_step"], 0)
        self.assertEqual(bounds[0], before[0])
        self.assertLess(abs((modified >= bounds[1]).mean() - (gt == 2).mean()), 0.015)
        self.assertLess(
            abs((modified >= bounds[1]).mean() - (gt == 2).mean()),
            abs((z >= before[1]).mean() - (gt == 2).mean()),
        )

    def test_noise_sensitive_spread_limit(self):
        opts = recovery.BoundaryOptions()

        def apply(noise, bounds=(15, 177), shift=0, **flags):
            return recovery._limit_blur_spread(
                bounds, (0, 90, 190), shift, noise, recovery.BoundaryOptions(**flags)
            )

        a = apply(10)
        b = apply(33)
        self.assertLessEqual(b[0], a[0])
        self.assertGreater(b[1], a[1])
        self.assertLessEqual(a[0], 45)
        self.assertGreaterEqual(a[1], 140)
        self.assertEqual(apply(10, (10, 172), 5), tuple(v - 5 for v in a))
        self.assertEqual(apply(10, (48, 130)), (48, 130))
        for flag in ({"restore_details": False}, {"isolated": True}, {"dark_rise": True}, {"second": True}):
            self.assertEqual(apply(5, **flag), (15, 177))
        self.assertEqual(recovery._limit_blur_spread((6, 42), (5, 30, 30), 0, 2, opts), (6, 42))

    def test_weak_cut_demands_raw_agreement(self):
        from unittest.mock import patch

        z = np.full((80, 100), 140, "B")
        z[:10] = 162
        z[10:13] = 151
        z[13:15] = 152
        start = (105, 154)

        def attempt(pilot, cut, options=recovery.BoundaryOptions(), edges=256):
            est = (pilot, (100, cut), dict(peak=True, edges=edges))
            with patch.object(recovery, "provisional", return_value=est):
                return recovery._check_weak_cut(z, z, (61, 141, 159), 0, start, 9, options, lambda: None)

        self.assertEqual(attempt(z, 151), (105, 151))
        self.assertEqual(attempt(z, 153), start)
        self.assertEqual(attempt(z, 151, edges=8), start)
        self.assertEqual(attempt(np.where(z == 162, z, 130).astype("B"), 151), start)
        for flag in ({"restore_details": False}, {"isolated": True}, {"dark_rise": True}, {"second": True}):
            self.assertEqual(attempt(z, 151, recovery.BoundaryOptions(**flag)), start)

    def test_flat_and_one_sided_are_not_filaments(self):
        a = np.full((96, 125), 108, dtype=np.float32)
        a[:, 62:] = 162
        for tx, ty in ((1, 0), (0, 1), (1, -1), (1, 1)):
            radius = 3 if tx * ty else 4
            ok, confidence, _ = recovery._filament_evidence(a, tx, ty, radius, 108, 54, 10)
            self.assertFalse(np.any(ok & (confidence > 0)))
        a[:] = 108
        a[44, 70] = 162
        ok, ramp, _ = recovery._filament_evidence(a, 1, 0, 4, 108, 54, 10)
        self.assertFalse(np.any(ok & (ramp > 0)))

    def test_tile_edges(self):
        # Compare the 768-pixel tile joins with a complete untiled pass.
        y, x = np.mgrid[:826, :849]
        field = np.where(((x + 3 * y) % 37) < 2, 184.0, 112.0).astype("f")
        field[(x - 767) ** 2 + (y - 768) ** 2 < 75] = 22
        field = cv2.GaussianBlur(field, (0, 0), 1.8)
        a = np.uint8(np.rint(field))
        b = cv2.GaussianBlur(a, (0, 0), 0.8)
        par = (a, b, (22, 112, 184), 7.0, 0, (61, 151))
        whole = recovery._recover_tile(*par, int(b.min()), lambda: None)
        tiled = recovery._restore_blurred(*par, lambda: None)
        np.testing.assert_array_equal(tiled, whole)

    def test_sampling_on_even_image(self):
        for n, total, step in ((1280, 640, 2), (960, 480, 2), (1024, 128, 8), (960, 240, 4), (316, 150, 2)):
            p = evidence._paired_indices(n, total, step)
            self.assertEqual(total, len(set(p)))
            self.assertTrue(np.all((0 <= p) & (p < n)))
            np.testing.assert_array_equal(n - 1 - p, p[::-1])

    def test_substantial_pedestal_vs_outlier(self):
        a = np.full((480, 640), 58, dtype="B")
        a[:, ::3] = 76
        values = np.full((100, 3), [46, 68, 73])
        a[0, 0] = 40
        self.assertIsNone(evidence._dim_field(a, values, lambda: None))

    def test_detected_three_peaks_only(self):
        x = np.arange(256)
        h = np.rint(
            sum(
                p * np.exp(-0.5 * ((x - k) / s) ** 2) * 1e5 / s
                for k, p, s in ((62, 0.004, 3), (102, 0.616, 4), (125, 0.38, 4))
            )
        ).astype(np.int64)
        orig = thresholds.calculate_histogram_valley_thresholds(h, 255)
        agreed = thresholds.calculate_histogram_valley_thresholds(h, 255, supported=(62, 102, 125))
        disagreed = thresholds.calculate_histogram_valley_thresholds(h, 255, supported=(35, 102, 125))
        lower = thresholds.calculate_histogram_valley_thresholds(np.roll(h, -40), 255)
        self.assertEqual(agreed, tuple(v + 40 for v in lower))
        self.assertEqual(orig, disagreed)
        self.assertLess(agreed[0], orig[0])

    def test_narrow_cut_is_guarded_only_when_enabled(self):
        y, x = np.indices((256, 320))
        image = np.where(((y // 20 + x // 20) % 3) == 0, 125, 102).astype("B")
        image[64:84, 150:170] = 62
        raw = np.random.default_rng(23).normal(image, 4.0).round().clip(0, 255).astype("B")
        retry = {}
        optimizer._nested_check(raw, 0, (62, 102, 125), retry=retry)
        self.assertTrue(retry.get("floor_check"))
        original = thresholds.calculate_histogram_valley_thresholds(
            np.bincount(raw.ravel(), minlength=256), 255
        )
        self.assertEqual(optimizer._nested_check(raw, 0, (62, 102, 125))[0], original)


if __name__ == "__main__":
    unittest.main()
