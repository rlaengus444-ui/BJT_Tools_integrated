"""High noise ×50 regression cases with independent geometric ground truth."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent / "sources"))
from section_cases import sample
from semkit import evidence, filters, optimizer


def noop():
    pass


def noisy_frame(site, seed=2253):
    gt = sample(0, site, seed, (384, 512), True)[0]
    rng = np.random.default_rng(seed + 4 * site)
    center = rng.uniform(63, 141)
    noise = rng.uniform(21, 30)
    levels = [center - noise * rng.uniform(0.78, 1.25), center, center + noise * rng.uniform(0.43, 0.60)]
    source = cv2.GaussianBlur(np.asarray(levels, "f")[gt], (0, 0), rng.uniform(0.45, 1.25))
    source += rng.normal(0, noise, gt.shape).astype("f")
    return np.clip(np.rint(source), 0, 255).astype("B"), gt


def estimate(raw, review=True):
    return evidence.provisional(raw, filters._noise_sigma(raw), noop, review=review)


class NoiseDominatedReview(unittest.TestCase):
    def test_c_interiors_and_si_sensitivity(self):
        for site in (2, 5, 8):
            with self.subTest(site=site):
                raw, gt = noisy_frame(site)
                before, (_, old_hi), baseline = estimate(raw, review=False)
                z, (lo, hi), info = estimate(raw)
                self.assertNotIn("spatial_fit", baseline)
                self.assertIn("spatial_fit", info)
                self.assertFalse(info["peak"])
                self.assertEqual(hi, old_hi)
                self.assertLess(int(z.min()), lo)
                self.assertLess(lo, hi)
                self.assertGreaterEqual(int(z.max()), hi)
                self.assertLess(abs(np.mean(z < lo) - np.mean(gt == 0)), 0.01)
                overlap = 2 * np.sum((z < lo) & (gt == 0)) / (np.sum(z < lo) + np.sum(gt == 0))
                self.assertGreater(overlap, 0.75)
                width = np.mean((z == hi) | (z == hi - 1))
                self.assertLess(width, 0.025)
                self.assertLess(width, 0.5 * np.mean((before == hi) | (before == hi - 1)))

    def test_absent_dark_is_not_filled(self):
        for site in (3, 6, 9):
            with self.subTest(site=site):
                raw, gt = noisy_frame(site)
                self.assertFalse(np.any(gt == 0))
                z, (lo, _), info = estimate(raw)
                self.assertNotIn("spatial_fit", info)
                self.assertEqual(lo, int(z.min()))
                self.assertFalse(np.any(z < lo))

    def test_deferred_replay_with_strided_input(self):
        raw, _ = noisy_frame(2)
        view = np.pad(raw, ((0, 0), (3, 7)))[:, 3:-7]
        z, bounds, info = estimate(view)
        self.assertIn("spatial_fit", info)
        recipe = optimizer.FilterRecipe.capture(filters.FALLBACK, {"provisional": info}, None, 0, bounds)
        np.testing.assert_array_equal(recipe.apply(view, noop), z)

    def test_one_dark_blob_or_sparse_impulses_do_not_define_a_band(self):
        raw = np.full((200, 200), 90, "f")
        raw[20:80, 20:80] = 30
        raw[::11, ::11] = 25
        self.assertIsNone(evidence._interior_level(raw, raw < 50))


if __name__ == "__main__":
    unittest.main()
