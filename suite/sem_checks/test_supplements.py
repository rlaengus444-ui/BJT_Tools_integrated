"""Regression cases for bright grains missing in some tiles and for faint channel tips."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from section_cases import island
from semkit import evidence, optimizer, recovery
from verify_sections import measure


def check():
    pass


class SparseFieldTest(unittest.TestCase):
    def test_double_scale_on_irregular_sections(self):
        for seed in (62, 254, 378, 490, 654, 702, 926):
            with self.subTest(seed=seed):
                ref, a, _ = island(seed)
                field = evidence.estimate_field(a, check)
                self.assertTrue(field["coarse"])
                self.assertLess(field["after"], field["before"])
                labels, row = measure(a)
                counts = np.bincount(labels.ravel(), minlength=3) - np.bincount(ref.ravel(), minlength=3)
                self.assertLess(abs(counts).max() / ref.size, 0.010)
                self.assertLess(np.mean(labels != ref), 0.035)
                self.assertNotEqual(row["state"], "ok")

    def test_disabled_and_unrelated_drift(self):
        a = island(254)[1]
        *_, win, records = optimizer.select_preprocessing(a, balance=False, batch=True)
        self.assertFalse(optimizer.report_metadata(records, win)["balance"]["applied"])
        self.assertIsNone(evidence.estimate_field(island(710)[1], check))
        y, x = np.indices((8, 9))
        grid = np.stack((np.ones_like(x), (x + 0.5) / 9 - 0.5, (y + 0.5) / 8 - 0.5), -1).reshape(-1, 3)
        split = (x + y).ravel() % 2
        lum = 123 + 22 * grid[:, 1]
        cross = 149 + 25 * grid[:, 2]
        for other in (cross, 149 - 26 * grid[:, 1], np.full_like(lum, 149)):
            vals = np.column_stack((lum, other, other))
            self.assertIsNone(evidence._supported_drift((vals, grid, split)))

    def test_both_edges_need_their_own_evidence(self):
        a = np.full((128, 256), 82, "B")
        a[10:26, :] = 30
        a[52:68, :] = 150
        pair = (27, 155)
        opts = recovery.BoundaryOptions()
        proof = dict(gain=0.06, support=650, bias=0.2, target=145)

        def cuts(raw, options=opts, width=2.40):
            return recovery._check_intermediate_spread(
                raw, a, pair, (12, 82, 202), 0, width, options, proof, 6
            )

        both = cuts(a)
        self.assertGreater(both[0], pair[0])
        self.assertLess(both[1], pair[1])
        b = a.copy()
        b[52:68] = 80
        self.assertEqual(cuts(b), (both[0], pair[1]))
        b[:] = 82
        self.assertEqual(cuts(b), pair)
        self.assertEqual(cuts(a, width=1.1), pair)
        for option in (
            dict(restore_details=False),
            dict(isolated=True),
            dict(dark_rise=True),
            dict(second=True),
        ):
            self.assertEqual(cuts(a, recovery.BoundaryOptions(**option)), pair)


class BrightTipsTest(unittest.TestCase):
    def test_no_change_to_dark_or_resolved_and_low_contrast(self):
        im = np.full((96, 144), 90.0, "f")
        im[:, 68:71] = 165
        im[10:20, 16:22] = 14
        a = np.uint8(np.rint(cv2.GaussianBlur(im, (0, 0), 2.1)))
        b = cv2.GaussianBlur(a, (0, 0), 1.05)
        b[40:60, 115:140] = 153
        b[18, 69] = 28
        original = b.copy()

        def step(sig):
            return recovery._support_bright_tips(a, b, b.copy(), (14, 90, 165), sig, 0, (51, 131), check)

        post = step(6.0)
        np.testing.assert_array_equal(original, b)
        self.assertTrue((post >= 131).sum() > (b >= 131).sum() + 100)
        protect = (b < 51) | (b >= 131) | (im != 165)
        np.testing.assert_array_equal(post[protect], b[protect])
        np.testing.assert_array_equal(step(27.0), b)

    def test_long_profile_at_tile_join(self):
        # A two-pixel signal passes through both tile joins. Use the full
        # reference pass to detect partial lines, shifts and duplicate edges.
        y, x = np.indices((820, 853))
        mid, light = 110, 178
        level = np.where(
            (abs(y - 768 - 0.1 * (x - 768)) < 1.1) | (abs(x - 734 + 0.4 * (y - 760)) < 1.15), light, mid
        ).astype("f")
        level[640:690, 640:700] = light
        level[120:160, 120:160] = 20
        raw = np.uint8(np.rint(cv2.GaussianBlur(level, (0, 0), 1.85)))
        clean = cv2.GaussianBlur(raw, (0, 0), 0.9)
        args = (raw, clean, (0, mid, light), 8.0, 0, (74, 145), check)
        tiled = recovery._restore_blurred(*args, ridge_only=True)
        lift = recovery._curved_ridges(*args, extended=True)
        self.assertIsNotNone(lift)
        expected = np.uint8(np.rint(np.clip(clean + lift, 0, 255)))
        reference = recovery._support_bright_tips(raw, clean, expected, *args[2:])
        np.testing.assert_array_equal(reference, tiled)
        self.assertTrue(np.any(tiled[764:773, 760:780] >= 145))
        np.testing.assert_array_equal(clean < 74, tiled < 74)

    def test_held_tips_disabled_for_manual_options(self):
        img = np.ones((110, 180), np.uint8) * 100
        for option in (
            dict(restore_details=False),
            dict(isolated=True),
            dict(dark_rise=True),
            dict(second=True),
        ):
            a = recovery.restore_review_ridges(
                img, img, (70, 120), {}, recovery.BoundaryOptions(**option), check
            )
            self.assertIs(a, img)
        for info in (dict(peak=False), dict(peak=True, ratio=0.68)):
            a = recovery.restore_review_ridges(img, img, (70, 120), info, recovery.BoundaryOptions(), check)
            self.assertIs(a, img)

    def test_uniform_and_broad_steps_do_not_generate_tips(self):
        y, x = np.indices((256, 384))
        for i, mask in enumerate((x > 900, x >= 192, x + y > 312, (x - 192) ** 2 + (y - 128) ** 2 < 80**2)):
            clean = cv2.GaussianBlur(np.float32(86 + 65 * mask), (0, 0), 2.0)
            noise = np.random.default_rng(i + 16239).normal(0, 13, mask.shape)
            a = np.uint8(np.clip(np.rint(clean + noise), 0, 255))
            b = cv2.GaussianBlur(a, (0, 0), 1.02)
            out = recovery._support_bright_tips(a, b, b.copy(), (14, 86, 151), 13, 0, (45, 121), check)
            np.testing.assert_array_equal(b >= 121, out >= 121)


if __name__ == "__main__":
    unittest.main()
