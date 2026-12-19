"""Black exterior handling at low exposure, including adjacent edges."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import images


class Exterior(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(13472)
        y, x = np.indices((576, 768))
        self.dark = np.uint8((7 + 21 * ((x // 19 + y // 21) % 2)) + rng.integers(0, 7, x.shape))
        self.corner = self.dark.copy()
        self.corner[:33] = 0
        self.corner[:, :82] = 0

    def test_two_sides_use_the_same_corner(self):
        for dtype in (np.uint8, np.uint16):
            z = self.corner if dtype == np.uint8 else self.corner.astype(dtype) * 257
            rect = images._material_rect(z)
            self.assertIsNotNone(rect)
            x, y, r, b = rect
            self.assertTrue(82 <= x <= 130 and 33 <= y <= 82)
            self.assertEqual((r, b), (768, 576))
            self.assertFalse((z[y:b, x:r] == 0).any())
            # The two ends of the rectangle are exclusive and rotation-safe.
            self.assertEqual(images._material_rect(z[::-1, ::-1]), (0, 0, 768 - x, 576 - y))

    def test_crop_cannot_expand_or_move_a_hand_drawn_roi(self):
        raw = self.corner.copy()
        fr = images.ImageData(raw, 8, 1, 255, raw, "test")
        small = (165, 114, 628, 469)
        r, _ = images._plan_roi(fr, small, False, True)
        self.assertEqual(r, small)
        self.assertIsNone(images._plan_roi(fr, None, False, False)[0])
        clip, _ = images._plan_roi(fr, (13, 5, 370, 536), False, True)
        self.assertEqual(clip[2:], (370, 536))
        self.assertGreaterEqual(clip[0], 82)
        self.assertGreaterEqual(clip[1], 33)
        with self.assertRaises(ValueError):
            images._plan_roi(fr, (8, 5, 55, 23), False, True)
        np.testing.assert_array_equal(raw, self.corner)

    def test_no_exterior_in_dark_material_and_gray_surround(self):
        dark = self.dark
        gray = dark.copy()
        gray[:, -113:] = int(np.median(dark) * 0.9)
        isolated = dark.copy()
        isolated[:53, :125] = 0
        isolated[152:275, 339:507] = 0
        for a in (gray, dark, isolated, np.full_like(dark, 11), np.zeros_like(dark)):
            self.assertIsNone(images._material_rect(a))


if __name__ == "__main__":
    unittest.main()
