"""Verify float smoothing on random data, unusual strides and SIMD boundaries."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import kernel


class SmoothScoresTest(unittest.TestCase):
    def check(self, source, shift):
        scratch, result, _ = kernel._GridSearch(source.shape).buffers
        expected = cv2.GaussianBlur(source.astype(np.float32) + shift, (5, 5), 0.85)
        before = source.copy()
        kernel.smooth_scores(source, shift, scratch, result)
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(source, before)

    def test_shift_borders_and_irregular_stride(self):
        rng = np.random.default_rng(42266)
        for h, w in ((16, 32), (96, 1024), (128, 512), (199, 352), (512, 640), (960, 1280), (1024, 1280)):
            with self.subTest(h=h, w=w):
                src = rng.integers(0, 201, h * w + 3, dtype=np.uint8)[3:].reshape(h, w)
                self.check(src, 0)
                self.check(src, 55)
                src[:] = 0
                src[:3, :] = 255
                src[:, -4:] = 255
                self.check(src, 0)
                with patch.object(kernel, "_GAUSS5", None):
                    self.check(src, 0)
                with patch.object(
                    kernel, "_GAUSS5", side_effect=AssertionError("strided array at DLL boundary")
                ):
                    self.check(src[::-1, ::-1], 0)
                    self.check(src[:-1, :-1], 0)

    def test_invalid_dimensions_stay_in_python(self):
        a = np.zeros((216, 321), "B")
        with patch.object(kernel, "_GAUSS5", side_effect=AssertionError("ineligible input")):
            self.check(a, 0)
            self.check(a[:, :320].copy(), -1)
            self.check(a[:, :320].copy(), 256)
            self.check(a[:, :320].astype("f"), 0)
            self.check(a[:, :320].astype("H"), 0)
        with patch.object(kernel, "_GAUSS5", return_value=-1):
            self.check(a[:, :320].copy(), 0)

    @unittest.skipIf(kernel._GAUSS5 is None, "requires an approved FMA grid kernel")
    def test_invalid_shape_never_touches_workspaces(self):
        raw = np.zeros((128, 512), "B")
        temp = np.full_like(raw, 77, dtype="f")
        out = np.full_like(temp, -1)
        for h, w, shift in ((0, 512, 0), (6, 512, 0), (128, 511, 0), (128, 512, -1), (128, 512, 256)):
            self.assertEqual(kernel._GAUSS5(raw, temp, out, kernel._WEIGHTS5, h, w, shift), -1)
            self.assertTrue((out == -1).all())
            self.assertTrue((temp == 77).all())


if __name__ == "__main__":
    unittest.main()
