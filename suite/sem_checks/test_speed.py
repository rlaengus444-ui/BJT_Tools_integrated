"""Differential tests for exact candidate scoring. Run also without sem_grid.dll."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import kernel, optimizer


class CandidateAccuracy(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(851)

    def test_pack_levels_match_independent_renders(self):
        rng = self.rng
        for shape in ((256, 256), (513, 640), (960, 1280)):
            f = rng.integers(0, 256, shape).astype("f")
            f[::6] *= 0.5
            d = rng.uniform(-80, 80, shape).astype("f")
            inputs = (f, d, cv2.erode(f, np.ones((3, 3), "B")), cv2.dilate(f, np.ones((3, 3), "B")))
            stack = kernel.render_pack(inputs, optimizer.SHARP_LEVELS)
            if kernel._RENDER_PACK is not None:
                self.assertIsNotNone(stack)
                for i, k in enumerate(optimizer.SHARP_LEVELS):
                    np.testing.assert_array_equal(stack[i], kernel.render_candidate(inputs, k))
                stack[0, 0, 0] ^= 1
                self.assertFalse(np.shares_memory(stack[0], stack[1]))
            for invalid in (
                inputs[:3],
                (f[:, ::-1], *inputs[1:]),
                (d.astype("d"), *inputs[1:]),
                (f[:-1], *inputs[1:]),
            ):
                self.assertIsNone(kernel.render_pack(invalid, optimizer.SHARP_LEVELS))
            self.assertIsNone(kernel.render_pack(inputs, optimizer.SHARP_LEVELS[::-1]))

    def test_sobel_corners_and_interior(self):
        rng = self.rng
        for shape in ((960, 1280), (256, 256), (351, 416), (960, 1279), (61, 91)):
            v = rng.uniform(0, 255, shape).astype("f")
            idx = np.flatnonzero(v > 235)
            idx = np.r_[0, shape[1] - 1, v.size - shape[1], v.size - 1, idx]
            x, y = np.empty_like(v), np.empty_like(v)
            result = kernel.gradient_at_edges(v, idx, x, y)
            gx = cv2.Sobel(v, cv2.CV_32F, 1, 0, scale=0.125)
            gy = cv2.Sobel(v, cv2.CV_32F, 0, 1, scale=0.125)
            np.testing.assert_array_equal(gy, y)
            # Compare full grids. IPP may select arithmetic by buffer alignment.
            np.testing.assert_allclose(cv2.magnitude(gx, gy, gx).ravel()[idx], result, rtol=2e-7, atol=1e-6)
            if kernel._SOBEL is not None:
                self.assertEqual(kernel._SOBEL(v, x, y, *shape), 1)
                np.testing.assert_array_equal(x, cv2.Sobel(v, cv2.CV_32F, 1, 0, scale=0.125))
                np.testing.assert_array_equal(y, gy)

    def test_grouped_gradients_preserve_simd_neighbours(self):
        # A single zero vector may affect rounding in adjacent nonzero lanes.
        # Compare against full-size OpenCV with the very same output pointers.
        if kernel._SITES is None:
            self.skipTest("portable gradient path")
        for shape in ((256, 320), (321, 320), (960, 1280)):
            a = self.rng.uniform(0, 255, shape).astype("f")
            a[self.rng.random(shape) < 0.75] = 67
            edge = np.r_[0:97, np.flatnonzero(a > 184), a.size - 97 : a.size]
            xx = cv2.Sobel(a, -1, 1, 0, scale=0.125)
            yy = cv2.Sobel(a, -1, 0, 1, scale=0.125)
            cache = kernel._GridSearch(shape)
            storage = np.empty(a.size + 8, np.float32)
            y = np.empty_like(a)
            for shift in range(8):
                x = storage[shift : shift + a.size].reshape(shape)
                x[:] = xx
                y[:] = yy
                expected = cv2.magnitude(x, y, x).ravel()[edge]
                actual = kernel.gradient_at_edges(a, edge, x, y, cache)
                np.testing.assert_array_equal(actual, expected)
                self.assertIsNotNone(cache.sites[3])
                again = kernel.gradient_at_edges(a, edge, x, y, cache)
                np.testing.assert_array_equal(again, expected)
        self.assertIsNone(kernel._site_plan(np.array([-1, 5]), 65536, 0))
        self.assertIsNone(kernel._site_plan(np.array([2, 65536]), 65536, 4))

    def test_native_packet_bounds(self):
        if kernel._SITES is None:
            self.skipTest("portable gradient path")
        f = np.ones((32, 40), np.float32)
        x = np.zeros(16, np.float32)
        y = np.zeros_like(x)
        for p in (-1, f.size - 7, f.size):
            self.assertEqual(kernel._SITES(f, np.array([0, p], np.intp), x, y, *f.shape, 2), -1)
        self.assertEqual(kernel._SITES(f, np.array([0, f.size - 8], np.intp), x, y, *f.shape, 2), 1)
        self.assertFalse(np.any(x) or np.any(y))

    def test_gather_counts_means_and_variances(self):
        for n in (1, 17, 8191, 8192, 8193, 541003):
            a = self.rng.integers(0, 221, (720, 1024), dtype="B")
            ix = np.sort(self.rng.choice(a.size, n, replace=False).astype(np.intp))
            for raw, idx in ((a, ix), (a[:, ::-1], ix[::2])):
                scratch = np.empty_like(a, dtype="f")
                values, x, y = kernel.gather_core(raw, idx, scratch, 33, 57, 230)
                ref = (raw.astype("f") + 33).ravel()[idx]
                np.testing.assert_array_equal(values, ref)
                self.assertEqual((x, y), (np.sum(ref < 57), np.sum(ref < 230)))
                self.assertEqual(values.mean(), ref.mean())
                self.assertEqual(values.var(), ref.var())

    def test_dense_cores_preserve_every_selection_byte(self):
        all_codes = np.tile(np.arange(256, dtype=np.uint8), 2)
        selected = np.unpackbits(all_codes, bitorder="little").reshape(64, 64).astype(bool)
        z = self.rng.integers(0, 256, selected.shape, dtype=np.uint8)
        plan = kernel.prepare_core(selected)
        if kernel._COMPACT is not None:
            np.testing.assert_array_equal(plan.bits, all_codes)
            self.assertFalse(plan.bits.flags.writeable)
        for off, lo, hi in ((0, 0, 256), (0, 78, 174), (41, 158, 81), (255, 255, 256)):
            for view, count in ((z, z.size), (z[:, ::-1], z.size), (z, plan.size)):
                arena = np.full(count + 8, -1.0, dtype=np.float32)
                values, low, high = kernel.gather_core(view, plan, arena[:count], off, lo, hi)
                ref = view[selected].astype("f") + off
                np.testing.assert_array_equal(values, ref)
                self.assertEqual((low, high), (np.count_nonzero(ref < lo), np.count_nonzero(ref < hi)))
                self.assertTrue(np.all(arena[count:] == -1.0))
        with patch.object(kernel, "_COMPACT", None):
            values, a, b = kernel.gather_core(z, plan, np.empty_like(z, dtype="f"), 0, 43, 244)
            np.testing.assert_array_equal(values, z[selected])
            self.assertEqual((a, b), (np.sum(z[selected] < 43), np.sum(z[selected] < 244)))
            self.assertIsInstance(kernel.prepare_core(selected), np.ndarray)

    def test_compact_count_and_sparse_gate(self):
        for shape in ((64, 63), (65, 65), (1281, 1600)):
            self.assertIsInstance(kernel.prepare_core(np.ones(shape, bool)), np.ndarray)
        mask = np.zeros((256, 256), bool)
        mask[::4] = True
        np.testing.assert_array_equal(kernel.prepare_core(mask), np.flatnonzero(mask))
        if kernel._COMPACT is None:
            return
        mask[:] = True
        raw = self.rng.integers(0, 256, mask.shape, dtype=np.uint8)
        buf = np.full(raw.size + 8, -10.0, "f")
        for n in (0, 1, raw.size // 2, raw.size - 1, raw.size + 1):
            plan = kernel.prepare_core(mask)
            self.assertEqual(kernel._COMPACT(raw, plan.bits, buf, raw.size, n, 0, 1, 2), -1)
            self.assertTrue(np.all(buf[raw.size :] == -10.0))
            val, *_ = kernel.gather_core(raw, plan, buf, 0, 68, 120)
            np.testing.assert_array_equal(val, raw.ravel())

    def test_large_core_statistics_and_scratch_bounds(self):
        z = self.rng.integers(0, 211, (960, 1280), dtype=np.uint8)
        scratch = np.empty_like(z, dtype=np.float32)
        for density in (0.299, 0.308, 0.577, 0.998, 1.0):
            region = self.rng.random(z.shape) < density
            sel = kernel.prepare_core(region)
            values, x, y = kernel.gather_core(z, sel, scratch, 39, 126, 211)
            expected = z[region].astype("f") + 39
            np.testing.assert_array_equal(values, expected)
            self.assertEqual((x, y), (np.count_nonzero(expected < 126), np.count_nonzero(expected < 211)))
            self.assertEqual(values.mean(), expected.mean())
            self.assertEqual(values.var(), expected.var())

    def test_bad_index_never_passes_native_boundary(self):
        raw = np.arange(100, dtype=np.uint8).reshape(10, 10)
        idx = np.array([0, 100], dtype=np.intp)
        scratch = np.zeros(100, "f")
        if kernel._GATHER is not None:
            self.assertEqual(-1, kernel._GATHER(raw, idx, scratch, 100, 2, 0, 10, 40))
        with self.assertRaises(IndexError):
            kernel.gather_core(raw, idx, scratch, 0, 10, 40)

    def test_supported_crossings_with_extreme_values(self):
        # Exact equality includes behavior on both thresholds and the ratio
        # computed from each integer numerator/denominator in the fallback.
        for n in (1, 37, 2048, 26339, 65549):
            z = self.rng.integers(0, 256, (187, 271), dtype=np.uint8)
            z.ravel()[:6] = [0, 1, 127, 128, 254, 255]
            sites = [self.rng.integers(0, z.size, (n, 6), dtype=np.intp) for _ in range(2)]
            for s in sites:
                s[0] = np.arange(6)
            for bounds in ((1, 255), (127, 128), (20, 191)):
                for k, s in enumerate(sites):
                    value = kernel.crossing_counts(z, s, bounds, k)
                    if kernel._CROSSINGS is not None:
                        self.assertIsNotNone(value)
                actual = optimizer._boundary_scores(z, bounds, sites)
                with patch.object(kernel, "_CROSSINGS", None):
                    expected = optimizer._boundary_scores(z, bounds, sites)
                self.assertEqual(expected, actual)

    def test_crossings_are_checked_before_reads(self):
        z = np.arange(64, dtype=np.uint8).reshape(8, 8)
        sites = np.arange(6, dtype=np.intp)[None, :]
        for index in (-1, 64, 100000):
            for col in range(6):
                bad = sites.copy()
                bad[0, col] = index
                self.assertIsNone(kernel.crossing_counts(z, bad, (1, 24), 0))
        for bad in (sites.ravel(), sites[:, :3], sites[::-1, ::-1], sites.astype("f")):
            self.assertIsNone(kernel.crossing_counts(z, bad, (1, 24), 1))
        self.assertIsNone(kernel.crossing_counts(z.T, sites, (1, 24), 1))
        for pair in ((0, 10), (9, 9), (3, 256)):
            self.assertIsNone(kernel.crossing_counts(z, sites, pair, 0))

    def test_cumulative_nested_overlap(self):
        # Check every phase against a direct set union and XOR on the inner histogram.
        for _ in range(50):
            z = self.rng.integers(0, 256, (156, 193), dtype="B")
            a = self.rng.integers(15, 100, 3).tolist()
            b = self.rng.integers(135, 230, 3).tolist()
            pairs = list(zip(a, b))
            with patch.object(optimizer, "calculate_histogram_valley_thresholds", side_effect=pairs):
                cuts, drift, note = optimizer._nested_check(z, 0, (8, 126, 243))
            self.assertEqual(cuts, pairs[0])
            pad = min(z.shape) // 32
            inner = z[pad:-pad, pad:-pad]
            groups = [(inner >= lo).astype("B") + (inner >= hi) for lo, hi in pairs]
            ref = max(
                np.sum((m == k) ^ (groups[0] == k)) / np.sum((m == k) | (groups[0] == k))
                for m in groups
                for k in (0, 1, 2)
            )
            self.assertEqual(drift, ref)
            self.assertEqual(bool(note), drift > 0.35)

    def test_accelerated_and_portable_statistics(self):
        h, w = 384, 512
        raw = self.rng.integers(0, 241, (h, w), dtype="B")
        masks = [np.flatnonzero(v) for v in (raw < 40, (raw > 110) & (raw < 138), raw > 186)]
        small = [masks[0][:110], masks[2][:150]]
        edges = np.arange(0, raw.size, 11)
        ref = (
            (24.1, 132, 210.6),
            masks,
            small,
            edges,
            np.full(len(edges), 23.0, "f"),
            raw.ravel()[edges].astype("f"),
        )
        g = kernel._GridSearch(raw.shape)
        with patch.object(optimizer, "_nested_check", return_value=((68, 173), 0.02, "")):
            fast = optimizer._score_candidate(raw, 4, ref, g)
            with patch.object(kernel, "_GATHER", None), patch.object(kernel, "_SOBEL", None):
                portable = optimizer._score_candidate(raw, 4, ref, g)
        self.assertEqual(fast, portable)


if __name__ == "__main__":
    unittest.main()
