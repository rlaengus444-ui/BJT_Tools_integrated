"""Rotated field checks independent of proprietary data."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import evidence, filters, optimizer, recovery


def patterned_field():
    y, x = np.indices((238, 349))
    area = np.where(((x // 14 + y // 15) % 3) == 0, 164, 77).astype("f")
    area[(x % 53 - 23) ** 2 + (y % 67 - 24) ** 2 <= 22] = 10
    source = cv2.GaussianBlur(area, (0, 0), 0.92)
    return np.uint8(np.rint(np.clip(np.random.default_rng(122).normal(source, 4.1), 0, 255)))


class DirectionTest(unittest.TestCase):
    def test_rotations_and_reflections_keep_spatial_sites(self):
        for shape in ((27, 51), (120, 120), (120, 121), (119, 75)):
            a = np.arange(np.prod(shape)).reshape(shape)

            def picked(v):
                wh = np.flatnonzero(v % 3 != 0)
                ids = wh[evidence.spatial_sites(wh, v.shape, 117)]
                self.assertTrue(117 <= len(ids) <= 124)
                return np.sort(v.ravel()[ids])

            def crossings(v, axis):
                a, b = (v[:-1, :], v[1:, :]) if axis else (v[:, :-1], v[:, 1:])
                y, x = np.nonzero((a + b) % 5 != 0)
                ix = y * v.shape[1] + x
                use = evidence.spatial_sites(ix, v.shape, 137, axis)
                return np.sort(np.minimum(a[y[use], x[use]], b[y[use], x[use]]))

            for k in range(4):
                b = np.rot90(a, k)
                for v in (b, b[:, ::-1]):
                    np.testing.assert_array_equal(picked(a), picked(v))
                    for scan in (0, 1):
                        np.testing.assert_array_equal(crossings(a, scan), crossings(v, scan ^ (k % 2)))

    def test_raw_profiles_use_both_axes(self):
        a = patterned_field()
        for k in (0, 1, 2, 3):
            im = np.rot90(a, k).copy()
            h, w = im.shape
            probes, samples = optimizer._edge_probes(im, (11, 77, 164), 4.0)
            self.assertEqual(len(samples), 2)
            self.assertTrue(all(len(direction) > 64 for direction in samples))
            for s in [*probes, *samples]:
                self.assertTrue(np.all((s >= 0) & (s < h * w)))
                self.assertEqual(s.shape[1], 6)
            # Unsupported orientation cannot set the new bright boundary.
            self.assertIsNone(
                optimizer._upper_evidence(im, [samples[0], samples[1][:30]], (40, 148), (11, 77, 164), 0)
            )

    def test_display_rounding_cannot_change_winner(self):
        def trial(level, change):
            return dict(
                parts=[level] * 5,
                change=change,
                score=round(100 * level, 2),
                reason="",
                boundary=[level] * 2,
                strength=12,
                sharpen=0.8,
            )

        # The two weaker cases straddle a rounding boundary. The stronger
        # candidate must win both, even when both display the same hundredth.
        for weak in (0.909048, 0.909052):
            a, b = trial(weak, 8.0), trial(0.90912, 8.4)
            self.assertIs(min([a, b], key=optimizer._rank), b)
            optimizer._guard_scores({"test": [a, b]})
            self.assertIs(min([a, b], key=optimizer._rank), b)
            self.assertEqual(a["score"], round(100 * weak, 2))
        a, b = trial(0.8, 8.0), trial(0.8, 7.5)
        self.assertIs(min([a, b], key=optimizer._rank), b)

    def test_boundary_cutoff_uses_unrounded_score(self):
        def candidate(points):
            return dict(parts=[points / 100] * 5, score=round(points, 2), boundary=[0.8, 0.8], reason="")

        high, inside, outside = (candidate(v) for v in (90.002, 89.652, 89.651))
        optimizer._guard_scores({"test": [high, inside, outside]})
        self.assertFalse(inside["reason"])
        self.assertIn("0.35", outside["reason"])

    def test_same_field_reversed(self):
        a = patterned_field()
        baseline = None
        for view in (a, a[::-1, ::-1].copy()):
            z, refs, delta, method, report = optimizer.select_preprocessing(view, batch=True)
            json.dumps(report, ensure_ascii=False, allow_nan=False)
            self.assertNotEqual(method, filters.FALLBACK)
            record = optimizer.report_metadata(report, method)
            lo, hi = record["recovery"]["bounds"]
            labels = (z >= lo).astype("B") + (z >= hi)
            if baseline is None:
                baseline = labels, lo, hi
            else:
                self.assertEqual((lo, hi), baseline[1:])
                self.assertLessEqual(np.count_nonzero(baseline[0] != labels[::-1, ::-1]), 2)

    def test_allocator_alignment_cannot_change_precision_candidates(self):
        from unittest.mock import patch

        from semkit import kernel

        original = np.empty
        # Simulate every possible float32 start position of the allocator.
        for skip in range(16):

            def shifted(size, dtype):
                x = original(size + 32, dtype)
                start = (skip - x.ctypes.data // x.itemsize) % 16
                return x[start : start + size]

            with patch.object(kernel.np, "empty", shifted):
                workspace = kernel._GridSearch((71, 119))
            for i, plane in enumerate(workspace.buffers):
                self.assertEqual(plane.ctypes.data % 64, 0)
                self.assertTrue(plane.flags.c_contiguous)
                self.assertEqual(plane.shape, (71, 119))
                self.assertEqual(plane.dtype, np.float32)
                for other in workspace.buffers[:i]:
                    self.assertFalse(np.shares_memory(plane, other))

    def test_portrait_replays_fallback_and_regular_in_original_shape(self):
        from section_cases import generate
        from verify_fine import scene

        fields = (patterned_field(), generate("low_edge", 1)[0], scene("rotated", 1, 9537)[0])
        states = set()
        for raw in fields:
            with self.subTest(shape=raw.shape):
                self.assertGreater(raw.shape[1], raw.shape[0])
                z0, refs, shift, chosen, results = optimizer.select_preprocessing(raw, batch=True)
                meta = optimizer.report_metadata(results, chosen)
                states.add(chosen == filters.FALLBACK)

                def bounds(m):
                    return m["fallback_base"] if chosen == filters.FALLBACK else m["recovery"]["bounds"]

                # Non-contiguous, reversed stride, matching the same 90° rotation.
                view = np.rot90(raw)
                z, ref, delta, winner, diag = optimizer.select_preprocessing(view, batch=True)
                item = optimizer.report_metadata(diag, winner)
                self.assertEqual(chosen, winner)
                self.assertEqual(tuple(bounds(meta)), tuple(bounds(item)))
                self.assertTrue(item["balance"]["rotate_cw"])
                np.testing.assert_array_equal(z, np.rot90(z0))
                self.assertTrue(z.flags.c_contiguous)
                recipe = optimizer.FilterRecipe.capture(winner, item, ref, delta, bounds(item))
                np.testing.assert_array_equal(z, recipe.apply(view, lambda: None))
        self.assertEqual(states, {False, True})

    def test_portrait_slopes_map_back_to_source_axes(self):
        from semkit.results import _source_slopes

        b = dict(rotate_cw=True, x=6.1, y=-3.2)
        self.assertEqual(_source_slopes(b), (-3.2, -6.1))
        self.assertEqual(_source_slopes(dict(b, rotate_cw=False)), (6.1, -3.2))
        self.assertEqual(_source_slopes(dict(rotate_cw=True)), (None, None))
        self.assertEqual(b, dict(rotate_cw=True, x=6.1, y=-3.2))

    def test_upper_cut_requires_two_consistent_raw_halves(self):
        y, x = np.indices((192, 192))
        selected = np.uint8(126 + x % 24)
        raw = selected + 4
        a = recovery._profile_cut(raw, selected, 150, 126, (74, 204))
        self.assertEqual(a, 136)
        # One half points to a conflicting threshold, or the band contains only noise.
        raw[((x // 48 + y // 48) & 1) == 1] += 15
        self.assertIsNone(recovery._profile_cut(raw, selected, 150, 126, (74, 204)))
        self.assertIsNone(recovery._profile_cut(raw * 0, selected, 150, 126, (74, 204)))
        self.assertIsNone(recovery._profile_cut(raw[:5, :24], selected[:5, :24], 150, 126, (74, 204)))
        self.assertIsNone(recovery._profile_cut(raw, selected, 129, 126, (74, 204)))

    def test_check_does_not_override_manual_or_disabled(self):
        a = patterned_field()
        info = dict(target=121, gain=0.3, bias=0.65, support=1200)
        pair = (41, 151)
        for kw in ({"restore_details": False}, {"isolated": True}, {"second": True}, {"dark_rise": True}):
            alt = recovery._align_bright_cut(
                pair, (10, 77, 164), 0, 2.8, recovery.BoundaryOptions(**kw), info, a, a
            )
            self.assertEqual(alt, pair)


if __name__ == "__main__":
    unittest.main()
