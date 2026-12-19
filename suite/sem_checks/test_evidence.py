"""Regression checks for the ×50 review path. No access to lab images or a Tk display needed."""

import sys
import tempfile
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent / "sources"))
from section_cases import generate, sample, suite
from semkit import filters, images, optimizer, preparation, recovery, reports, workers
from semkit.evidence import estimate_field, map_planes, provisional, unsupported_shadows
from semkit.shading import encode_field
from test_sem import make_cfg
from verify_sections import measure


def noop():
    pass


class FieldChecks(unittest.TestCase):
    def test_bounded_gain_and_shadow_endpoint(self):
        a = np.linspace(0, 270, 10000, dtype="f").reshape(100, 100)
        info = {}
        q = encode_field(a, info)
        self.assertEqual((q.min(), q.max()), (0, 255))
        self.assertTrue((np.diff(q.ravel().astype(int)) >= 0).all())
        self.assertAlmostEqual(info["scale"], 255 / 270)
        self.assertIsNone(encode_field(np.full_like(a, 315)))

    def test_tiny_and_constant_inputs(self):
        for val in (0, 128, 255):
            for shape in ((4, 300), (97, 140), (316, 320)):
                a = np.full(shape, val, "B")
                self.assertIsNone(estimate_field(a, noop))
                self.assertIsNone(provisional(a, 0, noop))

    def test_composition_is_not_lighting(self):
        for tag in ("change", "low_change", "low_change_dark"):
            for i in (0, 1, 2):
                a, _ = generate(tag, i)
                self.assertIsNone(estimate_field(a, noop))

    def test_reject_scattered_shadows_not_interiors(self):
        z = np.full((240, 320), 30, "B")
        z[2::8, 1::8] = 0
        self.assertTrue(unsupported_shadows(z, z, 10, (3, 30, 80), 10))
        z[:] = 30
        z[32:104, 160:200] = 0
        self.assertFalse(unsupported_shadows(z, z, 10, (3, 30, 80), 10))
        self.assertFalse(unsupported_shadows(z, z, 10, (3, 30, 80), 0))

    def test_edge_profile_and_rare_si(self):
        for scene in ("low_edge_dark", "low_edge", "rare", "rare_dark"):
            a, gt = generate(scene, 0)
            labels, row = measure(a)
            p = np.bincount(labels.ravel(), minlength=3)
            q = np.bincount(gt.ravel(), minlength=3)
            self.assertLess(100 * np.max(abs(p - q)) / gt.size, 1.8, scene)
            if scene == "rare":
                self.assertEqual(row["state"], "hold")
                self.assertGreater(p[2], 100)

    def test_bright_edge_overflow_and_faint_shadow(self):
        for scene, site in ((13, 1), (8, 0)):
            gt, a, _ = sample(scene, site, *suite("audit")[:3])
            labels, row = measure(a)
            self.assertNotEqual(row["state"], "ok")
            self.assertLess(abs(np.mean(labels == 0) - np.mean(gt == 0)), 0.01)
            if scene == 13:
                self.assertEqual(np.count_nonzero(labels == 0), 0)

    def test_new_estimates_remain_cancellable(self):
        a, _ = generate("low_edge_dark", 0)

        def stop():
            raise CancelledError()

        for fn, args in [
            (estimate_field, (a,)),
            (provisional, (a, 5)),
            (map_planes, (a, (50, 90, 0, 0, 8, 9))),
        ]:
            with self.assertRaises(CancelledError):
                fn(*args, stop)


class Workflow(unittest.TestCase):
    def test_manual_boundary_options_keep_control(self):
        a = np.zeros((240, 320), "B")
        b = (35, 124)
        refs = (16, 70, 140)
        proof = dict(target=110, gain=0.45, support=650, bias=0.75)
        for cfg in [
            dict(dark_rise=True),
            dict(second=True),
            dict(isolated=True),
            dict(restore_details=False),
        ]:
            opts = recovery.BoundaryOptions(**cfg)
            self.assertEqual(recovery._align_bright_cut(b, refs, 0, 3.5, opts, proof, a, a), b)
        self.assertEqual(
            recovery._align_bright_cut(b, refs, 0, 3.5, recovery.BoundaryOptions(), proof, a, a), (35, 110)
        )

    def test_batch_single_and_deferred_match_noncontiguous_roi(self):
        a, _ = generate("low_edge", 1)
        roi = (11, 5, a.shape[1] - 14, a.shape[0] - 12)
        event = Event()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "완만한 가장자리.png"
            Image.fromarray(a).save(path)
            source = images.load_image_preserve_depth(path)
            for balance in (False, True):
                cfg = dict(
                    make_cfg(None), kind=filters.BEST, whole=False, cache_images=False, balance=balance
                )
                request = preparation.Request(
                    roi, filters.BEST, None, None, None, balance, cfg["options"], True
                )
                single = preparation.prepare_preview(source, request, event, [0])
                group = workers._measure_group_file(path, roi, cfg, event, lambda n: None)
                self.assertEqual(single.winner, group.picture.recipe.method)
                self.assertEqual(single.thresholds, group.bounds)
                self.assertEqual(int(single.histogram.sum()), (roi[2] - roi[0]) * (roi[3] - roi[1]))
                self.assertEqual(group.picture.recipe.field is not None, balance)
                with patch.object(optimizer, "select_preprocessing", side_effect=AssertionError):
                    y = np.s_[roi[1] : roi[3], roi[0] : roi[2]]
                    z = group.picture.recipe.apply(a[y].copy(), noop)
                np.testing.assert_array_equal(z, images.raw_to_gray_native(single.processed)[y])
                if single.winner == filters.FALLBACK:
                    self.assertFalse(group.reviewable)
                    self.assertFalse(reports.group_approved(group._replace(approved=True)))
                    self.assertIsNotNone(group.percentages)

    def test_held_blur_uses_measured_ridges_and_cannot_enter_mean(self):
        from semkit.storage import ImageCache
        from verify_fine import scene

        a, truth, thin, _ = scene("rotated", 1, 9537)
        event = Event()
        src = images.ImageData(a, 8, 1, 255, a, "")
        req = preparation.Request(
            None, filters.BEST, None, None, None, True, recovery.BoundaryOptions(), True
        )
        preview = preparation.prepare_preview(src, req, event, [0])
        self.assertEqual(preview.winner, filters.FALLBACK)
        info = optimizer.report_metadata(preview.reports, preview.winner)["provisional"]
        self.assertGreaterEqual(info["width"], recovery.BLUR_WIDTH_PX)
        self.assertGreater(info["ridge_pixels"], 0)
        record = optimizer.recovery_record(preview.reports, preview.winner)
        self.assertTrue(record["ridge_only"])
        self.assertIn("복원 전 경계 유지", preview.note)
        self.assertEqual(record["bounds"], preview.thresholds)
        self.assertEqual(record["before"][0], record["after"][0])
        self.assertAlmostEqual(
            (record["after"][2] - record["before"][2]) * a.size / 100, info["ridge_pixels"]
        )
        z = images.raw_to_gray_native(preview.processed)
        cut = preview.thresholds[1]
        self.assertGreater((z[thin] >= cut).mean(), 0.20)
        params = tuple(info[k] for k in ("sigma", "ratio", "shift"))
        base = optimizer.replay_provisional(a, params, noop)
        added = (z >= cut) & (base < cut)
        self.assertEqual(int(added.sum()), info["ridge_pixels"])
        self.assertGreater((truth[added] == 2).mean(), 0.85)
        for opt in (
            dict(restore_details=False),
            dict(second=True),
            dict(dark_rise=True),
            dict(isolated=True),
        ):
            unchanged = recovery.restore_review_ridges(
                a, base, preview.thresholds, info.copy(), recovery.BoundaryOptions(**opt), noop
            )
            np.testing.assert_array_equal(base, unchanged)
        cache = ImageCache()
        self.addCleanup(cache.close)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "선택 보류.png"
            Image.fromarray(a).save(path)
            cfg = dict(make_cfg(cache), kind=filters.BEST, cache_images=False)
            group = workers._measure_group_file(path, None, cfg, event, lambda _: None)
            self.assertEqual(group.bounds, preview.thresholds)
            self.assertIn("미세 Si", group.label)
            self.assertFalse(group.reviewable)
            self.assertFalse(reports.group_approved(group._replace(approved=True)))
            with patch.object(workers, "select_preprocessing", side_effect=AssertionError):
                png = group.picture.materialize(path, cfg, cache, event)
                with Image.open(png) as result:
                    img = np.asarray(result.convert("L"))
                np.testing.assert_array_equal(img == 255, z >= cut)
                np.testing.assert_array_equal(img == 0, z < preview.thresholds[0])

    def test_balance_switch_protects_unmodified_source(self):
        a, _ = generate("low_tilt_trace", 1)
        pristine = a.copy()
        with patch.object(optimizer, "estimate_field", side_effect=AssertionError):
            _, _, _, w, r = optimizer.select_preprocessing(a, batch=True, balance=False)
        self.assertFalse(optimizer.report_metadata(r, w)["balance"]["applied"])
        np.testing.assert_array_equal(a, pristine)
