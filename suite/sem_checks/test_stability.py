"""Failure recovery, report provenance, alignment and duplicate-score regression checks."""

import io
import sys
import tempfile
import unittest
from concurrent.futures import CancelledError, Future
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
from openpyxl import load_workbook
from PIL import Image

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
sys.path.insert(0, str(here.parent / "sources"))
from section_cases import sample
from semkit import filters, group, kernel, optimizer, reports, shading, storage, workers
from test_sem import make_cfg


class Stability(unittest.TestCase):
    def test_export_submit_error_is_delivered_once(self):
        ui, task, done = Mock(), Mock(), Mock()
        error = RuntimeError("cannot start worker")
        with patch.object(storage, "ThreadPoolExecutor") as factory:
            factory.return_value.submit.side_effect = error
            storage.run_export(ui, task, done)
            factory.return_value.shutdown.assert_called_once()
        task.assert_not_called()
        done.assert_called_once_with(error)
        ui.after.assert_not_called()

    def test_export_cancel_restores_state(self):
        ui, done = Mock(), Mock()
        ui.after.side_effect = lambda delay, func: func()
        cancelled = Future()
        cancelled.cancel()
        with patch.object(storage, "ThreadPoolExecutor") as factory:
            factory.return_value.submit.return_value = cancelled
            storage.run_export(ui, Mock(), done)
        done.assert_called_once()
        self.assertIsInstance(done.call_args.args[0], CancelledError)

    def test_partial_batch_start_releases_workers(self):
        with patch.object(group, "ThreadPoolExecutor") as factory:
            pool = factory.return_value
            pool.submit.side_effect = [Future(), RuntimeError("no worker")]
            with self.assertRaises(RuntimeError):
                group._start_pool(3)
            pool.shutdown.assert_called_once_with(wait=False, cancel_futures=True)
            self.assertTrue(pool.submit.call_args_list[0].args[0].__self__.is_set())

    def test_low_memory_does_not_reserve_or_decode(self):
        slots = workers._ImageSlots(2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one.png"
            Image.new("L", (400, 300)).save(path)
            with (
                patch.object(workers, "_free_mb", return_value=100),
                patch.object(workers, "_measure_group_file") as measure,
            ):
                with self.assertRaises(MemoryError):
                    slots.measure(path, None, {}, Event(), None)
                measure.assert_not_called()
                self.assertEqual((slots.reserved, slots.taken), (0, 0))
            with (
                patch.object(workers, "_free_mb", return_value=4096),
                patch.object(workers, "_measure_group_file", return_value=42),
            ):
                self.assertEqual(slots.measure(path, None, {}, Event(), None), 42)
                self.assertEqual((slots.reserved, slots.taken), (0, 0))

    def test_rotated_profiles(self):
        slopes = shading.source_coefficients
        fields = dict(model="planes", params=(90, 180, 3, 7, -2, -5), rotate_cw=True)
        self.assertEqual(slopes(fields)[:2], ("중간 -2 / 명부 -5", "중간 -3 / 명부 -7"))
        self.assertEqual(slopes(dict(model="strips", params=(0, 90, 180, 4, 9)))[1], "중간 4 / 명부 9")
        radial = dict(model="surface", params=(0, 0, 2, -1, 3), rotate_cw=True)
        self.assertEqual(slopes(radial)[:2], (-1, -2))
        self.assertIn("2차 계수 3", slopes(radial)[2])
        knee = dict(model="surface", params=(-1, 0.25, 0.11), rotate_cw=True)
        self.assertEqual(slopes(knee)[:2], (0, 0.11))
        self.assertIn("아래", slopes(knee)[2])
        self.assertEqual(shading.batch_coefficients(fields), "")

    def test_group_workbook_keeps_calibration_after_review(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "a.png"
            Image.fromarray(np.tile(np.repeat(np.uint8([15, 110, 200]), 40), (100, 1))).save(p)
            cfg = dict(make_cfg(None), cache_images=False)
            row = workers._measure_group_file(p, None, cfg, Event(), lambda n: None)
            text = shading.batch_coefficients(
                dict(model="planes", applied=True, params=(70, 124, 2, 4, 1, 3))
            )
            row = row._replace(calibration=text, label="검토 필요", approved=True, reviewable=True)
            out = p.with_suffix(".xlsx")
            reports.GroupReport([p], list("ABCDEFGHI"), cfg, {0: row}).write(out, False)
            book = load_workbook(io.BytesIO(out.read_bytes()))
            try:
                self.assertIn(text, [c.value for c in book.active[2]])
                self.assertTrue(book.active["F2"].value.startswith("검토 승인"))
            finally:
                book.close()


class ScoreSafety(unittest.TestCase):
    def test_common_epsilon_reuses_scores_but_not_records(self):
        gt = sample(0, 2, 2253, (192, 256), True)[0]
        raw = np.asarray([22, 90, 176], "B")[gt]
        self.assertEqual(filters._noise_sigma(raw), 0)
        progress = []
        with patch.object(optimizer, "_guided_steps", wraps=optimizer._guided_steps) as steps:
            _, _, _, _, out = optimizer._select_grid(raw, progress=progress.append, batch=True)
        self.assertEqual(steps.call_count, 1)
        self.assertEqual(progress, list(range(1, optimizer.GRID_SIZE + 1)))
        attempts = out[filters.GUIDED]["trials"]
        self.assertEqual(len(attempts), 72)
        for i, trial in enumerate(attempts):
            original = attempts[i % 18]
            self.assertEqual(trial, dict(original, strength=filters.GUIDE_LEVELS[i // 18]))
            if i >= 18:
                self.assertIsNot(trial, original)
                if "parts" in trial:
                    self.assertIsNot(trial["parts"], original["parts"])

    def test_unsupported_cpu_does_not_load_simd(self):
        with patch.object(kernel, "_AVX2", False):
            for load in (
                kernel._load_nlm,
                kernel._load_gauss5,
                kernel._load_sobel,
                kernel._load_gather,
                kernel._load_render,
            ):
                self.assertIsNone(load())

    @unittest.skipIf(kernel._GAUSS5 is None or kernel._SOBEL is None, "optional native components")
    def test_other_opencv_version_does_not_bypass_nlm_gate(self):
        with patch.object(cv2, "__version__", "test"), patch.object(kernel, "_NLM_KERNEL", None):
            self.assertIsNone(kernel._load_nlm())
            self.assertIsNotNone(kernel._load_gauss5())
            self.assertIsNotNone(kernel._load_sobel())

    def test_crop_widths_and_odd_tail(self):
        rng = np.random.default_rng(33)
        for width in (816, 848, 1096, 1168, 1176, 1200, 1279):
            with self.subTest(width=width):
                shape = 128, width
                raw = rng.integers(0, 229, shape, dtype="B")
                cache = kernel._GridSearch(shape)
                tmp, out, y = cache.buffers
                kernel.smooth_scores(raw, 25, tmp, out)
                expected = cv2.GaussianBlur(raw.astype("f") + 25, (5, 5), 0.85)
                np.testing.assert_array_equal(out, expected)
                xx = cv2.Sobel(out, -1, 1, 0, scale=0.125)
                yy = cv2.Sobel(out, -1, 0, 1, scale=0.125)
                idx = np.r_[0:65, np.arange(69, raw.size, 27), raw.size - 65 : raw.size].astype(np.intp)
                tmp[:] = xx
                y[:] = yy
                baseline = cv2.magnitude(tmp, y, tmp).ravel()[idx]
                result = kernel.gradient_at_edges(out, idx, tmp, y, cache)
                np.testing.assert_array_equal(result, baseline)
                if kernel._SITES and width % 8 == 0:
                    self.assertIsNotNone(cache.sites[3])
                elif width % 8:
                    self.assertIsNone(cache.sites)


if __name__ == "__main__":
    unittest.main()
