"""Offline, non-destructive regression tests. Run with python -m unittest discover -s tests."""

import io
import sys
import tempfile
import threading
import unittest
import zipfile
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from openpyxl import Workbook, load_workbook
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import (
    filters,
    images,
    kernel,
    measurement,
    recovery,
    reports,
    storage,
    thresholds,
    workers,
)
from semkit.optimizer import select_preprocessing


def make_cfg(cache):
    return dict(
        whole=True,
        footer=False,
        crop=False,
        kind="끔",
        measure=True,
        balance=True,
        amount=None,
        passes=None,
        strength=None,
        white=False,
        gray=False,
        radius=3,
        options=recovery.BoundaryOptions(),
        names=["C", "SiC", "Si"],
        colors=[(0, 0, 0), (128, 128, 128), (255, 255, 255)],
        cache=cache,
    )


def scene():
    return np.tile(np.repeat(np.uint8([24, 110, 205]), 80), (150, 1))


class GridAccelerationTests(unittest.TestCase):
    @unittest.skipIf(kernel._NLM_KERNEL is None, "Windows AVX2 optional kernel")
    def test_all_nlm_strengths_and_tile_edges(self):
        rng = np.random.default_rng(208)
        y, x = np.indices((265, 277))
        examples = [
            np.full((256, 256), 255, np.uint8),
            np.uint8((x // 12 + y // 22) % 2 * 255),
            np.uint8(np.clip(x * 0.55 + 45 + rng.normal(0, 6, x.shape), 0, 255))[1:, 4:-2],
            rng.integers(0, 256, (302, 547), np.uint8)[:, 1::2],
        ]
        for a in examples:
            bank = kernel.fused_nlm(a, lambda: None)
            self.assertIsNotNone(bank)
            for index, level in enumerate((4, 6, 8, 10, 12)):
                ref = cv2.fastNlMeansDenoising(a, None, level, 7, 15)
                np.testing.assert_array_equal(bank[index], ref)

    @unittest.skipIf(kernel._NLM_KERNEL is None, "Windows AVX2 optional kernel")
    def test_nlm_cancellation_and_interleaved_jobs(self):
        a = np.random.default_rng(64).integers(45, 90, (270, 270), np.uint8)
        trigger = unittest.mock.Mock(side_effect=[None, CancelledError()])
        with self.assertRaises(CancelledError):
            kernel.fused_nlm(a, trigger)
        with ThreadPoolExecutor(2) as pool:
            rows = list(pool.map(lambda v: kernel.fused_nlm(v, lambda: None), [a, a[::-1]]))
        np.testing.assert_array_equal(rows[0], rows[1][:, ::-1])

    def test_grid_fallback_is_exact(self):
        a = np.random.default_rng(79).integers(70, 170, (259, 263), np.uint8)
        with patch.object(kernel, "_NLM_KERNEL", None):
            self.assertIsNone(kernel.fused_nlm(a, lambda: None))
        self.assertIsNone(kernel.fused_nlm(a[:3], lambda: None))
        self.assertIsNone(kernel.fused_nlm(np.zeros((5, 70000), np.uint8), lambda: None))
        self.assertIsNone(kernel.fused_nlm(a.astype(np.uint16), lambda: None))
        b = filters._boost_planes(a)
        for planes in (b, tuple(p[:, :256] for p in b), tuple(p[:256, :256].copy() for p in b)):
            for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                work = np.empty_like(planes[0])
                expected = kernel.render_candidate(planes, alpha)
                np.testing.assert_array_equal(kernel._render_grid(planes, alpha, work), expected)
                with patch.object(kernel, "_RENDER", None):
                    np.testing.assert_array_equal(kernel._render_grid(planes, alpha, work), expected)

    def test_reuse_guide_terms(self):
        a = np.random.default_rng(201).integers(14, 255, (251, 302), np.uint8)
        start = filters._guide_start(a, 2.0)
        for strength in filters.GUIDE_LEVELS:
            for x, y in zip(
                filters._guided_steps(a, 6, strength, 3, start=start),
                filters._guided_steps(a, 6, strength, 3),
                strict=True,
            ):
                np.testing.assert_array_equal(x, y)

    def test_replay_grid_matches_without_acceleration(self):
        rng = np.random.default_rng(11)
        a = np.clip(np.tile(scene(), (2, 2)).astype(int) + rng.integers(-7, 8, (300, 480)), 0, 255).astype(
            np.uint8
        )
        fast = select_preprocessing(a, batch=True)
        with patch.object(kernel, "_RENDER", None), patch.object(kernel, "_NLM_KERNEL", None):
            original = select_preprocessing(a, batch=True)
        self.assertNotEqual(fast[3], filters.FALLBACK)
        np.testing.assert_array_equal(fast[0], original[0])
        self.assertEqual(fast[1:4], original[1:4])
        for kind in filters.SHORT:
            self.assertEqual(fast[4][kind]["trials"], original[4][kind]["trials"])


class DifficultFields(unittest.TestCase):
    def test_separate_only_supported_modes(self):
        grid = np.indices((400, 400)).sum(0) // 23 % 2
        for mid, high, initial, expected in ((139, 148, (128, 135), (128, 143)), (8, 36, (9, 32), (4, 22))):
            a = np.where(grid, mid, high).astype(np.uint8)
            pair, note = filters.guard_unresolved_modes(a, a, initial, lambda: None)
            self.assertEqual(pair, expected)
            self.assertTrue(note)

    def test_no_forced_split(self):
        a = np.full((400, 400), 139, np.uint8)
        initial = (128, 135)
        for n in (0, 200):
            a[:n] = 148
            self.assertEqual(filters.guard_unresolved_modes(a, a, initial, lambda: None), (initial, ""))
            self.assertIsNone(filters._deferred_field(a, lambda: None))

    def test_alternate_strips_and_balance_switch(self):
        y, x = np.indices((400, 400))
        a = np.rint(17 + y * 0.04 + 33 * (x // 25 % 2)).astype(np.uint8)
        a[80:120] = 21  # one strip lacks a second phase
        m = filters._deferred_field(a, lambda: None)
        self.assertEqual(m["inliers"], 9)
        b = filters._map_deferred_field(a, m["params"], lambda: None)
        self.assertLessEqual(abs(float(b[:40].mean()) - b[-40:].mean()), 0.5)
        self.assertIsNone(filters.refine_deferred(a, a, (20, 48), False, lambda: None)[-1])
        a[200:240] = 28
        self.assertIsNone(filters._deferred_field(a, lambda: None))

    def test_blur_guard_is_conditional(self):
        initial = (22, 154)

        def check(pair=initial, width=3.6, **opts):
            return recovery._guard_wide_middle(
                pair, (10, 110, 180), 5, width, recovery.BoundaryOptions(**opts)
            )

        self.assertEqual(check(), (50, 143))  # 148.5 rounds to even before subtracting the offset.
        self.assertEqual(check(width=2.9), initial)
        self.assertEqual(check((22, 140)), (22, 140))
        for cfg in (
            dict(restore_details=False),
            dict(second=True),
            dict(dark_rise=True),
            dict(isolated=True),
        ):
            self.assertEqual(check(**cfg), initial)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        self.source = self.d / "원본.png"
        Image.fromarray(scene()).save(self.source)
        self.cache = storage.ImageCache()
        self.addCleanup(self.cache.close)
        self.cfg = make_cfg(self.cache)

    def test_two_peak_warning_and_manual_filter(self):
        raw = np.tile(np.repeat(np.uint8([99, 188]), 100), (160, 1))
        self.assertIsNone(filters._phase_reference(raw))
        z, refs, off = filters.auto_prepare(raw)
        self.assertEqual(refs, (None, 99, 188))
        self.assertEqual(off, 99)
        self.assertTrue(np.array_equal(z + off, raw))
        note, evidence = filters.fallback_evidence(raw, raw, 1, False, lambda: None)
        self.assertEqual(evidence, (None, 99, 188))
        self.assertIn("C 분율", note)
        Image.fromarray(raw).save(self.source)
        cfg = dict(self.cfg, kind=filters.PHASE_NAME, strength=8, amount=0.8)
        row = workers._measure_group_file(self.source, None, cfg, threading.Event(), lambda n: None)
        self.assertIn("두 상", row[0])
        self.assertNotIn("노이즈만", row[3])
        self.assertAlmostEqual(sum(row[1]), 100)

    def test_review_uses_unshifted_bounds(self):
        refs = (48, 115, 199)
        self.assertFalse(filters.reference_warning(refs, (42, 117), 40))
        self.assertIn("검토 필요", filters.reference_warning(refs, (42, 117), 0))
        self.assertIn("경계 근접", filters.reference_warning(refs, (10, 117), 40))
        with (
            patch.object(workers, "_manual_filter", return_value=(scene(), refs, 40, None)),
            patch.object(workers, "_correct_boundaries", return_value=((42, 117), "")),
        ):
            cfg = dict(self.cfg, kind=filters.PHASE_NAME, strength=8, amount=0.8)
            row = workers._measure_group_file(self.source, None, cfg, threading.Event(), lambda n: None)
            self.assertEqual(row[0], "완료")

    def test_transient_and_permanent_write_lock(self):
        target = self.d / "lock.xlsx"
        target.write_bytes(b"original")
        real = storage.os.replace

        def brief(src, dest):
            if replace.call_count == 1:
                raise PermissionError("busy")
            return real(src, dest)

        with (
            patch.object(storage.time, "sleep"),
            patch.object(storage.os, "replace", side_effect=brief) as replace,
        ):
            storage.commit_book(Workbook(), target, [])
            self.assertEqual(replace.call_count, 2)
        before = target.read_bytes()
        with (
            patch.object(storage.time, "sleep"),
            patch.object(storage.os, "replace", side_effect=PermissionError),
        ):
            with self.assertRaises(PermissionError):
                storage.commit_book(Workbook(), target, [])
        self.assertEqual(before, target.read_bytes())
        self.assertFalse(list(self.d.glob(".sem-*")))

    def test_saturating_replay(self):
        from semkit.optimizer import _subtract_offset

        z = np.array([[0, 1, 2, 13, 255]], np.uint8)
        np.testing.assert_array_equal(_subtract_offset(z, 2), [[0, 0, 0, 11, 253]])
        with self.assertRaises(ValueError):
            _subtract_offset(z, 256)

    def test_gray_pairs_protect_nearby_fragments(self):
        a = np.full((42, 44), 2, np.uint16)
        a[6, 6:8] = a[6, 10:17] = 3
        a[15, 13] = a[15, 16] = 3
        a[28, 6:8] = a[18, 25] = a[19, 26] = 3
        a[21, 6] = 1
        a[23, 6:8] = 3
        a[1, 23:25] = 3
        b = measurement.apply_gray_mask_to_labels(a, 3, pairs=True)
        expected = a.copy()
        expected[28, 6:8] = expected[18, 25] = expected[19, 26] = 2
        np.testing.assert_array_equal(b, expected)
        self.assertEqual(measurement.apply_gray_mask_to_labels(a, 1, pairs=True)[18, 25], 2)

    def test_high_depth_tiff_range(self):
        for limit in (4095, 16383, 65535):
            raw = (scene().astype(np.uint32) * (limit + 1) // 256).astype(np.uint16)
            p = self.d / "gray.tif"
            Image.fromarray(raw).save(p)
            frame = images.load_image_preserve_depth(p)
            self.assertEqual((frame.bit_depth, frame.max_value), (16, limit))
            np.testing.assert_array_equal(frame.array, raw)
            row = workers._measure_group_file(p, None, self.cfg, threading.Event(), lambda n: None)
            np.testing.assert_allclose(row[1], [100 / 3] * 3)
            if limit < 65535:
                self.assertIn("추정", row[0])
        raw = np.full((125, 180), 2300, np.uint16)
        Image.fromarray(raw).save(p, tiffinfo={281: 16383})
        self.assertEqual(images.load_image_preserve_depth(p).max_value, 16383)
        self.assertEqual(images._tiff_range({281: 4095}, 9300)[0], 16383)
        with patch.object(workers, "_correct_boundaries", return_value=(None, "")):
            with self.assertRaisesRegex(ValueError, "자동 경계 없음"):
                workers._measure_group_file(p, None, self.cfg, threading.Event(), lambda n: None)

    def test_multipage_requires_page_selection(self):
        p = self.d / "stack.tiff"
        Image.fromarray(scene()).save(p, save_all=True, append_images=[Image.fromarray(255 - scene())])
        with self.assertRaisesRegex(ValueError, "다중 페이지"):
            images.load_image_preserve_depth(p)

    def test_cached_rgb(self):
        rgb = np.dstack([scene(), scene(), 255 - scene()])
        im = images.ImageData(rgb, 8, 3, 255, rgb, "test")
        self.assertIs(images.raw_to_gray_native(im), images.raw_to_gray_native(im))

    def test_caption_rounded_resolution(self):
        a = np.full((820, 1024), 125, np.uint8)
        a[705:] = 0
        self.assertIsNone(images._material_footer(a))
        a[781:795, 40:300] = a[781:795, 690:900] = 250
        self.assertEqual(images._material_footer(a), 768)

    def test_group_schema_and_png_anchors(self):
        base = workers._measure_group_file(self.source, None, self.cfg, threading.Event(), lambda n: None)
        row = (*base[:7], "크롭 8px", "고명도 보조")
        for crop in (False, True):
            for attach in (False, True):
                with self.subTest(crop=crop, attach=attach):
                    cfg = dict(self.cfg, crop=crop)
                    paths = [self.source, self.d / "실패.png", self.d / "대기.png", self.d / "마지막.png"]
                    data = {0: row, 1: ("건너뜀", None, None, ""), 3: row}
                    rep = reports.GroupReport(paths, list("ABCDEFGHI"), cfg, data)
                    p = self.d / f"{crop}-{attach}.xlsx"
                    rep.write(p, attach)
                    book = load_workbook(io.BytesIO(p.read_bytes()))
                    sheet = book.active
                    self.assertIn("기공", sheet["C1"].comment.text)
                    header = [c.value for c in sheet[1]]
                    self.assertEqual(
                        header[12:],
                        ["분석 결과 이미지"] * attach + ["검은 외곽 자동 크롭"] * crop + ["추정 근거"],
                    )
                    for r in (2, 5):
                        self.assertEqual(sheet.cell(r, len(header)).value, row[8])
                        if crop:
                            self.assertEqual(sheet.cell(r, len(header) - 1).value, row[7])
                        if attach:
                            self.assertIsNone(sheet.cell(r, 13).value)
                        self.assertAlmostEqual(sum(sheet.cell(r, c).value for c in (3, 4, 5)), 100)
                    for r in (3, 4):
                        self.assertIsNone(sheet.cell(r, len(header)).value)
                    self.assertGreaterEqual(sheet.column_dimensions[sheet[1][-1].column_letter].width, 30)
                    self.assertEqual(
                        [(im.anchor._from.col, im.anchor._from.row) for im in sheet._images],
                        [(12, 1), (12, 4)] if attach else [],
                    )
                    self.assertEqual(sheet.auto_filter.ref, f"A1:{sheet[1][-1].column_letter}5")
                    self.assertEqual(sheet["B7"].value, "Mean")
                    self.assertEqual(sheet["B8"].value, "Std")
                    self.assertAlmostEqual(sheet["C7"].value, row[1][0])
                    self.assertEqual(sheet["C8"].value, 0.0)
                    book.close()

    def test_summary_retains_unrounded_percentages_and_row_names(self):
        source_values = [1.0049, 1.0149, 1.0001]
        rows = []
        for i, x in enumerate(source_values):
            names = ["C", "SiC", "Si"] if i != 1 else ["카본", "SiC", "Si"]
            rows.append(
                {
                    "파일 제목": f"0{i}.png",
                    "__names": names,
                    "__quality": "구간 일치",
                    "__percent_1": x,
                    "__percent_2": 60.0,
                    "__percent_3": 40.0 - x,
                    "__settings": [False, "근거", False, " / ".join(names)],
                    "__input": [None] * 11,
                    "__balance": [None] * 10,
                    "__recovery": [None] * 14,
                    "__fit": [None] * 3,
                    "__png": self.cache.put(scene()),
                }
            )
        writer = reports.PercentReport(rows[0]["__names"])
        self.assertIsNone(reports.snapshot_summary(rows[:1]).rows[1][1])
        for attach in (False, True):
            target = self.d / f"summary{attach}.xlsx"
            writer._write_area_percent_xlsx(target, rows, attach)
            book = load_workbook(io.BytesIO(target.read_bytes()))
            sheet = book.active
            self.assertEqual(sheet["B1"].value, "어두운 상(%)")
            self.assertEqual(sheet["B2"].number_format, "0.000")
            self.assertAlmostEqual(sheet["B2"].value, source_values[0], 12)
            self.assertAlmostEqual(sheet["B6"].value, np.mean(source_values), 12)
            self.assertAlmostEqual(sheet["B7"].value, np.std(source_values, ddof=1), 12)
            self.assertEqual(book["분석 조건"].cell(3, 43).value, "카본 / SiC / Si")
            if attach:
                self.assertEqual(sheet["E2"].value, "첨부됨")
            book.close()

        rows[-1]["__quality"] = "검토 필요"
        target = self.d / "mixed.xlsx"
        writer._write_area_percent_xlsx(target, rows)
        wb = load_workbook(io.BytesIO(target.read_bytes()))
        try:
            self.assertAlmostEqual(wb.active["B6"].value, np.mean(source_values[:2]), 12)
            self.assertAlmostEqual(wb.active["B7"].value, np.std(source_values[:2], ddof=1), 12)
            self.assertAlmostEqual(wb.active["B8"].value, np.mean(source_values), 12)
            self.assertIn("기본 제외", wb.active["E4"].value)
        finally:
            wb.close()

        rows[-1]["__approved"] = True
        writer._write_area_percent_xlsx(target, rows)
        wb = load_workbook(io.BytesIO(target.read_bytes()))
        try:
            self.assertAlmostEqual(wb.active["B6"].value, np.mean(source_values), 12)
            self.assertIn("검토 승인 · 검토 필요", wb.active["E4"].value)
            self.assertIn("검토 필요 → 검토 승인", wb["분석 조건"][4][-1].value)
        finally:
            wb.close()

    def test_review_is_explicit_and_fails_closed(self):
        row = dict(__quality="경계 근접")
        self.assertFalse(reports.include_snapshot(row))
        row["__approved"] = True
        self.assertTrue(reports.include_snapshot(row))
        for flag in (
            dict(__failed=True),
            dict(__default_bounds=True),
            dict(__selection=(filters.FALLBACK, {}, True)),
        ):
            self.assertFalse(reports.can_review(row | flag))
            self.assertFalse(reports.include_snapshot(row | flag))

    def test_reviewed_batch_preserves_reason(self):
        base = workers._measure_group_file(self.source, None, self.cfg, threading.Event(), lambda _: None)
        pending = base._replace(label="검토 필요 · 위치별 밝기 보정", reviewable=True)
        approved = pending._replace(approved=True)
        blocked = pending._replace(label="검토 필요 · 기본 경계 사용", reviewable=False, approved=True)
        rows = {0: approved, 1: pending, 2: blocked}
        self.assertEqual(reports.group_summary(rows, 3).count, 1)
        self.assertEqual(reports.group_summary({0: pending}, 1).count, 0)
        text = reports.group_values(0, [self.source], rows)[5]
        self.assertIn("검토 승인", text)
        self.assertIn("위치별 밝기 보정", text)
        self.assertFalse(reports.group_approved(blocked))

    def test_best_attachment_reuses_only_winner(self):
        cfg = dict(self.cfg, kind=filters.BEST, whole=False, cache_images=False, white=True, gray=True)
        event = threading.Event()
        for raw in (scene(), np.full_like(scene(), 117)):
            Image.fromarray(raw).save(self.source)
            args = self.source, (2, 3, 233, 129)
            row = workers._measure_group_file(*args, cfg, event, lambda _: None)
            immediate = workers._measure_group_file(
                *args, dict(cfg, cache_images=True), event, lambda _: None
            )
            self.assertIsNotNone(row.picture.recipe)
            if raw.min() == 117:
                self.assertEqual(row.picture.recipe.method, filters.FALLBACK)
                self.assertFalse(row.reviewable)
            with patch.object(workers, "select_preprocessing", side_effect=AssertionError):
                png = row.picture.materialize(self.source, cfg, self.cache, event)
                self.assertEqual(png.read_bytes(), immediate.picture.read_bytes())
                raw[0, 0] += 1
                Image.fromarray(raw).save(self.source)
                with self.assertRaisesRegex(ValueError, "일치하지"):
                    row.picture.materialize(self.source, cfg, self.cache, event)

    def test_batch_review_validates_source_with_or_without_png(self):
        event = threading.Event()
        for attach in (False, True):
            cfg = dict(self.cfg, cache_images=attach)
            Image.fromarray(scene()).save(self.source)
            row = workers._measure_group_file(self.source, None, cfg, event, lambda _: None)
            original, result = workers.comparison_images(self.source, row, cfg, event)
            self.assertEqual(original.size, result.size)
            Image.fromarray(255 - scene()).save(self.source)
            with self.assertRaisesRegex(ValueError, "일치하지"):
                workers.comparison_images(self.source, row, cfg, event)

    def test_recipe_includes_balance_and_restoration(self):
        from semkit import optimizer

        raw = scene()
        raw[:, 10:80] = 110  # leave a supported dark core and two dominant peaks

        def check():
            pass

        for strength in (None, 0.75):
            field = dict(model="gain", x=0.06, y=-0.03, applied=True, strength=strength)
            mapped = (
                filters._apply_field(raw, field, check)
                if strength is None
                else filters._rebalance(raw, field, strength, check)
            )[0]
            refs, bounds = (24, 110, 205), (60, 150)
            for mode, h in (
                (filters.GUIDED, 0.25),
                (filters.BILATERAL, 20),
                (filters.NLM, 8),
                (filters.PHASE_NAME, 8),
            ):
                item = dict(
                    balance=field,
                    noise_sigma=4,
                    strength=h,
                    iterations=2,
                    sharpen=0.6,
                    peak_limit=255,
                    offset=1,
                    recovery=dict(applied=True),
                )
                recipe = optimizer.FilterRecipe.capture(mode, item, refs, 1, bounds)
                z = optimizer._replay_candidate(mapped, mode, item, 4, check, 255)
                expected = recovery._restore_blurred(mapped, z, refs, 4, 1, bounds, check)
                np.testing.assert_array_equal(recipe.apply(raw, check), expected)

    def test_renderer_half_steps_identical(self):
        from semkit.kernel import render_candidate

        n = np.tile(np.arange(255, dtype=np.float32) + 0.5, (9, 1))
        planes = (n, np.zeros_like(n), np.zeros_like(n), np.full_like(n, 255))
        np.testing.assert_array_equal(
            render_candidate(planes, 1.0), kernel._GridSearch(n.shape).render(planes, 1.0)
        )
        np.testing.assert_array_equal(render_candidate(planes, 1.0), filters._render_planes(planes, 1.0))

    def test_native_preview_and_invalid_values(self):
        raw = np.array([[86, 106, 126]], np.uint8)
        rgb = np.repeat(raw[..., None], 3, axis=2)
        for a in (raw, rgb):
            np.testing.assert_array_equal(images.make_preview_rgb8(a, 255), rgb)
        arr16 = np.arange(1024, dtype=np.uint16).reshape(32, 32) * 31
        p = self.d / "sample.tiff"
        Image.fromarray(arr16).save(p)
        fr = images.load_image_preserve_depth(p)
        np.testing.assert_array_equal(fr.array, arr16)
        self.assertEqual(fr.bit_depth, 16)
        self.assertEqual(fr.preview_rgb8.dtype, np.uint8)
        for val in (np.nan, np.inf, -np.inf):
            frame = arr16.astype(np.float32)
            frame[1, 2] = val
            Image.fromarray(frame).save(p)
            with self.assertRaisesRegex(ValueError, "NaN"):
                images.load_image_preserve_depth(p)
        p.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "빈 이미지"):
            images.load_image_preserve_depth(p)

    def test_scaled_caption_and_plain_background(self):
        for h in (512, 1024, 2048):
            w = h * 5 // 4
            a = np.full((h, w), 130, np.uint8)
            y = h * 15 // 16
            a[y - h // 20 :] = 0
            self.assertIsNone(images._material_footer(a))
            a[y + h // 64 : y + h // 32, w // 8 : w // 4] = 255
            a[y + h // 64 : y + h // 32, w * 5 // 8 : w * 6 // 8] = 255
            self.assertEqual(images._material_footer(a), y)
            fr = images.ImageData(a, 8, 1, 255, a, "test")
            self.assertEqual(images._plan_roi(fr, None, True, False)[0][-1], y)

    def test_area_and_pair_rules(self):
        a = np.full((40, 40), 120, np.uint8)
        a[2, 2] = 15
        a[10:12, 10:12] = 15
        a[25, 24:26] = 240
        fr = images.ImageData(a, 8, 1, 255, a, "test")
        _, lab, results = measurement.analyze_threshold(fr, 60, 175, 2, use_gray_mask=True, gray_pairs=True)
        self.assertEqual(results[0].pixels, 4)
        self.assertEqual(lab[25, 25], 2)
        self.assertIn("2픽셀", results[1].rule)

    def test_preference_corruption_and_independent_writes(self):
        from semkit.config import RegionPreferences

        prefs = RegionPreferences(self.d)
        prefs.write("footer", False)
        prefs.write("crop", True)
        self.assertFalse(prefs.read("footer"))
        self.assertTrue(prefs.read("crop"))
        (self.d / "sem-crop.txt").write_text("oops")
        self.assertFalse(prefs.read("crop", False))

    def test_save_failure_preserves_old_file(self):
        f = self.d / "검증.xlsx"
        storage.commit_book(Workbook(), f, [self.source])
        old = f.read_bytes()

        class Interrupted:
            def save(self, handle):
                handle.write(b"partial")
                raise OSError("simulated write error")

            def close(self):
                pass

        with self.assertRaises(OSError):
            storage.commit_book(Interrupted(), f, [self.source])
        self.assertEqual(f.read_bytes(), old)
        self.assertFalse(list(self.d.glob(".sem-*")))

    def test_corrupt_archive_is_rejected(self):
        f = self.d / "old.xlsx"
        storage.commit_book(Workbook(), f, [])
        old = f.read_bytes()
        book = Workbook()
        with patch.object(book, "save", lambda stream: stream.write(b"partial")):
            with self.assertRaises(zipfile.BadZipFile):
                storage.commit_book(book, f, [])
        self.assertEqual(f.read_bytes(), old)

    def test_no_source_overwrite(self):
        content = self.source.read_bytes()
        with self.assertRaises(ValueError):
            storage.commit_book(Workbook(), self.source, [self.source])
        with self.assertRaises(ValueError):
            storage.commit_image(Image.new("RGB", (3, 3)), self.source, [self.source])
        with self.assertRaises(FileExistsError):
            with storage.staged_file(self.source, exclusive=True) as stage:
                stage.write_bytes(b"new")
        self.assertEqual(content, self.source.read_bytes())

    def test_repeated_export_preserves_pixels(self):
        row = workers._measure_group_file(self.source, None, self.cfg, threading.Event(), lambda n: None)
        self.assertIsInstance(row[6], Path)
        self.assertAlmostEqual(sum(row[1]), 100.0)
        report = reports.GroupReport([self.source], list("ABCDEFGHI"), self.cfg, {0: row})
        target = self.d / "rows.xlsx"
        for attach in [False, True, False, True]:
            report.write(target, attach)
            with zipfile.ZipFile(target) as f:
                names = [n for n in f.namelist() if n.startswith("xl/media/")]
                self.assertEqual(len(names), int(attach))
                if attach:
                    self.assertEqual(f.read(names[0]), row[6].read_bytes())
            with io.BytesIO(target.read_bytes()) as buf:
                wb = load_workbook(buf)
                self.assertEqual(wb.active.max_row, 5)
                self.assertIsNone(wb.active["C5"].value)
                self.assertIn("표본 부족", wb.active["F5"].value)
                wb.close()
        self.cache.clear()
        self.assertFalse(row[6].exists())

    def test_roi_mask_edges_and_depth(self):
        for depth in (8, 16):
            factor = 1 if depth == 8 else 257
            a = scene() if depth == 8 else scene().astype(np.uint16) * 257
            fr = images.ImageData(a, depth, 1, 255 * factor, scene(), "test")
            z, lab, rows = measurement.analyze_threshold(
                fr, 70 * factor, 160 * factor, 0, (20, 10, 200, 90), True, True
            )
            self.assertEqual([r.pixels for r in rows], [60 * 80, 80 * 80, 40 * 80])
            self.assertEqual(int(lab[1, 1]), 0)
            self.assertEqual(int(z[1, 1, 0]), 43)
            self.assertEqual(lab.shape, scene().shape)

    def test_gray_mask_opt_in(self):
        lab = np.full((25, 25), 2, dtype=np.uint16)
        lab[10, 10:12] = 3
        lab[18, 9:14] = 3
        lab[0, 3] = 3
        lab[6, 18] = 3
        lab[6, 19] = 1
        self.assertTrue(np.array_equal(measurement.apply_gray_mask_to_labels(lab), lab))
        adjusted = measurement.apply_gray_mask_to_labels(lab, pairs=True)
        expected = lab.copy()
        expected[10, 10:12] = 2
        np.testing.assert_array_equal(expected, adjusted)

    def test_extended_peak_is_opt_in(self):
        a = np.full((128, 128), 150, np.uint8)
        a[2:10, 2:10] = 15
        a[:, 100:] = 250
        self.assertIsNone(filters.phase_anchors(a))
        self.assertEqual(filters.phase_anchors(a, 253)[-1], 250)
        self.assertFalse(recovery.BoundaryOptions().highlights)
        a[:, 100:] = 255
        self.assertIsNone(filters._comparison_reference(a, 0, lambda: None, True)[0])

    def test_end_peaks_use_signed_curvature_and_saturation_guard(self):
        a = np.tile(
            np.array(
                [[150, 254, 150, 150], [254, 150, 150, 15], [150, 150, 254, 150], [15, 150, 254, 150]],
                dtype=np.uint8,
            )
            .repeat(24, 0)
            .repeat(24, 1),
            (3, 3),
        )
        for peak in range(244, 256):
            sample = a.copy()
            sample[a == 254] = peak
            modes = filters._paired_modes(sample, highlights=True)
            ref, source = filters._comparison_reference(sample, 0, lambda: None, True)
            if peak == 255:
                self.assertIsNone(modes)
                self.assertIsNone(ref)
            else:
                self.assertTrue(np.isfinite(modes).all())
                self.assertLessEqual(abs(modes[0] - 150), 0.5)
                self.assertTrue(243.5 <= modes[1] <= 255)
                self.assertIsNotNone(ref)
                self.assertEqual(source.startswith("고명도"), peak > 248)
        tile = np.full((70, 96), 130, dtype=np.uint8)
        tile[:, 50:80] = 249
        tile[:, 80:] = 250
        modes = filters._paired_modes(tile, highlights=True)
        self.assertTrue(249 < modes[1] <= 249.5)

    def test_isolated_neighbors_against_direct_count(self):
        rng = np.random.default_rng(3)
        for h, w in ((1, 1), (5, 2), (7, 9), (49, 37)):
            for low in (0, 1):
                a = rng.integers(low, 4, (h, w), dtype=np.uint8)
                expected = 0
                for (y, x), c in np.ndenumerate(a):
                    n = a[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2]
                    expected += int(c > 0 and np.count_nonzero((n > 0) & (n != c)) >= 6)
                self.assertEqual(thresholds._isolated_pixel_count_from_labels(a), expected)

    def test_no_nested_pool(self):
        with patch("semkit.optimizer.ThreadPoolExecutor", side_effect=AssertionError("pool")):
            z, _, _, _, _ = select_preprocessing(scene(), batch=True)
        self.assertEqual(z.shape, scene().shape)

    def test_cancelled_job_makes_no_image(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            workers._ImageSlots(2).measure(self.source, None, self.cfg, cancel, lambda n: None)
        self.assertFalse(list(self.cache.directory.iterdir()))

    def test_memory_reservation(self):
        slots = workers._ImageSlots(3)
        cancel = threading.Event()
        entered = threading.Event()
        release = threading.Event()

        def hold(*args):
            entered.set()
            release.wait(3)

        with (
            patch.object(workers, "_free_mb", return_value=600),
            patch.object(workers, "_measure_group_file", side_effect=hold),
        ):
            with ThreadPoolExecutor(3) as pool:
                jobs = [
                    pool.submit(slots.measure, self.source, None, self.cfg, cancel, None) for _ in range(3)
                ]
                self.assertTrue(entered.wait(2))
                try:
                    with slots.guard:
                        self.assertEqual(slots.taken, 1)
                finally:
                    release.set()
                for job in jobs:
                    job.result()
        self.assertEqual((slots.taken, slots.reserved), (0, 0))

    def test_ffi_inputs_are_aligned_contiguous_float64(self):
        grid = kernel._GridSearch()

        def verify(first, second, length):
            self.assertEqual(length, 256)
            for x in (first, second):
                self.assertTrue(x.flags.c_contiguous and x.flags.aligned)
                self.assertEqual(x.dtype, np.dtype(np.float64))
                np.testing.assert_array_equal(x, np.arange(256))
            return 15 * 256 + 140

        grid.kernel = verify
        a = np.repeat(np.arange(256, dtype=np.float32), 2)[::2]
        b = np.ndarray((256,), dtype=np.float64, buffer=bytearray(2049), offset=1)
        b[:] = a
        self.assertFalse(a.flags.c_contiguous)
        self.assertFalse(b.flags.aligned)
        self.assertEqual(grid.search(a, b), (15, 140))
        self.assertIsNone(grid.search(b[:-1], a))
        self.assertEqual((grid.native, grid.fallback), (1, 1))
        for roi in (scene()[4:124, 10:163], scene().T, scene()[::-2, ::-2]):
            np.testing.assert_array_equal(
                kernel._grid_histogram(roi), np.bincount(roi.ravel(), minlength=256)
            )

    @unittest.skipUnless(sys.platform == "win32", "Windows acceleration only")
    def test_bad_dll_falls_back_with_reason(self):
        with (
            patch.object(sys, "_MEIPASS", str(self.d), create=True),
            patch.object(kernel, "_KERNEL_NOTE", ""),
        ):
            (self.d / "sem_grid.dll").write_bytes(b"not the approved DLL")
            with patch.object(kernel, "_GRID_KERNEL", kernel._load_grid_kernel()):
                self.assertIn("무결성", kernel.engine_status())
                self.assertIsNone(kernel._GridSearch().kernel)
                self.assertIsNotNone(thresholds._multi_otsu_3class_bins(np.ones(256)))

    def test_histogram_matches_original_bins(self):
        raw = np.random.default_rng(855).integers(0, 256, (200, 321), dtype=np.uint8)
        for z, top in [
            (raw[3:152, 4:-6], 255),
            (raw.T, 255),
            (raw[:, ::-2], 255),
            (raw.astype(np.uint16) * 16, 4095),
            (raw.astype(np.uint16) * 257, 65535),
        ]:
            before = np.histogram(z, bins=256, range=(0, top + 1))[0]
            after = kernel.intensity_histogram(z, top)
            np.testing.assert_array_equal(after, before)

    def test_deferred_guard_does_not_force_zero(self):
        for ref in (None, (None, 118, 147), (15.0, 118, 147)):
            for bounds in (None, (54, 127), (118, 140), (125, 151)):
                self.assertEqual(filters.guard_deferred_dark_cut(bounds, ref), bounds)
        self.assertEqual(filters.guard_deferred_dark_cut((124, 132), (None, 118, 147)), (100, 132))
        self.assertEqual(filters.guard_deferred_dark_cut((79, 85), (2.4, 45, 105)), (24, 85))

    def test_summary_screen_and_group_sheet(self):
        event = threading.Event()
        base = workers._measure_group_file(self.source, None, self.cfg, event, lambda _: None)

        def make_row(status, c):
            return (status, (c, 90 - c, 10), *base[2:])

        rows = {
            0: make_row("완료", 2.0),
            1: make_row("완료", 4.0),
            2: make_row("검토 필요 · 노이즈만 감소", 80.0),
            3: make_row("검토 필요 · 자동 경계 없음 · 기본 경계 사용", 56.0),
            4: ("중단", None, None, ""),
        }
        report = reports.GroupReport([self.source] * 6, list("ABCDEFGHI"), self.cfg, rows)
        stats = reports.group_summary(rows, 6)
        self.assertEqual((stats.count, stats.measured, stats.total), (2, 4, 6))
        self.assertEqual(stats.rows[0][1], 3)
        for attach in (False, True):
            path = self.d / "summary.xlsx"
            report.write(path, attach)
            book = load_workbook(io.BytesIO(path.read_bytes()))
            try:
                s = book.active
                self.assertEqual(s["C4"].value, 80)
                self.assertEqual(s["C9"].value, 3)
                self.assertAlmostEqual(s["C10"].value, 2**0.5)
                self.assertEqual(s["C11"].value, 35.5)
                self.assertIn("검토 2장", s["F9"].value)
                self.assertEqual(len(s._images), 4 if attach else 0)
            finally:
                book.close()

    def test_all_deferred_no_zero_or_implicit_replacement(self):
        values = (38.0, 7.0, 55.0)
        stats = reports.group_summary({0: ("검토 필요", values, None, "")}, 1)
        self.assertEqual(stats.count, 0)
        self.assertIsNone(stats.rows[0][1])
        self.assertIsNone(stats.rows[1][1])
        self.assertEqual(stats.rows[2][1], 38)
        self.assertIsNone(stats.rows[3][1])
        self.assertIsNone(reports.group_summary({}, 4).rows[0][1])
        self.assertFalse(
            reports.include_snapshot({"__quality": "구간 일치", "__selection": (filters.FALLBACK, {}, True)})
        )
        self.assertFalse(reports.include_snapshot({"__quality": "구간 일치", "__default_bounds": True}))
        self.assertFalse(reports.include_snapshot({"__quality": "경계 근접"}))
        self.assertTrue(
            reports.include_snapshot(
                {"__quality": "자동 전처리 꺼짐", "__selection": (filters.FALLBACK, {}, False)}
            )
        )

    def test_deferred_attachment_replay_and_failure(self):
        settings = dict(self.cfg, cache_images=False, whole=False)
        rect = (3, 7, 222, 127)
        event = threading.Event()
        row = workers._measure_group_file(self.source, rect, settings, event, lambda n: None)
        self.assertIsInstance(row[6], workers.DeferredAttachment)
        self.assertFalse(list(self.cache.directory.iterdir()))
        path = self.d / "late.xlsx"
        report = reports.GroupReport([self.source], list("ABCDEFGHI"), settings, {0: row})
        report.write(path, False)
        self.assertFalse(list(self.cache.directory.iterdir()))
        report.write(path, True)
        expected = workers._measure_group_file(
            self.source, rect, dict(settings, cache_images=True), event, lambda n: None
        )
        self.assertEqual(row[:6], expected[:6])
        with zipfile.ZipFile(path) as book:
            self.assertEqual(book.read("xl/media/image1.png"), expected[6].read_bytes())
        original = path.read_bytes()
        event.set()
        with self.assertRaises(CancelledError):
            report.write(path, True, stop=event)
        self.assertEqual(path.read_bytes(), original)
        changed = scene()
        changed[10, 20] += 1
        Image.fromarray(changed).save(self.source)
        with self.assertRaisesRegex(ValueError, "일치하지"):
            report.write(path, True)
        self.assertEqual(path.read_bytes(), original)
        report.write(path, False)

    def test_explicit_tiff_limit_and_no_clipping(self):
        p = self.d / "range.tif"
        raw = scene().astype(np.uint16) * 16
        Image.fromarray(raw).save(p)
        src = images.load_image_preserve_depth(p, tiff_limit=65535)
        self.assertEqual(src.max_value, 65535)
        np.testing.assert_array_equal(src.array, raw)
        self.assertIn("직접 지정", src.source_description)
        row = workers._measure_group_file(
            p, None, dict(self.cfg, tiff_limit=4095), threading.Event(), lambda n: None
        )
        self.assertIn("직접 지정", row[3])
        Image.fromarray(raw * 3).save(p)
        with self.assertRaisesRegex(ValueError, "최댓값"):
            images.load_image_preserve_depth(p, tiff_limit=4095)
        Image.fromarray(raw).save(p, tiffinfo={281: 16383})
        with self.assertRaisesRegex(ValueError, "명시"):
            images.load_image_preserve_depth(p, tiff_limit=4095)

    def test_optional_restoration_preserves_prepared_pixels(self):
        z = scene()
        winner = filters.NLM
        entry = {"bounds": (50, 165), "noise_sigma": 5}
        result = (z, (24, 110, 205), 0, winner, {winner: entry})
        with (
            patch.object(recovery, "_edge_width", return_value=(4.0, 150)),
            patch.object(recovery, "_restore_blurred") as restore,
        ):
            out = recovery._finish_precision(
                z, result, recovery.BoundaryOptions(restore_details=False), lambda: None
            )
            restore.assert_not_called()
            self.assertIs(out[0], z)
            self.assertFalse(entry["recovery"]["applied"])
            self.assertIn("꺼짐", entry["recovery"]["reason"])

    def test_accelerator_matches_numpy(self):
        gen = np.random.default_rng(714)
        accelerator = kernel._GridSearch()
        for _ in range(40):
            hist = gen.integers(0, 9000, 256)
            self.assertEqual(
                thresholds._multi_otsu_3class_bins(hist, accelerator=accelerator),
                thresholds._multi_otsu_3class_bins(hist),
            )
        self.assertIsNone(thresholds._multi_otsu_3class_bins(np.zeros(256)))


if __name__ == "__main__":
    unittest.main()
