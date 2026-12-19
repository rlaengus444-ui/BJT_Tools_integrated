"""Non-interactive Tk test. Only uses synthetic images and local temporary files."""

import io
import sys
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import analysis_ui, app, filters, images


def verify(folder):
    root = tk.Tk()
    root.withdraw()
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    a = app.ColorAreaAnalyzerApp(root)

    def spin(done):
        end = time.monotonic() + 30
        while not done():
            root.update()
            if errors:
                raise AssertionError(errors)
            if time.monotonic() > end:
                raise TimeoutError(a.status_var.get())
            time.sleep(0.01)

    def wait():
        spin(lambda: bool(a.results) and not a.is_busy)

    try:
        a.clear_roi()
        assert a.image_data is None and not a.is_busy
        raw = np.tile(np.repeat(np.uint8([24, 110, 205]), 96), (172, 1))
        high = folder / "16.tif"
        Image.fromarray(raw.astype(np.uint16) * 16).save(high)
        rgb = np.stack([raw - 14, raw, raw + 12], axis=2)
        p = folder / "color.png"
        Image.fromarray(rgb).save(p)
        a._filter_var.set(filters.PHASE_NAME)
        with patch.object(a._executor, "submit", side_effect=RuntimeError("no worker")):
            assert a.load_image_from_path(high)
            assert not a.is_busy and a._snapshot is None and a._preview_key is None
        a.load_image_from_path(high)
        wait()
        with patch.object(a._executor, "submit", side_effect=RuntimeError("no worker")):
            a.start_analysis()
            assert not a.is_busy and a._snapshot is None and not a.results
        a.start_analysis()
        wait()
        assert a._kind_combo.instate(["disabled"]) and a._measure_check.instate(["disabled"])
        assert a._highlight_check.instate(["disabled"]) and a._snapshot["__range"] == 4095
        with (
            patch.object(a._filter_var, "get", return_value=filters.BEST),
            patch.object(a.highlights_var, "get", return_value=True),
        ):
            assert not a._boundary_options().highlights
            assert a._boundary_options(batch=True).highlights
        assert a.review_button.instate(["!disabled"])
        with patch.object(messagebox, "askyesno", return_value=False):
            a.review_button.invoke()
            assert not a._snapshot.get("__approved")
        with patch.object(messagebox, "askyesno", return_value=True):
            a.review_button.invoke()
            assert a._snapshot["__approved"] and a.review_button.cget("text") == "승인 취소"
            a.add_current_result_to_batch()
            a.batch_tree.selection_set("0")
            a.review_result(accumulated=True)
            assert a._snapshot["__approved"] and not a.batch_results[0]["__approved"]
            a.clear_batch_results()
        a.tiff_combo.current(1)
        a.change_tiff_limit()
        wait()
        assert not a._snapshot.get("__approved")
        assert a.image_data.max_value == 4095 and "직접 지정" in a.image_data.source_description
        a.tiff_combo.current(0)
        a.change_tiff_limit()
        wait()
        a.load_image_from_path(p)
        wait()
        assert not a._kind_combo.instate(["disabled"])
        # Simulate an unresolvable 8-bit histogram with stale numeric edits.
        a.dark_threshold_var.set("16")
        a.bright_threshold_var.set("192")
        wait()
        with patch("semkit.preparation.calculate_histogram_valley_thresholds", return_value=None):
            a.on_roi_selected((2, 1, 280, 166))
            wait()
            assert a._get_threshold_values() == (110, 180)
            assert a._quality_label() == "검토 필요"
            assert a.review_button.instate(["disabled"])
        a.clear_roi()
        wait()
        a._view_raw.set(True)
        a._refresh_view_only()
        np.testing.assert_array_equal(np.asarray(a.original_canvas.image), rgb)
        a.on_roi_selected((5, 4, 278, 165))
        wait()
        area = a._requested_roi
        a.toggle_threshold_picker()
        a.on_original_image_click(8, 8)
        probe = a.pixel_probe_var.get()
        assert str(tuple(int(x) for x in rgb[8, 8])) in probe, probe
        assert str(int(images.raw_to_gray_native(a.image_data)[8, 8])) in probe
        a._handle_escape()
        assert not a.threshold_picker_active and a._requested_roi == area
        a._handle_escape(SimpleNamespace(widget=ttk.Entry(root)))
        assert a._requested_roi == area
        a._filter_var.set(filters.BEST)
        a._on_filter()
        a._handle_escape()
        assert a._requested_roi == area and not a.results
        a._filter_var.set(filters.PHASE_NAME)
        a._on_filter()
        wait()
        assert a.stop_button.instate(["disabled"])
        with patch.object(analysis_ui, "classify", wraps=analysis_ui.classify) as classifier:
            a.bright_threshold_var.set("190")
            for value in ("1", "12", "127"):
                a.dark_threshold_var.set(value)
            assert a._snapshot is None and not a.results
            wait()
            assert classifier.call_count == 1, classifier.call_count
            assert a._get_threshold_values() == (127, 190)
            assert a.stop_button.instate(["disabled"])
            for index, (_, pct, _) in enumerate(a._cards):
                assert pct.cget("text") == f"{a.results[index].percent:.3f}%"
        old = a.segmented_canvas.image
        lo, hi = a._get_threshold_values()
        a.dark_threshold_var.set("")
        assert a.segmented_canvas.image is old and a._snapshot is None and not a.results
        a.dark_threshold_var.set(str(lo))
        wait()
        a._on_threshold_slider_changed("dark", 255)
        assert a._get_threshold_values() == (hi - 1, hi)
        a.adjust_threshold("bright", -10)
        assert a._get_threshold_values() == (hi - 1, hi)
        a.dark_threshold_var.set(str(lo))
        wait()
        a.apply_all_corrections_and_masks()
        wait()
        snapshot = a._snapshot
        a.apply_all_corrections_and_masks()
        assert not a.is_busy and a._snapshot is snapshot
        print("Original RGB, probe, Esc, ranges, masks OK")
        output = folder / "filtered.png"
        output.write_bytes(b"old png")
        with patch.object(filedialog, "asksaveasfilename", return_value=str(output)) as saveas:
            a._save_prepared()
            assert saveas.call_args.kwargs["confirmoverwrite"]
        with Image.open(output) as filtered:
            assert filtered.size == (273, 161)
            filtered.verify()
        before = p.read_bytes()
        with (
            patch.object(filedialog, "asksaveasfilename", return_value=str(p)),
            patch.object(messagebox, "showerror") as err,
        ):
            a._save_prepared()
            assert err.called and before == p.read_bytes()
        a.add_current_result_to_batch()
        assert a._batch_dirty
        png = a.batch_results[0]["__png"]
        with patch.object(filedialog, "asksaveasfilename", return_value=str(folder / "single.xlsx")):
            a.save_xlsx()
            spin(lambda: not a._saving)
            assert a._batch_dirty
        with patch.object(messagebox, "askyesnocancel", return_value=None):
            a.close()
            assert a._batch_dirty and not a._closing
        with patch.object(messagebox, "askyesnocancel", return_value=True):
            with patch.object(filedialog, "asksaveasfilename", return_value=""):
                a.close()
                assert a._batch_dirty and not a._close_after_save and png.exists()
            with (
                patch.object(filedialog, "asksaveasfilename", return_value=str(folder / "bad.xlsx")),
                patch.object(messagebox, "showerror") as err,
                patch("semkit.reports.commit_book", side_effect=OSError("write failed")),
            ):
                a.close()
                spin(lambda: not a._saving)
                assert err.called and not a._closing and a._batch_dirty and png.exists()
            dest = folder / "saved.xlsx"
            a.attach_analysis_images_var.set(True)
            with (
                patch.object(filedialog, "asksaveasfilename", return_value=str(dest)),
                patch.object(a._executor, "submit", side_effect=AssertionError("unexpected job on close")),
            ):
                a.close()
                spin(lambda: a._closing or not a._saving)
                assert not a._batch_dirty and a._closing and dest.is_file()
                root.mainloop()
                assert not png.exists()
        wb = load_workbook(io.BytesIO(dest.read_bytes()))
        try:
            assert len(wb.active._images) == 1
            assert "기공" in wb.active["B1"].comment.text
            assert wb["분석 조건"].cell(2, 44).value == str(p.absolute())
        finally:
            wb.close()
        print("Depth switches, PNG overwrite, source protection, cancel, failed save, retry and exit OK")
    finally:
        if not a._closing:
            a._executor.shutdown(wait=True)
            a._cache.close()
            root.destroy()


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as directory,
        patch.object(messagebox, "showerror", side_effect=AssertionError),
        patch.object(messagebox, "showwarning", side_effect=AssertionError),
    ):
        verify(Path(directory))
