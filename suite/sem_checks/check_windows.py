"""Run manually with a Windows desktop to exercise real minimize and restore transitions."""

import ctypes
import io
import sys
import tempfile
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sources"))
from semkit import app, workers
from semkit.config import TkinterDnD
from semkit.manual import _sem_help_menu
from semkit.window import _sem_restore_hooks


def verify(directory):
    root = TkinterDnD.Tk() if TkinterDnD else tk.Tk()
    root.withdraw()
    errors = []

    def handle(*args):
        errors.append("".join(traceback.format_exception(*args)))

    root.report_callback_exception = handle
    a = app.ColorAreaAnalyzerApp(root, settings_dir=directory)
    _sem_help_menu(root)
    _sem_restore_hooks(root, a)
    root.geometry("1080x640+-7000+25")
    root.deiconify()
    a._filter_var.set("끔")
    paths = []
    for i in range(3):
        path = directory / f"test{i}.png"
        Image.fromarray(np.tile(np.repeat(np.uint8([20, 128, 208]), 80), (160, 1))).save(path)
        paths.append(path)

    def drain(delay=0.16):
        end = time.monotonic() + delay
        while time.monotonic() < end:
            root.update()
            if errors:
                raise AssertionError(errors[0])
            time.sleep(0.01)

    drain()

    def states(main, batch):
        drain(0.26)
        status = root.state(), w.state()
        print(status, flush=True)
        assert status == (main, batch), (status, (main, batch))

    # Check the top bar and all three cards at the minimum size.
    assert a._bar.winfo_reqwidth() <= root.winfo_width()
    for _, _, meter in a._cards:
        assert (
            meter.winfo_ismapped() and meter.winfo_y() + meter.winfo_height() <= meter.master.winfo_height()
        )
    assert abs(a.original_canvas.canvas.winfo_width() - a.segmented_canvas.canvas.winfo_width()) <= 1
    for idx in (1, 2, 0):
        a.settings_tabs.select(idx)
        drain(0.05)
        panel, viewport = a._panels[idx]
        assert viewport.winfo_ismapped() and viewport.winfo_width() > 100
    a.load_images(paths)
    g = a._group_dialog
    w = g.window
    w.geometry("950x640+-6000+23")

    def win_id(win):
        return ctypes.windll.user32.GetParent(win.winfo_id())

    def action(win, cmd):
        assert ctypes.windll.user32.PostMessageW(win_id(win), 0x0112, 0xF020 if cmd == 6 else 0xF120, 0)

    go = threading.Event()
    try:
        states("normal", "normal")
        assert root.grab_current() is None
        for win in (root, w):
            assert ctypes.windll.user32.GetWindowLongW(win_id(win), -16) & 0x20000, "Missing minimize button"
        action(w, 6)
        states("normal", "iconic")
        g.windows.show()
        states("normal", "normal")
        action(root, 6)
        states("iconic", "normal")
        action(root, 9)
        states("normal", "normal")
        assert not g.running and not g.rows
        g.auto.invoke()
        assert (directory / "sem-footer.txt").read_text() == "0"
        g.auto.invoke()
        g.crop.invoke()
        assert (directory / "sem-crop.txt").read_text() == "0"
        g.all_pixels()
        original = workers._measure_group_file

        def delayed(*args):
            assert go.wait(12)
            return original(*args)

        with patch.object(workers, "_measure_group_file", delayed):
            g.run()
            g.windows.minimize()
            states("iconic", "iconic")
            assert g.running
            go.set()
            until = time.monotonic() + 25
            while g.running and time.monotonic() < until:
                drain()
            assert len(g.rows) == 3 and all(r[1] for r in g.rows.values()), g.rows
            states("iconic", "iconic")
        action(root, 9)
        states("normal", "normal")
        g.windows.minimize()
        states("iconic", "iconic")
        action(w, 9)
        states("normal", "normal")
        action(w, 6)
        action(root, 6)
        states("iconic", "iconic")
        action(root, 9)
        states("normal", "normal")
        root.state("zoomed")
        states("zoomed", "normal")
        g.windows.minimize()
        states("iconic", "iconic")
        action(w, 9)
        states("zoomed", "normal")
        assert min(root.winfo_rootx(), root.winfo_rooty()) > -30000
        action(root, 6)
        states("iconic", "normal")
        action(root, 9)
        states("zoomed", "normal")
        root.state("normal")
        states("normal", "normal")
        assert not list(g.cache.directory.iterdir()), "unexpected PNG before late attachment"
        previous = dict(g.rows)
        with (
            patch.object(messagebox, "askyesno", return_value=True),
            patch("semkit.group._start_pool", side_effect=RuntimeError("no worker")),
        ):
            g.run()
            assert not g.busy and g.rows == previous
            assert g.save_button.instate(["!disabled"])
        old = g.rows[0]
        g.rows[0] = old._replace(label="검토 필요 · 미세 조직 복원", reviewable=True)
        g.tree.selection_set("0")
        drain()
        assert g.compare_button.winfo_ismapped() and g.compare_button.instate(["!disabled"])
        g.compare_button.invoke()
        until = time.monotonic() + 20
        while g._compare_stop and time.monotonic() < until:
            drain()
        drain()
        assert g.tabs.index("current") == 2 and g._compared == 0, g.status.get()
        assert g.review_button.winfo_ismapped() and g.review_button.instate(["!disabled"])
        assert g.original.image.size == g.classified.image.size
        assert g.original.scale == g.classified.scale
        g.original.zoom_by(1.3)
        drain()
        assert g.original.scale == g.classified.scale
        assert not list(g.cache.directory.iterdir())
        with patch.object(messagebox, "askyesno", return_value=True):
            g.review_button.invoke()
            assert g.rows[0].approved and "기본 3장" in g.summary.get()
            g.review_button.invoke()
            assert not g.rows[0].approved and "기본 2장" in g.summary.get()
            g.review_button.invoke()
        g.tabs.select(1)
        g.tree.selection_set("1")
        drain()
        assert g._compared is None and g.original.image is None
        g.attach.invoke()
        target = directory / "windows.xlsx"
        with (
            patch.object(filedialog, "asksaveasfilename", return_value=str(target)),
            patch("semkit.storage.ThreadPoolExecutor", side_effect=RuntimeError("no writer")),
            patch.object(messagebox, "showerror") as error,
        ):
            g.save()
            assert error.called and not g.saving and not g.saved and not g.closing
            assert g.save_button.instate(["!disabled"]) and g.run_button.instate(["!disabled"])
            assert not target.exists()
        with patch.object(filedialog, "asksaveasfilename", return_value=str(target)):
            g.save()
            assert g.busy and g.auto.instate(["disabled"]) and g.choice.instate(["disabled"])
            region = g.rect
            g.select((2, 2, 10, 10))
            assert g.rect == region
            until = time.monotonic() + 20
            while g.saving and time.monotonic() < until:
                drain()
        assert g.saved
        assert not g.busy and g.auto.instate(["!disabled"]) and g.choice.instate(["readonly"])
        book = load_workbook(io.BytesIO(target.read_bytes()))
        assert len(book.active._images) == 3
        assert "검토 승인" in book.active["F2"].value and "미세 조직 복원" in book.active["F2"].value
        book.close()
        g.close()
        drain()
        assert a._group_dialog is None and root.state() == "normal"
        a.load_images(paths)
        g = a._group_dialog
        w = g.window
        w.geometry("950x640+-6000+23")
        states("normal", "normal")
        w.iconify()
        states("normal", "iconic")
        a.load_images(paths)
        states("normal", "normal")
        g.close()
        drain()
        print("Window checks OK")
    finally:
        go.set()
        a._executor.shutdown(wait=True)
        if a._group_dialog:
            a._group_dialog.cache.close()
        a._cache.close()
        root.destroy()


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Windows only")
    with (
        tempfile.TemporaryDirectory() as td,
        patch.object(messagebox, "showerror", side_effect=AssertionError),
    ):
        verify(Path(td))
