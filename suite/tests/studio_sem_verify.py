"""Headless integration check for the copied SEM sources under the pinned interpreter."""
from contextlib import ExitStack
import io
from pathlib import Path
import sys
import time
from unittest.mock import patch


def verify(directory):
    import tkinter as tk
    from tkinter import messagebox, filedialog
    from openpyxl import load_workbook
    from semkit.app import ColorAreaAnalyzerApp
    from tk_lifecycle import collect_closed_dialogs
    import numpy as np
    from PIL import Image

    root = tk.Tk()
    root.withdraw()
    collect_closed_dialogs(root)
    errors = []
    root.report_callback_exception = lambda exc, value, tb: errors.append(str(value))
    tool = ColorAreaAnalyzerApp(root, settings_dir=None)

    def wait(check):
        deadline = time.monotonic() + 45
        while True:
            root.update()
            if errors:
                raise AssertionError(errors)
            if check():
                return
            if time.monotonic() > deadline:
                raise TimeoutError(tool.status_var.get())
            time.sleep(.012)

    def idle():
        return not tool.is_busy and tool._filter_job is None and not tool._saving

    def saved(name, save, complete=idle):
        path = directory / name
        assert not path.exists()
        with patch.object(filedialog, 'asksaveasfilename', return_value=str(path)):
            save()
            wait(complete)
        assert path.is_file(), (path, tool.status_var.get())
        return load_workbook(io.BytesIO(path.read_bytes()))

    with ExitStack() as stack:
        for name in ('showwarning', 'showerror'):
            stack.enter_context(patch.object(messagebox, name, side_effect=lambda *a, **k: errors.append(str(a))))
        stack.enter_context(patch.object(messagebox, 'showinfo'))
        stack.enter_context(patch.object(messagebox, 'askyesno', return_value=True))
        stack.enter_context(patch.object(messagebox, 'askyesnocancel', return_value=False))
        source = directory/'=1+1 {한글}.tif'
        try:
            tool.load_image_from_path(source)
            wait(idle)
            tool.on_roi_selected((8, 0, 40, 32))
            wait(idle)
            tool.class_name_vars[0].set('=1+1')
            tool.attach_analysis_images_var.set(True)
            tool.dark_threshold_var.set('10000')
            tool.bright_threshold_var.set('50000')
            tool.start_analysis()
            wait(idle)
            assert [r.percent for r in tool.results] == [25, 50, 25], tool.status_var.get()
            tool.add_current_result_to_batch()
            with patch.object(messagebox, 'askyesnocancel', return_value=None):
                tool.close()
                assert not tool._closing and tool._batch_dirty and len(tool.batch_results) == 1
            book = saved('분석.xlsx', tool.save_xlsx)
            try:
                sheet = book.active
                assert sheet['A2'].data_type == 's' and sheet['A2'].value == source.name
                assert sheet['B1'].data_type == 's' and sheet['B1'].value == '=1+1(%)', sheet['B1'].value
                assert [sheet[k].value for k in ('B2','C2','D2')] == [25, 50, 25]
                assert len(sheet._images) == 1
            finally:
                book.close()
            tool.dark_threshold_var.set('35000')
            tool.start_analysis()
            wait(idle)
            assert [r.percent for r in tool.results] == [75, 0, 25]
            tool.add_current_result_to_batch()
            book = saved('누적.xlsx', tool.save_batch_xlsx)
            try:
                sheet = book.active
                assert [sheet[k].value for k in ('A5', 'B5', 'A6')] == ['Mean', 50, 'Std'], list(sheet.values)[:8]
                assert abs(sheet['B6'].value - 50/2**0.5) < 1e-7
                assert len(sheet._images) == 2
            finally:
                book.close()
            assert not tool._batch_dirty
            paths = []
            tool.attach_analysis_images_var.set(False)
            for i in range(2):
                pixels = np.tile(np.repeat(np.uint8([16, 110 + i, 200]), 128), (288, 1))
                image = directory / f'일괄 {i}.png'
                Image.fromarray(pixels).save(image)
                paths.append(image)
            with patch.object(tk.Toplevel, 'deiconify'), patch.object(tk.Toplevel, 'lift'):
                tool.load_images(paths)
                group = tool._group_dialog
                group.window.withdraw()
                root.update()
                assert not group.busy and not group.rows
                group.select((4, 4, 380, 272))
                group.run()
                wait(lambda: not group.busy)
                assert len(group.rows) == 2 and all(r[1] for r in group.rows.values()), group.status.get()
                assert not group.settings['cache_images']
                tool.attach_analysis_images_var.set(True)
                book = saved('일괄.xlsx', group.save, lambda: not group.busy)
                try:
                    sheet = book.active
                    assert len(sheet._images) == 2 and len(book.worksheets) >= 2
                    assert all(abs(sum(group.rows[i][1])-100)<1e-8 for i in range(2))
                finally:
                    book.close()
                group.close()
                wait(lambda: tool._group_dialog is None)
                del group
                root.update_idletasks()
                for _ in range(3):
                    tool.load_images(paths)
                    group = tool._group_dialog
                    assert group and not group.busy and not group.rows
                    group.close()
                    wait(lambda: tool._group_dialog is None)
                    del group
                    root.update_idletasks()
        finally:
            tool.close()
            if tool._closing:
                root.update_idletasks()
    assert not errors, errors
    print('SEM_SESSION_VERIFIED')


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import sem_session
    sem_session.setup()
    verify(Path(sys.argv[1]))
