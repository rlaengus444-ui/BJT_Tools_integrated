"""Exercise SEM through the mounted controller and validate its actual exports."""
import time
from tkinter import filedialog, messagebox
from unittest.mock import patch

import numpy as np
from PIL import Image
from openpyxl import load_workbook


def settle(root, tool):
    deadline = time.monotonic() + 30
    while tool.is_busy and time.monotonic() < deadline:
        root.update()
        time.sleep(.01)
    assert not tool.is_busy, tool.status_var.get()


def verify(root, app, directory):
    directory.mkdir(exist_ok=True, parents=True)
    app.select_tool('sem')
    root.update()
    tool = app.controllers['sem']
    target = tool.original_canvas.canvas
    source = directory / '=1+1 {한글}.tif'
    pixels = np.tile(np.repeat([1000, 30000, 60000], 16).astype(np.uint16), (32, 1))
    Image.fromarray(pixels).save(source)
    with patch.object(messagebox, 'showerror', side_effect=AssertionError), \
            patch.object(messagebox, 'showwarning', side_effect=AssertionError), \
            patch.object(messagebox, 'showinfo'):
        callback = root.tk.splitlist(target.dnd_bind('<<Drop>>'))[0]
        root.tk.call('set', 'semDropValues', (str(source),))
        values = {'%D': root.tk.eval('set semDropValues'), '%W': str(target),
                  '%A': 'copy', '%a': 'copy', '%ST': 'DND_Files', '%TT': 'DND_Files', '%T': 'DND_Files'}
        assert root.tk.call(callback, *(values.get(t, '0') for t in target._subst_format_dnd)) == 'copy'
        assert tool.image_path == source
        tool.on_roi_selected((8, 0, 40, 32))
        tool.class_name_vars[0].set('=1+1')
        tool.attach_analysis_images_var.set(True)
        tool.dark_threshold_var.set('10000')
        tool.bright_threshold_var.set('50000')
        tool.start_analysis()
        settle(root, tool)
        assert [r.percent for r in tool.results] == [25, 50, 25], tool.status_var.get()
        tool.add_current_result_to_batch()
        single = directory / '분석.xlsx'
        with patch.object(filedialog, 'asksaveasfilename', return_value=str(single)):
            tool.save_xlsx()
        book = load_workbook(single)
        try:
            sheet = book.active
            assert sheet['A2'].data_type == 's' and sheet['A2'].value == source.name
            assert sheet['B1'].data_type == 's' and sheet['B1'].value == '=1+1(%)'
            assert [sheet[k].value for k in ('B2', 'C2', 'D2')] == [25, 50, 25]
            assert len(sheet._images) == 1
        finally:
            book.close()
        tool.dark_threshold_var.set('35000')
        tool.start_analysis()
        settle(root, tool)
        assert [r.percent for r in tool.results] == [75, 0, 25]
        tool.add_current_result_to_batch()
        batch = directory / '누적.xlsx'
        with patch.object(filedialog, 'asksaveasfilename', return_value=str(batch)):
            tool.save_batch_xlsx()
        book = load_workbook(batch)
        try:
            sheet = book.active
            assert [sheet[k].value for k in ('A5', 'B5', 'A6', 'B6')] == ['Mean', 50, 'Std', 35.36]
            assert len(sheet._images) == 2
        finally:
            book.close()
        tool.class_name_vars[0].set('탄소')
        settle(root, tool)
    return dict(passed=True, native_drop=True, roi_16bit=True, xlsx_images=True, batch_statistics=True)
