"""Real Tk and Excel round trip, including replacement while a worker is running."""
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image

SUITE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SUITE), str(SUITE / '배포_빌드')]
# Historical in-process behavior of 1.14.5. See test_studio_sem for the live bridge.
sys.path.insert(0, str(SUITE / 'tests' / 'legacy_1145'))
from sem_legacy_checks import verify, settle
import sem_1145
from suite_ui import SuiteApp, create_root


def test_legacy_sem_embedded(tmp_path, monkeypatch):
    root = create_root()
    root.withdraw()
    errors = []
    app = SuiteApp(root, test_mode=True, settings_path=tmp_path / 'settings.json')
    root.report_callback_exception = lambda typ, exc, tb: errors.append(exc)
    release = threading.Event()
    started = threading.Event()
    try:
        app.specs['sem']['controller'] = 'ColorAreaAnalyzerApp'
        module = sem_1145
        app.mount_tool('sem', module)
        assert verify(root, app, tmp_path)['passed']
        tool = app.controllers['sem']
        from openpyxl import load_workbook
        for first, second in (('A', 'A'), ('B', 'A'), ('A', 'B')):
            tool.class_name_vars[0].set(first)
            tool.class_name_vars[1].set(second)
            tool.refresh_batch_tree()
            assert list(map(float, tool.batch_tree.item('0', 'values')[1:])) == [25, 50, 25]
            saved = tmp_path / 'renamed.xlsx'
            tool._write_area_percent_xlsx(saved, tool.batch_results)
            book = load_workbook(saved)
            try:
                sheet = book.active
                assert [sheet[k].value for k in ('B1', 'C1')] == [first + '(%)', second + '(%)']
                assert [sheet[k].value for k in ('B2', 'C2', 'B3', 'C3')] == [25, 50, 75, 0]
                assert [sheet[k].value for k in ('B5', 'C5', 'D5')] == [50, 25, 25]
            finally:
                book.close()
        settle(root, tool)
        for sync in (False, True):
            tool.sync_view_var.set(sync)
            view = dict(fit_mode=False, center_x=20., center_y=15., scale=3.5 if sync else 2.)
            (tool.original_canvas if sync else tool.segmented_canvas).apply_view_state(view)
            tool.start_analysis()
            settle(root, tool)
            root.update()
            assert tool.segmented_canvas.get_view_state() == view
        old = module.analyze_threshold

        def slow(*args, **kwargs):
            started.set()
            assert release.wait(10)
            return old(*args, **kwargs)

        monkeypatch.setattr(module, 'analyze_threshold', slow)
        tool.start_analysis()
        assert started.wait(3)
        other = tmp_path / 'second.png'
        Image.fromarray(np.full((32, 48), 150, dtype=np.uint8)).save(other)
        tool.load_image_from_path(other)
        assert not tool.results and tool.segmented_rgb8 is None and tool.label_mask_uint16 is None
        tool.dark_threshold_var.set('100')
        tool.bright_threshold_var.set('200')
        tool.start_analysis()
        release.set()
        settle(root, tool)
        assert [r.percent for r in tool.results] == [0, 100, 0]
        tool.start_analysis()
        tool.stop_analysis()
        settle(root, tool)
        assert not tool.results and tool.segmented_rgb8 is None
        assert len(tool.batch_results) == 2
        assert not errors
    finally:
        release.set()
        app.request_close(confirm=False)
