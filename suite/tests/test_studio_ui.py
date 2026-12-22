"""Windows/Tk integration tests. No devices, production profiles or user's images."""
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import studio_workflow as workflow
import studio_profiles as profiles
import suite_ui
from suite_ui import SuiteApp, create_root


def wait(root, predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        root.update()
        if predicate():
            return
        time.sleep(.015)
    raise TimeoutError('GUI condition timed out')


def mount(app, key):
    app.select_tool(key)
    wait(app.root, lambda: key in app.controllers or key in app.failures)
    assert not app.failures, app.failures
    return app.controllers[key]


def finish(app):
    try:
        if app.root.winfo_exists():
            app.request_close(confirm=False)
            wait(app.root, lambda: not app.root.winfo_exists())
    except tk.TclError as error:
        if 'destroy' not in str(error):
            raise
    assert not app.close_errors, app.close_errors


@pytest.fixture
def app(tmp_path, monkeypatch):
    errors = []
    def log(*args, **kwargs):
        errors.append(str(args))
    monkeypatch.setattr(messagebox, 'showerror', log)
    monkeypatch.setattr(messagebox, 'showwarning', log)
    monkeypatch.setattr(messagebox, 'showinfo', lambda *a, **k: None)
    monkeypatch.setattr(messagebox, 'askyesno', lambda *a, **k: False)
    root = create_root()
    root.withdraw()
    ui = SuiteApp(root, test_mode=True, settings_path=tmp_path/'profile.json')
    root.report_callback_exception = lambda kind, value, tb: errors.append(value)
    root.update()
    try:
        yield ui
    finally:
        finish(ui)
        assert not ui.loader.modules
        assert not errors


def inputs(base, repeated=False):
    folders = []
    for i, name in enumerate(('좌측','우측')):
        folder = base/name
        folder.mkdir()
        folders.append(folder)
        for k in range(10):
            image = Image.new('L',(100,80))
            ImageDraw.Draw(image).rectangle((10+30*i, 9, 26+(30 if repeated else 39)*i, 55), fill=255)
            image.save(folder/f"{k:04d}.png")
    return folders


def test_last_successful_handoff_blocks_changed_files_and_stale_layers(app, tmp_path, monkeypatch):
    from studio_checks import inspect
    errors = []
    monkeypatch.setattr(messagebox, 'showerror', lambda title, detail: errors.append(detail))
    folders = inputs(tmp_path)
    for layer in range(6, 10):
        (folders[1]/f'{layer:04d}.png').unlink()
    editor = mount(app, 'arrange')
    editor.canvas_width_var.set(100)
    editor.canvas_height_var.set(80)
    editor.apply_canvas_size()
    editor.add_folders(folders, 0, 0, step=0)
    path = tmp_path/'out'
    editor.output_folder_var.set(str(path))
    editor.length_mode_var.set('max')
    editor.start_export()
    wait(app.root, lambda: not app.busy('arrange', editor))
    assert not errors and len(workflow.output(editor).files) == 10
    editor.output_folder_var.set(str(folders[1]))
    workflow.transfer(app.studio, 'arrange', 'inspection')
    wait(app.root, lambda: 'inspection' in app.controllers and app.controllers['inspection'].source_var.get())
    view = app.controllers['inspection']
    plan = view.read_plan()
    assert plan.source == path and plan.completed is editor.completed_stack
    extra = path/'unexpected.png'
    extra.write_bytes(b'added')
    with pytest.raises(ValueError, match='출력 완료 후'):
        inspect(plan, align=None, event=threading.Event(), progress=lambda *_: None)
    extra.unlink()
    view.use_folder(path)
    assert view.read_plan().completed is None
    app.select_tool('arrange')
    app.root.update()
    before = {p: p.stat().st_mtime_ns for p in path.iterdir()}
    editor.output_folder_var.set(str(path))
    editor.length_mode_var.set('min')
    editor.start_export()
    wait(app.root, lambda: not app.busy('arrange', editor))
    assert len(errors) == 1 and '이번 출력에 없는' in errors[0]
    assert before == {p: p.stat().st_mtime_ns for p in path.iterdir()}
    with pytest.raises(ValueError, match='이번 실행'):
        workflow.output(editor)


@pytest.mark.parametrize('repeated', [False, True])
def test_end_to_end_editor_preview_output_inspect(app, tmp_path, repeated):
    root = app.root
    studio = app.studio
    folders = inputs(tmp_path, repeated)
    editor = mount(app, 'arrange')
    editor.canvas_width_var.set(100)
    editor.canvas_height_var.set(80)
    editor.apply_canvas_size()
    editor.add_folders(folders, 0, 0, step=0)
    assert len(editor.placement_order) == 2
    editor.undo_last_action()
    assert not editor.sources and not editor.placement_order
    editor.redo_last_action()
    assert len(editor.placement_order) == 2
    editor.duplicate_selected()
    assert len(editor.placement_order) == 3
    editor.undo_last_action()
    assert len(editor.placement_order) == 2
    workflow.transfer(studio, 'arrange', 'overlay')
    wait(root, lambda: len(getattr(app.controllers.get('overlay'), 'folders', [])) == 2)
    overlay = app.controllers['overlay']
    assert str(app.notebook.tab(app.pages['arrange'], 'state')) == 'hidden'
    overlay.undo_last_action()
    assert not overlay.folders
    overlay.redo_last_action()
    assert overlay.folders == folders
    overlay.output_dir_var.set(str(tmp_path/'fast'))
    engine = app.loader.modules['overlay']
    _, _, size, pixels = workflow.render_overlay(engine, overlay.parse_params(preview=True), 0)
    assert size == (100,80) and not (tmp_path/'fast').exists()
    overlay.start()
    assert studio.tasks.active.get('overlay')
    studio.hide_tab('overlay')
    wait(root, lambda: not app.busy('overlay', overlay))
    assert studio.tasks.history[0].status == '완료'
    assert len(workflow.output(overlay).files) == 10
    with Image.open(tmp_path/'fast'/'0000.png') as result:
        np.testing.assert_array_equal(np.asarray(result), np.asarray(pixels))
    app.select_tool('arrange')
    root.update()
    editor.output_folder_var.set(str(tmp_path/'canvas'))
    editor.start_export()
    wait(root, lambda: not app.busy('arrange',editor))
    assert studio.tasks.history[0].key == 'arrange' and studio.tasks.history[0].status == '완료'
    workflow.transfer(studio, 'arrange', 'inspection')
    wait(root, lambda: 'inspection' in app.controllers and app.controllers['inspection'].source_var.get())
    view = app.controllers['inspection']
    assert not view.audit and not view.is_busy
    view.use_folder(tmp_path/'fast', view.other_var)
    for check in view.checks.values():
        check.set(True)
    view.by_layer_var.set(True)
    view.switch_var.set('5')
    view.report_var.set(str(tmp_path/'reports'))
    view.dpi_y_var.set('800')
    view.start()
    wait(root, lambda: not app.busy('inspection', view))
    assert set(view.audit.results) == set(view.checks)
    assert view.plan.dpi == (400, 800)
    assert len(view.audit.reports) == 2 and all(f.is_file() for f in view.audit.reports)
    assert '픽셀 일치 10 / 10' in view.audit.results['compare']
    pairs = [item for item in view.audit.issues if item.stage == 'compare']
    assert len(pairs) == 10 and all('픽셀 일치' in item.message for item in pairs)
    # Two identical, evenly spaced rectangles cannot be uniquely registered.
    other = [item for item in view.audit.issues if item.stage != 'compare']
    assert len(other) == (10 if repeated else 0)
    assert all(item.stage in ('motion','boundary') and '판단 보류' in item.message for item in other)
    assert len(studio.tasks.history) == 3 and not studio.tasks.active
    assert any(r['role']=='output' and r['key']=='arrange' for r in studio.recent.items)
    assert any(r['role']=='compare' and r['key']=='inspection' for r in studio.recent.items)


def test_tab_isolation_redo_and_recent_reopen(app, tmp_path):
    left, right = inputs(tmp_path)
    overlay = mount(app, 'overlay')
    overlay.add_folder_paths([left])
    overlay.add_folder_paths([right])
    assert len(overlay.folders) == 2
    text = tk.Entry(app.hosts['overlay'])
    app.bindings.dispatch('<Control-z>', SimpleNamespace(widget=text))
    assert len(overlay.folders) == 2
    app.bindings.dispatch('<Control-z>', SimpleNamespace(widget=overlay.folder_listbox))
    assert overlay.folders == [left]
    app.bindings.dispatch('<Control-y>', SimpleNamespace(widget=overlay.folder_listbox))
    assert overlay.folders == [left,right]
    overlay.undo_last_action()
    overlay.clear_folders()
    assert not overlay.redo_stack and not overlay.folders
    overlay.undo_last_action()
    assert overlay.folders == [left]
    view = mount(app, 'inspection')
    app.bindings.dispatch('<Control-z>', SimpleNamespace(widget=overlay.folder_listbox))
    assert overlay.folders == [left]
    recent = app.studio.recent
    recent.add('inspection', [left], 'compare')
    recent.add('inspection', [left], 'compare')
    assert sum(r['key']=='inspection' and r['role']=='compare' for r in recent.items) == 1
    assert recent.open(recent.items[0])
    app.root.update()
    assert view.other_var.get() == str(left) and view.checks['compare'].get() and not view.is_busy
    assert not recent.open(dict(key='inspection', path=str(tmp_path/'deleted'), role='source'))
    recent.add('arrange', [tmp_path / f'p{n}' for n in range(44)])
    assert len(recent.items) == 30
    recent.action('clear')
    assert not recent.items and left.is_dir() and right.is_dir()


def test_profiles_are_per_tool_and_never_start_jobs(app):
    options = dict(profiles.FACTORY['M2 · 멀티'], **profiles.FACTORY['M1 · Z 시퀀스'],
                   size_x='250', size_y='200', size_z='240')
    for key in profiles.TARGETS:
        panel = mount(app, key)
        changes = profiles.proposed(key, panel, options)
        profiles.apply_changes(key, panel, changes)
        for _, var, expected in changes:
            assert float(var.get()) == float(expected)
    assert app.controllers['inspection'].dpi_y_var.get() == '800'
    assert not app.studio.tasks.active
    for invalid in (dict(width=1), dict(layer='nan'), dict(dpi_x='-1', dpi_y='100'),
                    dict(size_z='1e1000'), {}, dict(width='3.2', height='4')):
        with pytest.raises(ValueError):
            profiles.validate(invalid)
    blocked = SimpleNamespace(sources={'part':SimpleNamespace(kind='stl',dpi_x=400,dpi_y=400,layer_height_mm=.1)})
    with pytest.raises(ValueError, match='STL'):
        profiles.proposed('arrange', blocked, options)


def test_quick_job_and_background_stop_restart(app, tmp_path, monkeypatch):
    left, right = inputs(tmp_path)
    view = mount(app, 'inspection')
    view.use_folder(left)
    start = threading.Event()
    module = app.loader.modules['inspection']
    original = module.inspect
    def slow(plan, **kwargs):
        start.set()
        assert kwargs['event'].wait(10)
        return original(plan, **kwargs)
    monkeypatch.setattr(module, 'inspect', slow)
    view.start()
    assert start.wait(5)
    overlay = mount(app, 'overlay')
    overlay.add_folder_paths([right])
    assert app.can_stop('inspection') and not app.can_stop('overlay')
    app.stop_key('inspection')
    wait(app.root, lambda: not view.is_busy)
    assert view.audit.cancelled and app.studio.tasks.history[0].status == '중단'
    assert not overlay.cancel_event.is_set()
    monkeypatch.setattr(module, 'inspect', original)
    app.select_tool('inspection')
    app.root.update()
    view.start()
    wait(app.root, lambda: not view.is_busy)
    assert [j.status for j in app.studio.tasks.history] == ['완료', '중단']
    assert app.studio.tasks.notice and app.studio.banner.winfo_manager()
    assert not app.studio.tasks.active


def test_worker_callbacks_do_not_touch_tk_and_tab_close_does_not_drop_work(app):
    ctl = mount(app, 'inspection')
    host = app.hosts['inspection']
    seen = []
    def background():
        ctl._task_event('시작', 'worker')
        ctl._task_event('완료', 'done')
        host.after(0, lambda: seen.append(threading.get_ident()))
        ticket = host.after(0, lambda: seen.append('should not run'))
        host.after_cancel(ticket)
    worker = threading.Thread(target=background)
    worker.start()
    worker.join(2)
    assert not worker.is_alive()
    assert not app.studio.tasks.history
    app.studio.hide_tab('inspection')
    wait(app.root, lambda: seen)
    assert seen == [threading.get_ident()]
    assert [r.status for r in app.studio.tasks.history] == ['완료']
    assert app.active_tool() is None
    assert app.controllers['inspection'].root.winfo_exists()


def test_packing_export_waits_and_distinguishes_partial_and_invalid(app):
    panel = mount(app, 'nesting')
    started, release = threading.Event(), threading.Event()
    def saving(cancel, progress):
        started.set()
        assert release.wait(5)
        return 'saved'
    panel._launch('export', saving)
    try:
        assert started.wait(3)
        assert not app.can_stop('nesting') and panel.stop_button.instate(['disabled'])
        app.stop_key('nesting')
        panel.stop()
        assert not app.signal_stop(panel)
        assert not panel.cancel_event.is_set() and panel.is_busy
    finally:
        release.set()
    wait(app.root, lambda: not panel.is_busy)
    assert app.studio.tasks.history[0].status == '완료'
    panel.task_kind = 'optimize'
    for valid, complete, expected in ((False, True, '오류'), (True, False, '확인 필요'), (True, True, '완료')):
        panel.snapshot = SimpleNamespace(result=SimpleNamespace(validation=dict(valid=valid, complete=complete)))
        assert panel._outcome() == expected
    panel.snapshot = panel.task_kind = None


def test_anisotropic_stl_rotations_cannot_change_dimensions_silently(app, tmp_path, monkeypatch):
    editor = mount(app, 'arrange')
    module = app.loader.modules['arrange']
    tile = tmp_path/'square.png'
    Image.new('L', (400, 800), 255).save(tile)
    src = module.SourceSet('id', tmp_path, [tile], kind='stl', dpi_x=400, dpi_y=800)
    placement = module.Placement('part', 'id', 'square')
    for angle in (0, 180):
        placement.rotation = angle
        layer = module.compose_layer((800,800), {'id':src}, [placement], 0, 'max')
        assert layer.getbbox() == (0, 0, 400, 800)
    placement.rotation = 90
    with pytest.raises(ValueError, match='DPI'):
        module.compose_layer((800,800), {'id':src}, [placement], 0, 'max')
    editor.sources, editor.placements = {'id':src}, {'part':placement}
    editor.placement_order, editor.selected_id = ['part'], 'part'
    messages = []
    monkeypatch.setattr(messagebox, 'showwarning', lambda _, detail: messages.append(detail))
    editor.start_export()
    assert not editor.export_active and 'DPI' in messages[0]
    placement.rotation = 0
    monkeypatch.setattr(editor, '_focus_is_text_input', lambda: False)
    monkeypatch.setattr(editor, '_placement_from_canvas_event', lambda event: 'part')
    editor._rotate_wheel(SimpleNamespace(delta=120))
    assert placement.rotation == 0 and 'DPI' in editor.status_var.get()
    src.dpi_y = 400
    assert not module.distorts_stl(src, 90)
    src.dpi_y, src.kind = 800, 'folder'
    assert not module.distorts_stl(src, 90)


def test_unconfirmed_worker_end_cannot_be_recorded_as_success(app, monkeypatch):
    ctl = mount(app, 'inspection')
    tasks = app.studio.tasks
    ctl.is_busy = True
    tasks.tick()
    ctl.is_busy = False
    tasks.tick()
    tasks.active['inspection'].idle_at -= 3
    tasks.tick()
    assert not tasks.active and tasks.history[0].status == '종료'
    assert not tasks.notice


def test_cancel_during_two_writes_drains_before_restart(app, tmp_path, monkeypatch):
    from slice_file_safety import reserve_folders
    from slice_stack_publish import StagedStack
    from studio_checks import Plan, inspect
    ctl = mount(app, 'arrange')
    engine = app.loader.modules['arrange']
    ctl.canvas_width_var.set(100)
    ctl.canvas_height_var.set(80)
    ctl.apply_canvas_size()
    ctl.add_folders(inputs(tmp_path), 0, 0, step=0)
    folder = tmp_path / 'drain'
    folder.mkdir()
    for index in range(1, 11):
        Image.new('L', (100, 80), 11).save(folder / f'{index}.png')
    previous = {p.name: p.read_bytes() for p in folder.glob('*.png')}
    ctl.output_folder_var.set(str(folder))
    entered = threading.Barrier(3)
    first, second = threading.Event(), threading.Event()
    real_write = StagedStack.write_layer

    def block(stage, name, writer, **checks):
        entered.wait(timeout=6)
        assert (first if name == '1.png' else second).wait(8)
        return real_write(stage, name, writer, **checks)

    with monkeypatch.context() as m:
        m.setattr(engine, 'recommended_export_workers', lambda size: 2)
        m.setattr(StagedStack, 'write_layer', block)
        ctl.start_export()
        worker = ctl._suite_export_worker
        try:
            entered.wait(timeout=6)
            ctl.cancel_export()
            first.set()
            wait(app.root, lambda: ctl.progress_var.get() > 0, 5)
            assert {p.name: p.read_bytes() for p in folder.glob('*.png')} == previous
            assert ctl.export_active and app.busy('arrange', ctl)
            assert app.studio.tasks.active['arrange'].status == '진행 중'
            with pytest.raises(RuntimeError, match='배치·합성'):
                inspect(Plan(folder, ('numbers',)), align=None, event=threading.Event(), progress=lambda *_: None)
            with pytest.raises(RuntimeError, match='배치·합성'):
                with reserve_folders('another writer', write=[tmp_path/'좌측']):
                    pytest.fail('An active input was not protected')
            ctl.start_export()
            assert ctl._suite_export_worker is worker and ctl.export_cancel.is_set()
        finally:
            first.set()
            second.set()
        wait(app.root, lambda: not app.busy('arrange', ctl))
    assert {p.name: p.read_bytes() for p in folder.glob('*.png')} == previous
    assert not list(folder.glob('.bjt-*'))
    with reserve_folders('available', write=[folder]):
        pass
    assert app.studio.tasks.history[0].status == '중단'
    assert '2장' in app.studio.tasks.history[0].text
    ctl.output_folder_var.set(str(tmp_path/'retry'))
    ctl.start_export()
    wait(app.root, lambda: not app.busy('arrange', ctl))
    assert len(list((tmp_path/'retry').glob('*.png'))) == 10
    assert [job.status for job in app.studio.tasks.history] == ['완료', '중단']


def test_overlay_waits_for_an_explicit_mapping_decision(app, tmp_path):
    left, right = inputs(tmp_path)
    (right / '0002.png').rename(right / '0010.png')
    overlay = mount(app, 'overlay')
    overlay.add_folder_paths([left, right])
    output = tmp_path / 'confirmed-overlay'
    overlay.output_dir_var.set(str(output))

    def dialogs():
        return [child for child in app.root.winfo_children() if isinstance(child, tk.Toplevel)
                and '레이어 대응 확인' in child.title()]

    def descendants(widget):
        for child in widget.winfo_children():
            yield child
            yield from descendants(child)

    def choose(text):
        wait(app.root, dialogs)
        dialog, = dialogs()
        controls = list(descendants(dialog))
        review, = (child for child in controls if isinstance(child, tk.Text))
        assert '0002.png   →   [1] 0002.png  |  [2] 0003.png' in review.get('1.0', 'end')
        assert app.busy('overlay', overlay) and not output.exists()
        button, = (child for child in controls if child.winfo_class() == 'TButton' and child.cget('text') == text)
        button.invoke()
        wait(app.root, lambda: not app.busy('overlay', overlay))

    overlay.start()
    choose('합성 취소')
    assert not output.exists() and overlay.completed_stack is None
    overlay.start()
    choose('대응 확인 후 합성')
    assert len(overlay.completed_stack.files) == 10


def test_stale_arrangement_cannot_export_incomplete_stack(app, tmp_path, monkeypatch):
    view = mount(app, 'arrange')
    folders = inputs(tmp_path)
    Image.new('L', (100,80)).save(folders[0]/'.bjt-pending.png')
    view.add_folders(folders, 0, 0)
    assert all(len(src.images)==10 for src in view.sources.values())
    out = tmp_path/'incomplete'
    view.output_folder_var.set(str(out))
    Image.new('L',(100,80)).save(folders[0]/'0010.png')
    seen = []
    monkeypatch.setattr(messagebox, 'showerror', lambda title, text: seen.append(text))
    view.start_export()
    wait(app.root, lambda: not app.busy('arrange', view))
    assert len(seen)==1 and '목록이 바뀌었습니다' in seen[0]
    assert not out.exists() and app.studio.tasks.history[0].status=='오류'


def test_tiff_persisted_inputs_not_restored_to_inspection(app, tmp_path):
    from suite_state import restore_inputs
    valid = str(tmp_path / 'layer1.png')
    hidden = [str(tmp_path / 'layer2.tiF'), str(tmp_path / 'layer3.tIFf')]
    compare = mount(app, 'compare')
    align = mount(app, 'alignment')
    assert not restore_inputs('compare', compare, dict(inputs=dict(
        left_paths=hidden + [valid], right_paths=hidden)))
    assert compare.left.paths == [valid] and not compare.right.paths
    assert not restore_inputs('alignment', align, dict(inputs=dict(source=hidden + [valid])))
    assert align.source == [valid]
    recent = app.studio.recent
    recent.add('compare', hidden)
    recent.add('alignment', hidden)
    assert not recent.items
    recent.add('sem', hidden)
    assert [item['path'] for item in recent.items] == hidden


def test_release_preserves_other_loader_and_releases_aliases(app, monkeypatch):
    from types import ModuleType
    mount(app, 'inspection')
    module = app.loader.modules['inspection']
    other = ModuleType(module.__name__)
    monkeypatch.setitem(sys.modules, '_bjt_test_owned_alias', module)
    monkeypatch.setitem(sys.modules, module.__name__, other)
    finish(app)
    assert sys.modules[module.__name__] is other
    assert '_bjt_test_owned_alias' not in sys.modules
    # Do not let monkeypatch restore a dead suite object at teardown.
    monkeypatch.undo()
    if sys.modules.get(module.__name__) is module:
        del sys.modules[module.__name__]


def test_close_disarms_pending_toplevel_collection(app):
    root = app.root
    def callbacks():
        return {k for k in root.tk.call('after', 'info')
                if root.tk.call('after', 'info', k)[0].endswith('collect')}
    for _ in range(3):
        box = tk.Toplevel(root)
        box.withdraw()
        box.destroy()
    assert len(callbacks()) == 1
    finish(app)
    assert not callbacks()
