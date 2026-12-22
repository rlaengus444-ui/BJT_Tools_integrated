"""Cross-tool regressions using simulated actions and private test directories."""
from concurrent.futures import Future
import csv
import json
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from suite_loader import ToolLoader


@pytest.fixture
def loader():
    tools = ToolLoader()
    try:
        yield tools
    finally:
        tools.release()


@pytest.mark.parametrize('arrangement', [False, True])
def test_edit_in_other_window_cannot_tear_inputs(tmp_path, arrangement):
    from suite_settings_store import SettingsConflict, SettingsStore
    def view(k, x, y, independent=0):
        model = dict(sources={}, source_by_folder={}, placement_order=[], placements={},
                     selected_id=k, copied_id=None, current_layer=0)
        if k:
            model['sources'][k] = dict(source_id=k, images=[k+'.png'], folder=k)
            model['source_by_folder'][k] = k
            model['placements'][k] = dict(placement_id=k, source_id=k, label=k,
                                          x=0, y=0, visible=True, rotation=0)
            model['placement_order'] = [k]
        return dict(schema_version=1, variables=dict(dpi_x_var=x, dpi_y_var=y, other=independent),
                    inputs=model)
    path = tmp_path/'profile.json'
    base = view(None, 400, 400)
    store = SettingsStore(path)
    store.set_tool('arrange', base)
    store.save()
    a, b = SettingsStore(path), SettingsStore(path)
    for window in a, b:
        window.track_tool('arrange', base)
    first = view('A', 400, 400) if arrangement else view(None, 400, 800)
    a.set_tool('arrange', first)
    b.set_tool('arrange', view('B', 400, 400, 5) if arrangement else view(None, 300, 400, 5))
    a.save()
    with pytest.raises(SettingsConflict):
        b.save()
    latest = SettingsStore(path).tool_state('arrange')
    assert latest['inputs'] == first['inputs']
    assert latest['variables'] == {**first['variables'], 'other': 5}


def test_ir_image_consumer_rechecks_inputs_under_lease(tmp_path, monkeypatch):
    from ir_feedback import slice_data
    from slice_file_safety import reserve_folders
    photo = tmp_path/'1.png'
    photo.write_bytes(b'old')
    def analyze(*args, **kwargs):
        photo.write_bytes(b'new content')
    monkeypatch.setattr(slice_data, '_analyze_files', analyze)
    with reserve_folders('writer', write=[tmp_path]):
        with pytest.raises((RuntimeError, ValueError, OSError)):
            slice_data.analyze([photo], None)
    assert photo.read_bytes() == b'old'
    with pytest.raises(RuntimeError, match='변경'):
        slice_data.analyze([photo], None)


def test_number_and_copy_disambiguation(tmp_path, loader):
    from ir_feedback.slice_data import _mapping
    from layer_numbers import number, ambiguous
    for name, n in [('25.png', 25), ('0025.png', 25), ('A2.png', 2), ('0.png', 0)]:
        assert number(name) == n and not ambiguous(name)
    assert number('25_1.png') == 25
    config = NS(numbering='filename', first_layer=1)
    for name in ['25_1.png', '-1.png']:
        assert ambiguous(name)
        with pytest.raises(ValueError, match='모호'):
            _mapping([name], config)
    with pytest.raises(ValueError, match='중복'):
        _mapping(['0025.png','25.png'], config)
    assert _mapping(['25_1.png'], NS(numbering='sequence', first_layer=5)) == [(5,'25_1.png')]
    Image.new('L', (2, 2)).save(tmp_path/'25_1.png')
    with pytest.raises(RuntimeError):
        loader.load('exchanger').build_number_file_map(tmp_path)


@pytest.mark.parametrize('change', ['insert','delete','replace','preserve_timestamp'])
def test_inspected_file_set_survives_only_unchanged(tmp_path, change):
    from studio_checks import Plan, inspect, verify_preview
    from slice_stack_publish import MAPPING_SCHEMA, MAPPING_NAME
    p = tmp_path/'001.bmp'
    Image.new('L', (8, 8)).save(p)
    (tmp_path/MAPPING_NAME).write_text(json.dumps(dict(schema=MAPPING_SCHEMA, warnings=['review'],
        layers=[dict(output=p.name)])), encoding='utf8')
    audit = inspect(Plan(tmp_path, ('numbers',), first=2, last=2), align=None, event=Event(), progress=lambda *a: None)
    assert 'review' in str(audit.issues)
    verify_preview(audit, [p])
    if change == 'delete':
        p.unlink()
    elif change == 'preserve_timestamp':
        import os
        before = p.stat()
        Image.new('L', (8,8), 22).save(p)
        os.utime(p, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert before.st_size == p.stat().st_size
    else:
        other = tmp_path/'002.png'
        Image.new('L', (8, 8), 255).save(other)
        if change == 'replace':
            other.replace(p)
    with pytest.raises(ValueError, match='다시 검사'):
        verify_preview(audit, [p])


def test_thermal_csv_names_last_success_and_requires_confirmation(tmp_path, loader):
    export = loader.load('thermal').ThermalGUI._export_csv
    result = MagicMock()
    result.time_min = [1.]
    original = NS(lx_mm=90, ly_mm=80, lz_mm=70)
    dialogs = MagicMock()
    target = tmp_path/'old.csv'
    dialogs.asksaveasfilename.return_value = str(target)
    ctl = NS(_dialogs=dialogs, running=True, result=result, _previous_result=False,
             _last_success=('s1', original, 'time1'), _collect_inputs=lambda: NS(lx_mm=19))
    export(ctl)
    dialogs.asksaveasfilename.assert_not_called()
    ctl.running = False
    dialogs.askyesno.return_value = False
    export(ctl)
    dialogs.askyesno.assert_called_once()
    assert not target.exists()
    ctl._previous_result = True
    ctl._collect_inputs = lambda: original
    dialogs.askyesno.return_value = True
    export(ctl)
    assert dialogs.askyesno.call_count == 2
    with target.open(encoding='utf-8-sig', newline='') as stream:
        row, = csv.DictReader(stream)
    assert (row['run_id'], row['previous_result'], row['lx_mm']) == ('s1','True','90')


def test_sem_view_switch_is_not_a_review(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'sources'))
    from sem_session import ResultStatus
    app = NS(_snapshot={'__quality':'완료'})
    rows = {0:('완료',(1,79,20)), 1:('검토 필요',(2,80,18))}
    group = NS(running=False, paths=['a','b'], rows=rows, summary=NS(get=lambda: str(rows)))
    r = ResultStatus()
    assert r.read(app, None, False, '대기') == '완료'
    single = r.analysis_id
    assert r.read(app, group, False, '대기') == '확인 필요'
    batch = r.analysis_id
    assert (r.included, r.total) == (1, 2) and batch != single
    rows[1] = ('완료',(2,80,18))
    assert r.read(app, group, False, '대기') == '완료'
    assert (r.analysis_id, r.revision, r.included) == (batch, 1, 2)
    seq = r.seq
    r.read(app, None, False, '대기')
    assert (r.analysis_id, r.revision, r.seq, r.total) == (single, 0, seq, 1)


def test_recoater_tracks_retired_running_work(loader):
    from studio_activity import activity
    task = Future()
    task.set_running_or_notify_cancel()
    ctl = MagicMock(is_playing=False, _loading=False, _closed=False, _model_future=task, _comparison_future=None)
    loader.load('recoater').RecoaterApp._schedule_rebuild(ctl)
    assert task.running() and ctl._model_future is None and activity('recoater', ctl).busy
    task.set_result('discard')
    assert not activity('recoater', ctl).busy


@pytest.mark.parametrize('order', [0, 1])
def test_loaders_keep_distinct_names_and_signed_z(order):
    from studio_profiles import validate
    pair = [ToolLoader(), ToolLoader()]
    try:
        modules = [loader.load('sequence_z') for loader in pair]
        assert modules[0].__name__ != modules[1].__name__
        pair[order].release()
        active = modules[1-order]
        assert sys.modules[active.__name__] is active
        data = dict(initial_z='-1', feeding_drop='0.6', recoating_rise='0')
        assert validate(data) == data
        assert active.calculate_z(active.SequenceZSettings(**data), 2) is not None
        with pytest.raises(ValueError):
            validate(dict(initial_z='nan'))
    finally:
        for loader in pair:
            loader.release()


@pytest.mark.parametrize("order", [["A", "A"], [], ["missing"]])
def test_bad_placement_list_never_restores_half_a_layout(loader, order):
    from suite_state import _restore_collections
    m = loader.load('arrange')
    app = m.SliceLayoutApp.__new__(m.SliceLayoutApp)
    app.placements = {"existing": None}
    data = dict(sources={"a":dict(source_id="a", folder="x", images=["x/1.png"])},
                placements={"A":dict(placement_id="A", source_id="a", label="a")}, placement_order=order)
    with pytest.raises(ValueError, match="배치"):
        _restore_collections("arrange", app, data)
    assert app.placements == {"existing": None}


def test_split_packages_import_in_both_orders():
    import subprocess
    modules = ("chitu_overlap.chitubox","chitu_overlap.geometry","chitu_overlap.seams",
               "ir_feedback.observed_session","ir_feedback.session","powdernest.geometry",
               "powdernest.interlocking","powdernest.native","powdernest.optimizer","powdernest.precision")
    for order in (modules, modules[::-1]):
        command = "import sys;sys.path.insert(0,sys.argv[1]);import " + ",".join(order)
        subprocess.run([sys.executable, "-I", "-B", "-c", command, str(ROOT)],
                       check=True, capture_output=True, timeout=60)


def test_cli_cannot_report_success_during_write(tmp_path, monkeypatch, capsys):
    from slice_file_safety import reserve_folders
    import slice_compare_cli
    left, right = tmp_path/'A', tmp_path/'B'
    for folder in (left, right):
        folder.mkdir()
        Image.new('L', (7, 7), 7).save(folder/'1.png')
    for path_a, path_b in [(left, right), (left/'1.png',right/'1.png')]:
        monkeypatch.setattr(sys, 'argv', ['compare', str(path_a), str(path_b)])
        with reserve_folders('writer', write=[left]):
            assert slice_compare_cli.main() == 2
            assert 'writer' in capsys.readouterr().err
        assert slice_compare_cli.main() == 0


def test_mapping_rejects_different_content_with_same_name(tmp_path):
    import slice_stack_publish as pub
    from slice_file_safety import reserve_folders
    from studio_checks import Plan, inspect
    source, dest = tmp_path/'source', tmp_path/'dest'
    source.mkdir()
    photo = source/'a.png'
    Image.new('L', (6, 7)).save(photo)
    noop = lambda: None
    with reserve_folders('output', write=[dest], recover_stacks=True) as refresh:
        with pub.staged_stack(dest, [photo], ['1.png'], {'.png'}, write_mapping=True, refresh=refresh) as stack:
            stack.write_layer('1.png', lambda f: f.write_bytes(photo.read_bytes()))
            stack.save_mapping({'layers':[{'output':'1.png'}]})
            stack.publish(refresh=refresh, validate_inputs=noop, check_cancelled=noop)
    def run():
        return inspect(Plan(dest, ('numbers',)), align=None, event=Event(), progress=lambda *a:None)
    assert not run().issues
    Image.new('L', (6, 7), 240).save(dest/'1.png')
    assert '대응표' in str(run().issues)


def test_z_profile_and_calculator_share_finite_decimal_contract(loader):
    from studio_profiles import validate
    calc = loader.load('sequence_z').SequenceZSettings
    for z in ('0','-0.001','0.12345678901234567890123','1_000.0'):
        raw = dict(initial_z=z, feeding_drop='0.6', recoating_rise='0.5')
        assert validate(raw) == raw
        assert str(calc(**raw).initial_z) == z.replace('_','')
    for value in ('NaN','Infinity','oops'):
        with pytest.raises(ValueError) as a:
            validate(dict(initial_z=value))
        with pytest.raises(ValueError) as b:
            calc(initial_z=value)
        assert str(a.value) == str(b.value)


def test_cli_ignores_owned_mapping_but_reports_foreign_files(tmp_path, monkeypatch):
    import slice_compare_cli
    from slice_stack_publish import MAPPING_NAME, MAPPING_SCHEMA
    a, b = tmp_path/'a', tmp_path/'b'
    for folder in [a, b]:
        folder.mkdir()
        Image.new('L', (4, 4)).save(folder/'1.png')
        (folder/MAPPING_NAME).write_text(json.dumps(dict(schema=MAPPING_SCHEMA, layers=[]), indent=2),
                                         encoding='utf8')
    monkeypatch.setattr(sys, 'argv', ['compare', str(a), str(b)])
    assert slice_compare_cli.main() == 0
    (a/MAPPING_NAME).write_bytes(b'not a BJT file')
    assert slice_compare_cli.main() != 0


def test_thermal_completion_and_error_keep_result_identity(loader):
    from queue import Queue
    thermal = loader.load('thermal').ThermalGUI
    ui = MagicMock(msg_queue=Queue(), running=True)
    ui._result_origin = lambda: thermal._result_origin(ui)
    ui._run_pending = ('first1234', NS(lx_mm=1, ly_mm=2, lz_mm=3))
    ui.msg_queue.put(('done', object()))
    thermal._poll_queue(ui)
    saved = ui._last_success
    assert saved[0] == 'first1234' and 'first123' in ui.status.config.call_args.kwargs['text']
    for reason in ('stopped by user', 'failed'):
        ui._run_pending = ('second', None)
        ui.msg_queue.put(('error', reason))
        thermal._poll_queue(ui)
        assert ui._last_success is saved and ui._previous_result and not ui.running
        assert 'first123' in ui.status.config.call_args.kwargs['text']


def test_overlay_preview_rebuilds_stale_index(tmp_path, loader):
    from studio_workflow import render_overlay
    engine = loader.load('overlay')
    folders = [tmp_path/key for key in ['A','B']]
    for index, folder in enumerate(folders):
        folder.mkdir()
        for name in ('1.png','3.png'):
            Image.new('L', (5, 5), 90 - index).save(folder/name)
    params = engine.Params(folders, tmp_path/'out', '정렬 순서 기준', 'grayscale max', '오류',
                           128, True, 0, 255, '첫 번째 폴더 파일명', True)
    jobs, name, _, _ = render_overlay(engine, params, 1)
    assert name == '3.png'
    for folder in folders:
        Image.new('L', (5, 5), 145).save(folder/'2.png')
    _, name, _, image = render_overlay(engine, params, 1, jobs)
    assert name == '2.png' and image.getpixel((0, 0)) == 145
