"""VLD4 geometry, decoder, and canonical suite entry points on synthetic scans."""

import hashlib
import json
from pathlib import Path
import sys
import threading
import tkinter as tk

import numpy as np
import pytest

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
sys.path.insert(0, str(SUITE / '배포_빌드'))

from bjt_vld4.inspection import fit_rectangle, find_specimens, load_scan, make_reference, merge_specimens
from bjt_vld4.scan_io import ConversionError, OperationCancelled, save_stl
from frozen_vld4 import mesh_xml, open_box, tilt, verify, vld4_bytes
from suite_state import capture_inputs
from suite_ui import SuiteApp, create_root


def test_reference_is_right_handed_and_uses_projected_x():
    basis = make_reference([0, 1e200, 1e200], [0, 0, 1e-200])
    np.testing.assert_array_equal(basis, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(basis.T @ basis, np.eye(3))
    assert np.linalg.det(basis) == 1
    for x, z in (([0, 0, -1], [0, 0, 1]), ([0, 0, 0], [0, 0, 1]),
                 ([1, 0, 0], [0, np.nan, 1]), ([1, 0], [0, 1])):
        with pytest.raises(ValueError):
            make_reference(x, z)


def test_tilted_open_bottom_uses_better_fit_and_retains_number():
    box, faces = open_box()
    reference = tilt()
    box = box @ reference.T + [10, -8, 20]
    auto = find_specimens(box, faces)
    custom = find_specimens(box, faces, reference=reference)
    assert len(auto) == len(custom) == 1
    assert auto[0].measure('Z', reference) is None
    auto[0].number = 2
    fitted, = merge_specimens(auto, custom)
    assert fitted is custom[0] and fitted.number == 2
    measurement = fitted.measure('Z', reference)
    assert measurement.note == '하단 경계 추정'
    assert measurement.length == pytest.approx(8)
    np.testing.assert_allclose(measurement.end - measurement.start, reference[:, 2] * 8)
    np.testing.assert_allclose(fitted.anchor, [10, -8, 20] + reference[:, 2] * 4)


def test_upright_open_bottom_keeps_its_rim_when_custom_axis_is_oblique():
    box, faces = open_box()
    reference = tilt()
    auto = find_specimens(box, faces)
    custom = find_specimens(box, faces, reference=reference)
    assert len(auto) == len(custom) == 1
    assert custom[0].measure('Z', reference) is None
    fitted, = merge_specimens(auto, custom)
    assert fitted is auto[0]
    measurement = fitted.measure('Z', reference)
    expected = 8 / reference[2, 2]
    assert measurement.note == '하단 경계 추정'
    assert measurement.length == pytest.approx(expected)
    np.testing.assert_allclose(measurement.end - measurement.start, reference[:, 2] * expected)


def test_axis_change_clears_selection_when_a_different_specimen_reuses_its_number(tmp_path):
    from bjt_vld4.app import Inspector

    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    reference = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    points, faces = open_box()
    source = tmp_path / 'opposite tilts.vld4'
    source.write_bytes(vld4_bytes(mesh_xml(
        np.vstack((points @ reference.T, points @ reference + [48, 0, 0])),
        np.vstack((faces, faces + len(points))),
    )))
    scan = load_scan(source)
    assert not scan.specimens
    try:
        root = create_root()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        root.withdraw()
        tool = Inspector(root)
        tool.reference = reference
        first = tool.find_for_reference(scan, reference)
        assert [part.face_ids[0] for part in first] == [0]
        tool.show_scan((scan, first))
        tool.select_specimen(1)
        second = tool.find_for_reference(scan, reference.T)
        assert [part.face_ids[0] for part in second] == [10]
        tool.apply_reference(reference.T, second)
        assert [part.number for part in scan.specimens] == [1]
        assert tool.selected is None and tool.viewer.selected is None
        assert not tool.table.selection()
    finally:
        root.destroy()


def test_dense_hull_only_projects_bounded_batches(monkeypatch):
    angles = np.linspace(0, 2 * np.pi, 1000, endpoint=False)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    rounded_box = np.sign(circle) * np.abs(circle)**.25 * [20, 10]
    ptp = np.ptp
    batch_shapes = []

    def observe(projected, *args, **kwargs):
        batch_shapes.append(projected.shape)
        return ptp(projected, *args, **kwargs)

    monkeypatch.setattr(np, 'ptp', observe)
    basis = fit_rectangle(rounded_box)
    assert basis is not None and len(batch_shapes) > 1
    assert all(batch <= 64 and batch * vertices <= 1_048_576
               for batch, vertices, _ in batch_shapes)
    assert np.prod(ptp(rounded_box @ basis, axis=0)) == pytest.approx(800, abs=.1)


def test_decoder_rejects_bad_indices_dtd_and_trailing_data(tmp_path):
    source = tmp_path / 'scan.vld4'
    vertices, faces = open_box()
    xml = mesh_xml(vertices, faces)
    source.write_bytes(vld4_bytes(xml))
    scan = load_scan(source)
    np.testing.assert_array_equal(scan.vertices, vertices)
    np.testing.assert_array_equal(scan.faces, faces)
    for bad in (vld4_bytes(b'<!DOCTYPE mesh []>' + xml), vld4_bytes(xml) + b'\0'):
        source.write_bytes(bad)
        with pytest.raises(ConversionError):
            load_scan(source)
    faces[0, 0] = len(vertices)
    source.write_bytes(vld4_bytes(mesh_xml(vertices, faces)))
    with pytest.raises(ConversionError, match='정점'):
        load_scan(source)


def test_stl_save_is_atomic_on_collision_and_cancel(tmp_path):
    source = tmp_path / 'scan.vld4'
    source.write_bytes(vld4_bytes(mesh_xml(*open_box())))
    scan = load_scan(source)
    output = tmp_path / 'scan.stl'
    output.write_bytes(b'keep existing contents')
    with pytest.raises(FileExistsError):
        save_stl(output, scan.buffers)
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(OperationCancelled):
        save_stl(output, scan.buffers, overwrite=True, cancel=cancel)
    assert output.read_bytes() == b'keep existing contents'
    assert not list(tmp_path.glob('vld4-*.tmp'))


def test_manifest_hashes_scope_vld4_dependencies_to_vld4(tmp_path, monkeypatch):
    import suite_loader

    manifest = suite_loader.read_manifest()
    scanner = next(tool for tool in manifest['tools'] if tool['id'] == 'vld4')
    assert all(row['valid'] for row in suite_loader.verify_sources())
    scoped = [row for row in manifest['dependencies'] if row.get('tools') == ['vld4']]
    assert {row['path'] for row in scoped} == {
        'bjt_vld4/__init__.py', 'bjt_vld4/inspection.py', 'bjt_vld4/scan_io.py', 'bjt_vld4/viewer.py',
    }

    source = b'class Tool:\n    pass\n'
    (tmp_path / 'tool.py').write_bytes(source)
    specs = [dict(scanner, id=key, source='tool.py', controller='Tool', sha256=hashlib.sha256(source).hexdigest())
             for key in ('recoater', 'vld4')]
    (tmp_path / 'engine.py').write_bytes(b'tampered')
    local = {'tools': specs, 'dependencies': [dict(scoped[0], path='engine.py')]}
    (tmp_path / 'source_manifest.json').write_text(json.dumps(local), encoding='utf-8')
    monkeypatch.setattr(suite_loader, 'BASE_DIR', tmp_path)
    loader = suite_loader.ToolLoader()
    assert loader.load('recoater').Tool
    with pytest.raises(RuntimeError, match='무결성'):
        loader.load('vld4')


def test_suite_mount_scan_exports_and_reopen_restores_only_vld4_inputs(tmp_path):
    from release_exe import require_vld4_check

    try:
        root = create_root()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    if not root._suite_dnd_available:
        root.destroy()
        pytest.skip('Native TkDND is unavailable')
    settings = tmp_path / 'profile' / 'settings.json'
    app = SuiteApp(root, test_mode=True, settings_path=settings)
    root.geometry('1280x800+0+0')
    app.mount_tool('vld4', app.loader.load('vld4'))
    try:
        scan_checks = verify(root, app, tmp_path / 'scan')
        previous = capture_inputs('vld4', app.controllers['vld4'])
        assert set(previous['inputs']) == {'axes', 'reference'}
    finally:
        app.request_close(confirm=False)
    assert not app.close_errors and not app.failures and settings.is_file()

    root = create_root()
    root.withdraw()
    app = SuiteApp(root, test_mode=True, settings_path=settings)
    try:
        tool = app.mount_tool('vld4', app.loader.load('vld4'))
        assert capture_inputs('vld4', tool) == previous
        assert tool.scan is None and tool.enabled_axes() == ('X', 'Z')
    finally:
        app.request_close(confirm=False)
    assert not app.close_errors and not app.settings_warnings

    save = {'phase': 'save', 'report': {'checks': {'vld4_scan_and_exports': scan_checks}}}
    restore = {'phase': 'restore', 'report': {'checks': {
        'fresh_process_inputs_restored': {'passed': True, 'tools': ['vld4']},
    }}}
    require_vld4_check({'checks': [save, restore]})
    with pytest.raises(RuntimeError, match='VLD4'):
        require_vld4_check({'checks': [restore]})
