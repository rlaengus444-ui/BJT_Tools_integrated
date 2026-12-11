"""VLD4 geometry, decoder, and canonical suite entry points on synthetic scans."""

import csv
import hashlib
import json
from pathlib import Path
import sys
import threading
import tkinter as tk

import numpy as np
import pytest
import trimesh

SUITE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUITE))
sys.path.insert(0, str(SUITE / '배포_빌드'))

from bjt_vld4.inspection import (
    CylinderSpecimen, fit_rectangle, find_specimens, load_scan, make_reference, merge_specimens, save_csv,
)
from bjt_vld4.scan_io import ConversionError, OperationCancelled, save_stl
from frozen_vld4 import mesh_xml, open_box, tilt, verify, vld4_bytes, write_step_box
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


def test_ascii_and_binary_stl_are_measurable_without_export_buffers(tmp_path):
    box = trimesh.creation.box(extents=[24, 12, 8])
    binary = box.export(file_type='stl')
    for name, data in (('텍스트.STL', box.export(file_type='stl_ascii').encode('ascii')),
                       ('바이너리.stl', b'solid box'.ljust(80) + binary[80:])):
        source = tmp_path / name
        source.write_bytes(data)
        scan = load_scan(source)
        assert scan.buffers is None and len(scan.faces) == 12
        part, = scan.specimens
        np.testing.assert_allclose([part.measure(axis).length for axis in 'XYZ'], [24, 12, 8])

    for data in (binary[:-3], b'solid empty\nendsolid empty\n'):
        source.write_bytes(data)
        with pytest.raises(ConversionError, match='STL'):
            load_scan(source)


def test_ascii_stl_does_not_accept_only_the_first_solid_of_a_truncated_file(tmp_path):
    first = trimesh.creation.box(extents=[24, 12, 8])
    second = first.copy().apply_translation([50, 0, 0])
    first_text, second_text = (part.export(file_type='stl_ascii') for part in (first, second))
    source = tmp_path / '두 시편.stl'
    source.write_text(f'{first_text}\n{second_text}', encoding='ascii')
    assert len(load_scan(source).specimens) == 2
    source.write_text(f'{first_text}\n{second_text.rsplit("endsolid", 1)[0]}', encoding='ascii')
    with pytest.raises(ConversionError, match='잘려'):
        load_scan(source)
    source.write_text(f'{first_text}\nsol', encoding='ascii')
    with pytest.raises(ConversionError, match='solid 블록'):
        load_scan(source)


def test_step_mm_and_inch_box_measurements(tmp_path):
    pytest.importorskip('OCP.STEPControl')
    for suffix, size, unit in (('.step', (25.4, 12.7, 6.35), 'MM'), ('.STP', (1., .5, .25), 'INCH')):
        source = tmp_path / ('직육면체' + suffix)
        write_step_box(source, size, unit)
        scan = load_scan(source)
        assert scan.buffers is None and len(scan.faces) == 12
        part, = scan.specimens
        np.testing.assert_allclose([part.measure(axis).length for axis in 'XYZ'], [25.4, 12.7, 6.35])


def test_step_keeps_located_bodies_and_open_faces(tmp_path):
    pytest.importorskip('OCP.STEPControl')
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS_Compound
    from OCP.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec

    first = BRepPrimAPI_MakeBox(24., 12., 8.).Shape()
    transform = gp_Trsf()
    transform.SetTranslation(gp_Vec(50., -11., 4.))
    second = BRepPrimAPI_MakeCylinder(10., 15.).Shape().Moved(TopLoc_Location(transform))
    surface = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0., 0., -5.), gp_Dir(0., 0., 1.)), 0., 4., 0., 4.).Shape()
    shapes = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(shapes)
    for shape in (first, second, surface):
        builder.Add(shapes, shape)

    source = tmp_path / '조립체.step'
    writer = STEPControl_Writer()
    assert writer.Transfer(shapes, STEPControl_AsIs) == IFSelect_RetDone
    with source.open('wb') as output:
        assert writer.WriteStream(output) == IFSelect_RetDone
    scan = load_scan(source)
    assert np.count_nonzero(np.all(scan.vertices[scan.faces, 2] == -5, axis=1)) == 2
    cylinder, = (item for item in scan.specimens if isinstance(item, CylinderSpecimen))
    np.testing.assert_allclose(cylinder.anchor[:2], [50., -11.], atol=.03)
    np.testing.assert_allclose(sorted([cylinder.fit.height.start[2], cylinder.fit.height.end[2]]), [4., 19.])
    assert cylinder.diameter == pytest.approx(20., abs=.04)
    assert cylinder.fit.height.length == pytest.approx(15., abs=1e-6)
    assert len(scan.specimens) == 2


def test_mixed_scan_uses_cylinder_dimensions_and_preserves_box_columns(tmp_path):
    count = 96
    angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
    rim = 10 * np.column_stack((np.cos(angles), np.sin(angles)))
    lower = np.column_stack((rim, np.full(count, -7.5)))
    upper = np.column_stack((rim, np.full(count, 7.5)))
    vertices = np.vstack((lower, upper, [[0, 0, -7.5], [0, 0, 7.5]])) @ tilt().T
    faces = []
    for a in range(count):
        b = (a + 1) % count
        faces.extend(((a, b, b + count), (a, b + count, a + count),
                      (b, a, 2 * count), (a + count, b + count, 2 * count + 1)))
    box, box_faces = open_box()
    source = tmp_path / 'mixed.vld4'
    source.write_bytes(vld4_bytes(mesh_xml(
        np.vstack((box - [40, 0, 0], vertices)),
        np.vstack((box_faces, np.asarray(faces) + len(box))),
    )))
    scan = load_scan(source)
    cylinder, = (item for item in scan.specimens if isinstance(item, CylinderSpecimen))
    rectangle, = (item for item in scan.specimens if not isinstance(item, CylinderSpecimen))
    assert cylinder.diameter == pytest.approx(20, abs=0.02)
    assert cylinder.fit.height.length == pytest.approx(15, abs=1e-4)

    output = tmp_path / 'measurements.csv'
    save_csv(output, scan.specimens, {rectangle.number: {'Z': rectangle.measure('Z')}}, ('Z',))
    with output.open(encoding='utf-8-sig', newline='') as stream:
        rows = {row['형상']: row for row in csv.DictReader(stream)}
    assert rows['사각']['Z (mm)'] == '8.000' and not rows['사각']['평균 지름 (mm)']
    row = rows['원기둥']
    assert not row['Z (mm)'] and row['높이 (mm)'] == '15.000'
    assert float(row['평균 지름 (mm)']) == pytest.approx(
        sum(float(row[f'지름 {i} (mm)']) for i in range(1, 4)) / 3, abs=0.001,
    )
    assert len({row[f'지름 {i} 방향 (스캔 XYZ)'] for i in range(1, 4)}) == 3


def test_selected_cylinder_draws_height_and_three_diameter_lines(tmp_path):
    from bjt_vld4.app import Inspector
    from test_vld4_cylinder_geometry import tube

    source = tmp_path / 'porous-cylinder.vld4'
    source.write_bytes(vld4_bytes(mesh_xml(*tube())))
    scan = load_scan(source)
    assert len(scan.specimens) == 1 and isinstance(scan.specimens[0], CylinderSpecimen)
    try:
        root = create_root()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        root.withdraw()
        tool = Inspector(root)
        tool.show_scan((scan, []))
        tool.select_specimen(1)
        assert tool.table["displaycolumns"] == ("number", "diameter", "height", "note")
        assert tuple(tool.viewer.lines) == ("D1", "D2", "D3", "H")
        assert "D3" in tool.measurement_note.get()
        camera = tool.viewer.camera()
        tool.viewer.draw_axes(camera, 400)
        tool.viewer.draw_measurements(camera, 600, 400)
    finally:
        root.destroy()


def test_manifest_hashes_scope_vld4_dependencies_to_vld4(tmp_path, monkeypatch):
    import suite_loader

    manifest = suite_loader.read_manifest()
    scanner = next(tool for tool in manifest['tools'] if tool['id'] == 'vld4')
    assert all(row['valid'] for row in suite_loader.verify_sources())
    scoped = [row for row in manifest['dependencies'] if row.get('tools') == ['vld4']]
    assert {row['path'] for row in scoped} == {
        'bjt_vld4/__init__.py', 'bjt_vld4/cylinder.py', 'bjt_vld4/inspection.py',
        'bjt_vld4/scan_io.py', 'bjt_vld4/viewer.py',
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
