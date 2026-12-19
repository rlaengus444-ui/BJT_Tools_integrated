"""Exercise VLD4 inspection and exports with generated geometry."""

import base64
import csv
import struct
import time
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import zstandard

from bjt_vld4.scan_io import ARRAY, BITMAP_OFFSET, MODEL, ROOT, SCAN_PATH, SIGNATURE, XSI


def open_box():
    vertices = np.array([
        (-12, -6, -4), (12, -6, -4), (12, 6, -4), (-12, 6, -4),
        (-12, -6, 4), (12, -6, 4), (12, 6, 4), (-12, 6, 4),
    ], dtype=np.float64)
    faces = np.array([
        (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6),
        (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ])
    return vertices, faces


def tilt():
    c, s = np.cos(np.pi / 12), np.sin(np.pi / 12)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def mesh_xml(vertices, faces):
    root = ET.Element(ROOT)

    def field(collection, key):
        pair = ET.SubElement(collection, ARRAY + 'KeyValueOfstringanyType')
        ET.SubElement(pair, ARRAY + 'Key').text = key
        return ET.SubElement(pair, ARRAY + 'Value')

    node = root
    for key in SCAN_PATH:
        node = field(ET.SubElement(node, MODEL + 'Value'), key)
    mesh = ET.SubElement(node, MODEL + 'Value')
    padded = np.zeros((len(vertices), 8), dtype='<f4')
    padded[:, :3] = vertices
    for key, data in [('Vertex', padded), ('Index', faces.astype('<u4'))]:
        value = field(mesh, key)
        value.set(XSI + 'type', 'base64Binary')
        value.text = base64.b64encode(data.tobytes()).decode('ascii')
    return ET.tostring(root, encoding='utf-8')


def vld4_bytes(xml):
    header = bytearray(BITMAP_OFFSET + 54)
    header[:len(SIGNATURE)] = SIGNATURE
    struct.pack_into('<II', header, 20, 1, 2)
    struct.pack_into('<2sI', header, BITMAP_OFFSET, b'BM', 54)
    return bytes(header) + zstandard.ZstdCompressor().compress(xml)


def write_step_box(path, size=(24.0, 12.0, 8.0), unit='MM'):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    writer = STEPControl_Writer()
    previous = Interface_Static.CVal_s('write.step.unit')
    try:
        # The writer uses this unit for the supplied model coordinates.
        assert Interface_Static.SetCVal_s('write.step.unit', unit)
        assert writer.Transfer(BRepPrimAPI_MakeBox(*size).Shape(), STEPControl_AsIs) == IFSelect_RetDone
        with path.open('wb') as output:
            assert writer.WriteStream(output) == IFSelect_RetDone
    finally:
        Interface_Static.SetCVal_s('write.step.unit', previous)


def verify(root, app, directory):
    from trimesh import Trimesh

    directory.mkdir()
    box, box_faces = open_box()
    marker = [(0, 0, -12), (11, 0, -12), (0, 3, -12)]
    vertices = np.vstack((box, box @ tilt().T + [48, 0, 0], marker)).astype('<f4')
    faces = np.vstack((box_faces, box_faces + 8, [[16, 17, 18]]))
    source = directory / '시편 검사 {합성}.vld4'
    source.write_bytes(vld4_bytes(mesh_xml(vertices, faces)))
    app.select_tool('vld4')
    root.update()
    tool = app.controllers['vld4']
    assert tool.open_button['text'] == '파일 열기'
    assert tool.stl_button.instate(['disabled'])

    def wait_for(condition):
        deadline = time.monotonic() + 10
        while not condition() and time.monotonic() < deadline:
            root.update()
            time.sleep(.01)
        assert condition(), tool.status.get()
        root.update()

    manual = app.open_manual('vld4')
    assert manual.manual['id'] == 'vld4' and manual.manual['document_version'] == '1.13.1'
    assert manual.manual['title'] == '시편 측정기'
    manual.destroy()
    target = tool.viewer
    callback = root.tk.splitlist(target.dnd_bind('<<Drop>>'))[0]
    root.tk.call('set', 'vld4DropValues', (str(source),))
    values = {'%D': root.tk.eval('set vld4DropValues'), '%W': str(target),
              '%A': 'copy', '%a': 'copy', '%ST': 'DND_Files', '%TT': 'DND_Files', '%T': 'DND_Files'}
    assert root.tk.call(callback, *(values.get(token, '0') for token in target._subst_format_dnd)) == 'copy'
    wait_for(lambda: tool.scan is not None and len(target.label_locations) == 2)
    assert tool.stl_button.instate(['!disabled'])
    assert tool.table.get_children() == ('1', '2')
    assert tool.measurements[1]['Z'].note == '하단 경계 추정'
    assert tool.measurements[2]['Z'] is None

    tool.filter_button.invoke()
    tool.select_specimen(2)
    tool.change_reference(tilt())
    wait_for(lambda: not tool.busy)
    np.testing.assert_allclose(tool.measurements[2]['Z'].length, 8, atol=1e-5)
    np.testing.assert_allclose(tool.measurements[1]['Z'].length, 8 / np.cos(np.pi / 12), atol=1e-5)
    assert tool.selected == target.selected == 2 and len(target.faces) == 20
    np.testing.assert_allclose(tool.scan.specimens[1].anchor, [48, 0, 0] + tilt()[:, 2] * 4, atol=1e-5)

    tool.reference_button.invoke()
    dialog = tool.reference_dialog
    content = dialog.winfo_children()[0]
    x_preset = content.grid_slaves(row=3, column=1)[0]
    z_preset = content.grid_slaves(row=4, column=1)[0]
    x_preset.set('+Y')
    x_preset.event_generate('<<ComboboxSelected>>')
    z_preset.set('+Z')
    z_preset.event_generate('<<ComboboxSelected>>')
    buttons = content.grid_slaves(row=6, column=0)[0]
    next(child for child in buttons.winfo_children() if child.cget('text') == '적용').invoke()
    np.testing.assert_array_equal(tool.reference, [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    tool.table.selection_set('1')
    wait_for(lambda: tool.selected == 1)
    tool.axis_buttons[1].invoke()
    assert list(target.lines) == ['X', 'Z']

    csv_path = directory / '치수.csv'
    with patch('tkinter.filedialog.asksaveasfilename', return_value=str(csv_path)):
        tool.csv_button.invoke()
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and 'Y (mm)' not in rows[0]
    assert rows[0]['X (mm)'] == '12.000' and rows[0]['Z (mm)'] == '8.000'
    assert rows[0]['X 방향 (스캔 XYZ)'] == '(0 1 0)' and rows[0]['Z 방향 (스캔 XYZ)'] == '(0 0 1)'
    assert rows[1]['Z (mm)'] == '' and 'Z 측정 불가' in rows[1]['측정 비고']

    stl_path = directory / '전체 스캔.stl'
    with patch('tkinter.filedialog.asksaveasfilename', return_value=str(stl_path)):
        tool.stl_button.invoke()
    wait_for(lambda: not tool.busy)
    data = stl_path.read_bytes()
    assert struct.unpack_from('<I', data, 80)[0] == len(faces) == 21
    facet_type = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    np.testing.assert_array_equal(np.frombuffer(data, dtype=facet_type, offset=84)['vertices'], vertices[faces])

    step_path = directory / '인치 시편.STP'
    write_step_box(step_path, size=(1., .5, .25), unit='INCH')
    with patch('tkinter.filedialog.askopenfilename', return_value=str(step_path)) as browse:
        tool.open_button.invoke()
        assert browse.call_args.kwargs['title'] == '파일 열기'
        assert set(browse.call_args.kwargs['filetypes'][0][1]) == {'*.vld4', '*.step', '*.stp', '*.stl'}
    assert tool.busy and tool.stl_button.instate(['disabled'])
    wait_for(lambda: not tool.busy)
    assert tool.scan.source == step_path
    np.testing.assert_allclose(np.ptp(tool.scan.vertices, axis=0), [25.4, 12.7, 6.35])
    assert tool.table.get_children() == ('1',) and tool.csv_button.instate(['!disabled'])
    assert tool.stl_button.instate(['disabled'])

    root.tk.call('set', 'vld4DropValues', (str(stl_path),))
    values['%D'] = root.tk.eval('set vld4DropValues')
    assert root.tk.call(callback, *(values.get(token, '0') for token in target._subst_format_dnd)) == 'copy'
    wait_for(lambda: not tool.busy)
    assert tool.scan.source == stl_path and tool.stl_button.instate(['disabled'])
    with patch('tkinter.filedialog.asksaveasfilename') as save:
        tool.stl_button.invoke()
        tool.export_stl()
        save.assert_not_called()

    ascii_path = directory / '전체 스캔 텍스트.STL'
    ascii_path.write_text(Trimesh(vertices=vertices, faces=faces, process=False).export(file_type='stl_ascii'),
                          encoding='ascii')
    tool.open_scan(ascii_path)
    wait_for(lambda: not tool.busy)
    assert tool.scan.source == ascii_path and len(tool.scan.faces) == 21
    assert tool.table.get_children() == ('1', '2') and tool.stl_button.instate(['disabled'])

    invalid = directory / '깨진.step'
    invalid.write_text('not a STEP file', encoding='ascii')
    with patch('tkinter.messagebox.showerror') as error:
        tool.open_scan(invalid)
        wait_for(lambda: not tool.busy)
        error.assert_called_once()
    assert tool.scan.source == ascii_path and tool.stl_button.instate(['disabled'])
    tool.open_scan(source)
    wait_for(lambda: not tool.busy)
    assert tool.scan.source == source and tool.stl_button.instate(['!disabled'])

    return {'passed': True, 'native_drop_callback': True, 'tilted_and_oblique_dimensions': True,
            'csv_rows': len(rows), 'stl_facets': len(faces), 'original_scan_coordinates': True,
            'step_inch_dimensions_mm': [25.4, 12.7, 6.35], 'ascii_stl_facets': len(faces),
            'stl_export_only_for_vld4': True}
