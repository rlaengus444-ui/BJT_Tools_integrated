"""Read-only inspection scope, cancellation, report storage and ambiguous layers."""
import csv
from pathlib import Path
import sys
from threading import Event

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio_checks import Plan, inspect, gaps
from suite_inspection import export_report
from suite_loader import ToolLoader


def picture(path, value=100, size=(48, 32), mode='L'):
    path.parent.mkdir(exist_ok=True, parents=True)
    Image.new(mode, size, value).save(path)
    return path


def test_full_multijet_bed_and_bounded_decode(tmp_path):
    """One real 8-bit M2 multi layer. Build scanlines in blocks, not a 113 MB fixture."""
    import struct
    import zlib
    import shutil
    from studio_profiles import FACTORY
    from slice_compare_engine import CompareOptions, _check_size
    profile = FACTORY['M2 · 멀티']
    w, h = int(profile['width']), int(profile['height'])
    dpi = int(profile['dpi_x']), int(profile['dpi_y'])
    opt = CompareOptions()
    _check_size(w, h, 1, opt)
    with pytest.raises(ValueError, match='해상도'):
        _check_size(w, h+1, 1, opt)
    with pytest.raises(ValueError, match='메모리'):
        _check_size(w, h, 4, opt)
    with pytest.raises(ValueError, match='해상도'):
        _check_size(w, h, 1, CompareOptions(max_pixels=w*h-1))
    def chunk(name, data):
        return struct.pack('>I',len(data)) + name + data + struct.pack('>I', zlib.crc32(name+data))
    row = b'\0' + b'\x00' * (w//2) + b'\xff' * (w-w//2)
    z = zlib.compressobj(1)
    blocks = [z.compress(row * min(64, h-y)) for y in range(0, h, 64)]
    blocks.append(z.flush())
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB',w,h,8,0,0,0,0))
    png += chunk(b'pHYs', struct.pack('>IIB',*(round(d/.0254) for d in dpi),1))
    png += chunk(b'IDAT',b''.join(blocks)) + chunk(b'IEND',b'')
    a, b = tmp_path/'a', tmp_path/'b'
    a.mkdir()
    b.mkdir()
    (a/'1.png').write_bytes(png)
    shutil.copy2(a/'1.png', b/'1.png')
    audit = run(Plan(a, ('format','compare'), b, dpi=dpi, expected=(w,h)))
    assert audit.state == '검사 완료', audit.issues
    assert '픽셀 일치 1 / 1' in audit.results['compare']


def run(plan, event=None, progress=None, align=None):
    return inspect(plan, align=align, event=event or Event(), progress=progress or (lambda *_: None))


def test_only_supported_images_in_every_stage(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    for p in (a,b):
        picture(p/'0.png')
        picture(p/'1.png')
        picture(p/'1.TiFf')
        picture(p/'002.tif')
        picture(p/'backup'/'1.png')
        picture(p/'.2.png')
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    plan = Plan(a, ('numbers', 'format', 'compare'), b, expected=(48, 32))
    audit = run(plan)
    assert audit.state == '검사 완료', audit.issues
    assert list(audit.results) == list(plan.checks)
    assert [p.name for p in audit.files] == ['0.png','1.png']
    assert audit.excluded == {'A': 2, 'B': 2}
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    loader = ToolLoader()
    numbers = loader.load('number_tools')
    report = numbers.scan_missing_numbers(a, min_number=0, max_number=2)
    assert report.excluded_count == 2 and not report.duplicates
    module = loader.load('alignment')
    assert not {'.tif', '.tiff'}.intersection(module.IMAGE_EXTENSIONS)
    other = tmp_path/'only'
    picture(other/'1.TIF')
    with pytest.raises(ValueError, match='검사할'):
        run(Plan(other, ('numbers',)))
    assert not numbers.scan_missing_numbers(other).completed
    assert run(Plan(a, ('compare',), other)).state == '오류'


def test_disguised_file_rejected_and_input_unchanged(tmp_path, monkeypatch):
    p = picture(tmp_path/'1.tif').rename(tmp_path/'1.png')
    import slice_replace_validation
    monkeypatch.setattr(slice_replace_validation, '_replacement_pages',
                        lambda *_: pytest.fail('never decode an excluded format'))
    problem = run(Plan(tmp_path, ('format',)))
    assert problem.state == '오류'
    assert any(i.path == p for i in problem.issues)


def test_sparse_ranges_duplicates_and_bounds(tmp_path):
    for name in ('layer3.png', 'layer3.bmp', 'part1-6.png', 'last999999999999.png', 'x.png'):
        picture(tmp_path/name)
    assert list(gaps([3, 6, 999999999999], 3, 999999999999)) == [(4, 5), (7, 999999999998)]
    audit = run(Plan(tmp_path, ('numbers',), first=1, last=6))
    assert audit.state == '확인 필요'
    assert [i.subject for i in audit.issues if '누락' in i.message] == ['1–2', '4–5']
    assert sum('중복' in i.message for i in audit.issues) == 2
    assert any('범위 밖' in i.message for i in audit.issues)
    assert any('층 번호 없음' in i.message for i in audit.issues)


def test_tie_corrupt_and_size_results_survive_same_pass(tmp_path):
    picture(tmp_path/'1.png')
    picture(tmp_path/'2.png', size=(50, 32))
    (tmp_path/'3.png').write_bytes(b'bad')
    audit = run(Plan(tmp_path, ('numbers','format'), expected=(48,32)))
    assert audit.state == '오류' and len(audit.results) == 2
    assert sum('동률' in item.message for item in audit.issues) == 2
    assert any('지정 해상도' in item.message and item.subject == '2.png' for item in audit.issues)


def test_layer_matching_requires_continuity_and_same_order(tmp_path):
    a,b = tmp_path / 'left', tmp_path/'right'
    for k in range(4):
        picture(a/f'{k:04d}.bmp', 10*k)
        picture(b/f'{k+1}.bmp', 10*k)
    strict = run(Plan(a, ('compare',), b))
    assert strict.state == '확인 필요'
    plan = Plan(a, ('compare',), b, by_layer=True)
    assert run(plan).state == '검사 완료'
    picture(b/'2.bmp', 80)
    problem = run(plan)
    assert problem.state == '확인 필요' and len(problem.issues) == 1
    assert problem.issues[0].reference == b/'2.bmp'
    (b/'2.bmp').rename(b/'5.bmp')
    assert run(plan).state == '오류'
    (b/'5.bmp').rename(b/'ZZ-2.bmp')
    assert run(plan).state == '오류'
    assert run(Plan(a, ('compare',), a)).state == '오류'


def test_stopping_before_scan_or_in_progress_never_reports_pass(tmp_path):
    picture(tmp_path/'1.png')
    event = Event()
    event.set()
    plan = Plan(tmp_path, ('numbers','format'))
    assert run(plan, event).state == '중단'
    event.clear()
    interrupted = run(plan, event, lambda *_: event.set())
    assert interrupted.cancelled and 'format' not in interrupted.results
    with pytest.raises(ValueError):
        run(Plan(tmp_path, ('unknown',)))


def test_changing_layer_set_invalidates_result(tmp_path):
    picture(tmp_path/'1.png')
    def concurrent_writer(pct, _text):
        if pct == 100:
            picture(tmp_path/'2.png')
    result = run(Plan(tmp_path, ('numbers',)), progress=concurrent_writer)
    assert result.state == '오류'
    assert any('검사 중 파일이 변경' in item.message for item in result.issues)
    assert not result.inputs


def test_report_does_not_modify_inputs_or_write_excel_formulas(tmp_path, monkeypatch):
    a, b = tmp_path/'in', tmp_path/'other'
    picture(a/'=5+2.png')
    picture(a/'@2.png')
    picture(b/'3.png')
    plan = Plan(a, ('numbers','compare'), b)
    audit = run(plan)
    for dest in (a/'x.csv', b/'x.csv'):
        with pytest.raises(ValueError):
            export_report(dest, plan, audit)
        assert not dest.exists()
    out = tmp_path/'export.csv'
    export_report(out, plan, audit)
    data = out.read_bytes()
    rows = list(csv.reader(data.decode('utf-8-sig').splitlines()))
    assert any('DPI X/Y' in row and '미사용' in row for row in rows)
    assert rows and any(cell.startswith("'=") for row in rows for cell in row)
    assert not any(cell.startswith(('=', '@', '+', '-')) for row in rows for cell in row)
    def locked(*args):
        raise PermissionError('test file lock')
    import suite_inspection
    monkeypatch.setattr(suite_inspection.os, 'replace', locked)
    with pytest.raises(PermissionError):
        export_report(out, plan, audit)
    assert out.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ['export.csv', 'in', 'other']


def test_prevent_report_inside_source_and_wrong_switch(tmp_path):
    src = tmp_path/'in'
    picture(src/'0.png')
    picture(src/'1.png')
    for folder, switch in ((src/'result', 2), (tmp_path/'report', 1), (tmp_path/'report', 3)):
        plan = Plan(src, ('boundary',), switch=switch, reports=folder)
        audit = run(plan, align=lambda: pytest.fail('must stop at preflight'))
        assert audit.state == '오류'
        assert not folder.exists()
