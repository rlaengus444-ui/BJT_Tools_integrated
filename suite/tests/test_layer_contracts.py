"""Audit regressions for layer identity, pixels, physical layout, and cache reuse."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import queue
import threading
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest

from test_slice_file_safety import load
from ir_feedback import slice_data
import layer_pixels
from slice_stack_publish import MAPPING_NAME


@pytest.fixture(scope='module')
def tools():
    return load('slicing arrange'), load('slice_folder_overlay')


def _images(folder, names, value=None, *, size=(6, 5), dpi=None):
    folder.mkdir(exist_ok=True)
    options = {'dpi': dpi} if dpi else {}
    for i, name in enumerate(names, 1):
        Image.new('L', size, i * 40 if value is None else value).save(folder / name, **options)
    return folder


def _run_arrange(arrange, folders, output, placements, *, confirm=None, size=(12, 5), dpi=(400, 800)):
    sources = {folder.name: arrange.SourceSet(folder.name, folder, arrange.list_images(folder), original_path=folder)
               for folder in folders}
    app = arrange.SliceLayoutApp.__new__(arrange.SliceLayoutApp)
    app.export_cancel = threading.Event()
    app.export_queue = queue.Queue()
    app._export_worker(size, dpi, sources, placements, output, 'max', 'max', confirm)
    return app.export_queue.queue[-1]


def _params(overlay, folders, output, *, white=True, mode=None):
    bg, mat = (0, 255) if white else (255, 0)
    operation = mode or ('grayscale max' if white else 'grayscale min')
    return overlay.Params(list(folders), output, '정렬 순서 기준', operation, '오류', 128, white, bg, mat,
                          '첫 번째 폴더 파일명', True)


def test_ordinal_mismatch_requires_confirmation_and_survives_reopening(tools, tmp_path):
    arrange, overlay = tools
    a = _images(tmp_path / 'a', ('1.png', '2.png', '3.png'))
    b = _images(tmp_path / 'b', ('1.png', '3.png', '4.png'))
    Image.new('L', (6, 5), 120).save(b / '3.png')
    out = _images(tmp_path / 'out', ('1.png', '2.png', '3.png'), 19, size=(12, 5))
    original = {p.name: p.read_bytes() for p in out.iterdir()}
    placements = [arrange.Placement('p1', 'a', 'a'), arrange.Placement('p2', 'b', 'b', x=6)]
    status, detail = _run_arrange(arrange, (a, b), out, placements)
    assert status == 'error' and '서로 다른 번호가 대응된 출력 2장' in detail and '첫 불일치 2.png' in detail
    confirm = Mock(return_value=False)
    assert _run_arrange(arrange, (a, b), out, placements, confirm=confirm)[0] == 'cancelled'
    assert {p.name: p.read_bytes() for p in out.iterdir()} == original
    confirm.return_value = True
    assert _run_arrange(arrange, (a, b), out, placements, confirm=confirm)[0] == 'finished'
    with Image.open(out / '2.png') as layer:
        assert [layer.getpixel((x, 0)) for x in (0, 6)] == [80, 120]
    arrangement = json.loads((out / MAPPING_NAME).read_text(encoding='utf-8'))
    assert arrangement['method'] == 'sequence'
    assert arrangement['layers'][1] == {'output': '2.png', 'inputs': ['2.png', '3.png']}
    assert arrangement['placements'][1]['source_index'] == 2
    quick = tmp_path / 'quick'
    overlay.run_overlay(_params(overlay, (a, b), quick), Mock(), threading.Event(),
                        confirm_mapping=lambda mapping: mapping.warnings == tuple(arrangement['warnings']))
    provenance = json.loads((quick / MAPPING_NAME).read_text(encoding='utf-8'))
    assert provenance['layers'] == arrangement['layers']
    assert provenance['warnings'] == arrangement['warnings']


def test_mixed_filename_prefixes_share_numeric_order(tools, tmp_path):
    arrange, overlay = tools
    folder = _images(tmp_path / 'input', ('A2.png', 'B1.png', 'C10.png'))
    assert [p.name for p in arrange.list_images(folder)] == ['B1.png', 'A2.png', 'C10.png']
    assert overlay.find_images(folder) == arrange.list_images(folder)


@pytest.mark.parametrize('white', [True, False])
@pytest.mark.parametrize('encoding', ['rgba', 'palette', 'key', 'unsigned16', 'bilevel'])
def test_editors_and_ir_use_identical_layer_samples(tools, tmp_path, white, encoding):
    arrange, overlay = tools
    bg = 0 if white else 255
    folder = tmp_path / 'alpha'
    folder.mkdir()
    path = folder / '1.png'
    if encoding == 'rgba':
        image = Image.new('RGBA', (4, 4))
        image.putdata([(255,255,255,0), (0,0,0,0), (90,90,90,128), (250,250,250,255)] * 4)
        image.save(path)
        expected = [bg, bg, 45 if white else 173, 250]
    elif encoding == 'palette':
        image = Image.new('P', (4, 4))
        image.putpalette([255, 255, 255, 0, 0, 0, 90, 90, 90, 250, 250, 250])
        image.putdata([0, 1, 2, 3] * 4)
        image.save(path, transparency=bytes([0, 0, 128, 255]))
        expected = [bg, bg, 45 if white else 173, 250]
    elif encoding == 'key':
        image = Image.new('RGB', (4, 4))
        image.putdata([(42,42,42), (90,90,90), (42,42,42), (250,250,250)] * 4)
        image.save(path, transparency=(42, 42, 42))
        expected = [bg, 90, bg, 250]
    elif encoding == 'unsigned16':
        image = Image.fromarray(np.array([[0, 256, 30000, 65535]] * 4, dtype=np.uint16))
        image.save(path)
        expected = [0, 1, 117, 255]
    else:
        image = Image.new('1', (4, 4))
        image.putdata([0, 255, 0, 255] * 4)
        image.save(path)
        expected = [0, 255, 0, 255]

    backdrop = _images(tmp_path / 'backdrop', ('1.png',), bg, size=(4, 4))
    sources = {'alpha': arrange.SourceSet('alpha', folder, [path])}
    placement = arrange.Placement('p', 'alpha', 'alpha')
    arranged = arrange.compose_layer((4, 4), sources, [placement], 0, 'max' if white else 'min')
    settings = _params(overlay, [folder, backdrop], tmp_path / 'out', white=white)
    preview = overlay.render_layer((path, backdrop / '1.png'), settings)
    assert np.asarray(arranged)[0].tolist() == np.asarray(preview)[0].tolist() == expected
    result, geometry = slice_data._measure(path.read_bytes(), slice_data.SliceConfig(.08, 400, 400, white))
    assert result[2] == 25. * sum(value != bg for value in expected)
    assert result[3] == geometry[3]


def test_unsigned16_tiff_and_transparent_png_use_full_range(tmp_path):
    values = [[256, 30000, 65535]]
    tiff = tmp_path / 'unsigned.tiff'
    Image.fromarray(np.array(values, dtype='>u2')).save(tiff)
    assert np.asarray(layer_pixels.load_gray(tiff)).tolist() == [[1, 117, 255]]
    keyed = tmp_path / 'transparent.png'
    Image.fromarray(np.array(values, dtype=np.uint16)).save(keyed, transparency=30000)
    assert np.asarray(layer_pixels.load_gray(keyed)).tolist() == [[1, 0, 255]]
    assert np.asarray(layer_pixels.load_gray(keyed, 255)).tolist() == [[1, 255, 255]]


def test_anisotropic_rotation_and_entirely_off_canvas_block_before_save(tools, tmp_path):
    arrange, _ = tools
    source = _images(tmp_path / 'a', ('1.png',), 0, size=(40, 80), dpi=(400, 800))
    out = tmp_path / 'out'
    placement = arrange.Placement('p', 'a', 'a')
    for rotation in (90, 270):
        placement.rotation = rotation
        status, detail = _run_arrange(arrange, (source,), out, [placement], size=(80, 80))
        assert status == 'error' and 'DPI' in detail and '2.54 × 2.54 mm → 5.08 × 1.27 mm' in detail
        assert not out.exists()
    placement.rotation = 180
    placement.x = 80
    status, detail = _run_arrange(arrange, (source,), out, [placement], size=(80, 80))
    assert status == 'error' and '모든 배치가 캔버스 밖' in detail and not out.exists()
    placement.x = -1
    confirm = Mock(return_value=True)
    assert _run_arrange(arrange, (source,), out, [placement], size=(80, 80), confirm=confirm)[0] == 'finished'
    assert '일부가 캔버스 밖에서 잘리는 출력 1장' in confirm.call_args.args[0][0]
    with Image.open(out / '1.png') as layer:
        assert layer.getextrema() == (0, 0)  # A real blank layer remains valid.
        assert layer.info['dpi'] == pytest.approx((400, 800), abs=.03)


def test_overlay_preserves_dpi_and_bounded_reduction_matches_small_path(tools, tmp_path, monkeypatch):
    _, overlay = tools
    folders = [_images(tmp_path / str(i), ('1.png',), value, dpi=(400, 800))
               for i, value in enumerate([20, 80, 180, 159])]
    sources = tuple(folder / '1.png' for folder in folders)
    for mode in ('grayscale max', 'grayscale min', 'add clamp', 'binary union'):
        params = _params(overlay, folders, tmp_path / mode, mode=mode)
        expected = overlay.render_layer(sources, params)
        with monkeypatch.context() as patch:
            patch.setattr(layer_pixels, 'LAYER_MEMORY_LIMIT', 1024)
            patch.setattr(overlay, 'overlay_arrays', Mock(side_effect=AssertionError('all-input reduction')))
            overlay.run_overlay(params, Mock(), threading.Event())
        with Image.open(params.output_dir / '1.png') as got:
            assert np.array_equal(np.asarray(got), np.asarray(expected))
            assert got.info['dpi'] == pytest.approx((400, 800), abs=.03)


def test_layer_guard_rejects_before_decoding_and_does_not_change_pillow_limit(tmp_path, monkeypatch):
    path = tmp_path / '1.png'
    Image.new('L', (9, 8)).save(path)
    pillow_limit = Image.MAX_IMAGE_PIXELS
    monkeypatch.setattr(layer_pixels, 'MAX_LAYER_PIXELS', 64)
    monkeypatch.setattr(Image.Image, 'load', Mock(side_effect=AssertionError('decoded oversized raster')))
    with pytest.raises(ValueError, match='픽셀 수'):
        with layer_pixels.open_layer(path):
            pytest.fail('oversized image reached caller')
    assert Image.MAX_IMAGE_PIXELS == pillow_limit


def test_layer_memory_reservations_are_shared_and_cancelled_waits_release(monkeypatch):
    monkeypatch.setattr(layer_pixels, 'LAYER_MEMORY_LIMIT', 64)
    entered, trying, stop = (threading.Event() for _ in range(3))

    def check():
        if stop.is_set():
            raise InterruptedError('cancelled')

    def worker():
        trying.set()
        with layer_pixels.layer_memory(40, check):
            entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with layer_pixels.layer_memory(40):
            future = pool.submit(worker)
            assert trying.wait(timeout=2)
            assert not entered.wait(timeout=.15)
            stop.set()
            with pytest.raises(InterruptedError):
                future.result(timeout=2)
    with layer_pixels.layer_memory(64):
        assert not entered.is_set()


def test_stl_cache_validates_same_timestamp_content_and_regenerates_once(tools, tmp_path, monkeypatch):
    arrange, _ = tools
    path = tmp_path / 'box.stl'
    monkeypatch.setattr(arrange, 'get_stl_cache_root', lambda: tmp_path / 'cache')
    arrange.trimesh.creation.box(extents=(1, 2, .2)).export(path)
    first_stats = path.stat()
    first = arrange.slice_stl_to_cache(path, 100, 100, .1)
    repeat = arrange.slice_stl_to_cache(path, 100, 100, .1)
    assert repeat['cached'] and repeat['cache_dir'] == first['cache_dir']

    arrange.trimesh.creation.box(extents=(3, 2, .2)).export(path)
    os.utime(path, ns=(first_stats.st_atime_ns, first_stats.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (first_stats.st_size, first_stats.st_mtime_ns)
    changed = arrange.slice_stl_to_cache(path, 100, 100, .1)
    assert not changed['cached'] and changed['model_size_mm'][0] == 3
    assert first['model_size_mm'][0] == 1 and changed['cache_dir'] != first['cache_dir']

    image = changed['images'][0]
    before = image.stat()
    raw = image.read_bytes()
    image.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    os.utime(image, ns=(before.st_atime_ns, before.st_mtime_ns))
    start = threading.Barrier(2)

    def load_cache():
        start.wait(timeout=2)
        return arrange.slice_stl_to_cache(path, 100, 100, .1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        left = pool.submit(load_cache)
        right = pool.submit(load_cache)
        results = [left.result(timeout=8), right.result(timeout=8)]
    assert sorted(result['cached'] for result in results) == [False, True]
    assert results[0]['cache_dir'] == results[1]['cache_dir'] != changed['cache_dir']
    assert results[0]['images'][0].read_bytes() == raw
    results[0]['images'][0].unlink()
    repaired = arrange.slice_stl_to_cache(path, 100, 100, .1)
    assert not repaired['cached'] and repaired['images'][0].read_bytes() == raw
