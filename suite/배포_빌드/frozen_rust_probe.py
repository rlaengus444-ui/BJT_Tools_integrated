"""Mandatory opt-in native proof using the production BJT backend instance."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

from release_native import IR_REPETITIONS, IR_ROWS, OVERLAY_OPS, OVERLAY_SHAPE, digest, verify_native

EXPECTED_CASES = ('reconstruct_crop_center', 'hex_line_xyz_bmp', 'square_line_xy_png',
                  'hex_face_xyz', 'shell_only', 'model_full')


def compare_fixtures(rust, python):
    left, right = rust.get('cases', []), python.get('cases', [])
    if len(left) != 6 or len(right) != 6:
        raise RuntimeError('Expected all six BJT fixtures under each backend')
    if tuple(case.get('case') for case in left) != EXPECTED_CASES:
        raise RuntimeError('Required six production BJT fixture cases changed')
    fields = ('case', 'status', 'stats', 'images', 'previews_count',
              'progress_ends_at_100', 'report_status')
    for actual, expected in zip(left, right):
        if (actual.get('status') != 'passed' or expected.get('status') != 'passed'
                or actual.get('report_status') != 'completed'
                or not actual.get('progress_ends_at_100')
                or actual.get('stats', {}).get('triangles', 0) <= 0
                or not actual.get('stats', {}).get('sha256')
                or {key: actual.get(key) for key in fields} !=
                   {key: expected.get(key) for key in fields}):
            raise RuntimeError('Rust/Python BJT fixture parity failed: ' + actual.get('case', '?'))
    return [case['case'] for case in left]


def reject_missing_dll(module, backend, base):
    # Use the exact module alias loaded by _bjt_native_edge_backend; importing
    # bjt_mesh_native again would exercise a different cache and instance.
    wrapper = sys.modules[type(backend).__module__]
    original = wrapper._library_path
    wrapper._library_path = lambda: Path(base) / 'native/__missing_rust_release_probe__.dll'
    wrapper._load_backend.cache_clear()
    try:
        try:
            module._bjt_native_edge_backend('rust')
        except wrapper.NativeUnavailableError:
            return True
        raise RuntimeError('Missing Rust DLL silently fell back during release verification')
    finally:
        wrapper._library_path = original
        wrapper._load_backend.cache_clear()


def exercise_overlay(module, backend):
    """Require a real native result for each operation and exact NumPy parity."""
    import numpy as np
    rng = np.random.default_rng(1135)
    planes = [rng.integers(0, 256, size=OVERLAY_SHAPE, dtype=np.uint8) for _ in range(4)]
    before = [a.tobytes() for a in planes]
    calls = dict.fromkeys(OVERLAY_OPS, 0)
    original = backend.overlay_u8

    def instrument(arrays, operation, *args):
        result = original(arrays, operation, *args)
        if result is None:
            raise RuntimeError('Production Rust overlay declined ' + operation)
        calls[operation] += 1
        return result

    previous = os.environ.get('BJT_MESH_BACKEND')
    pixels = 0
    try:
        backend.overlay_u8 = instrument
        for label, white in (('grayscale max', True), ('grayscale min', True),
                             ('add clamp', True), ('binary union', True), ('binary union', False)):
            args = (planes, label, 128, white, 202, 17)
            os.environ['BJT_MESH_BACKEND'] = 'rust'
            if module._overlay_backend() is not backend:
                raise RuntimeError('Overlay must use the verified production Rust instance')
            actual = module.overlay_arrays(*args)
            os.environ['BJT_MESH_BACKEND'] = 'python'
            if module._overlay_backend() is not None:
                raise RuntimeError('Forced Python overlay unexpectedly selected Rust')
            expected = module.overlay_arrays(*args)
            if (actual.dtype != np.uint8 or actual.shape != OVERLAY_SHAPE
                    or not np.array_equal(actual, expected) or before != [a.tobytes() for a in planes]):
                raise RuntimeError('Overlay source or output pixels changed: ' + label)
            pixels += actual.size
    finally:
        backend.overlay_u8 = original
        if previous is None:
            os.environ.pop('BJT_MESH_BACKEND', None)
        else:
            os.environ['BJT_MESH_BACKEND'] = previous
    if calls != dict.fromkeys(OVERLAY_OPS, 1):
        raise RuntimeError('Missing production Rust overlay calls')
    return {'abi_version': 1, 'parity': True, 'calls': calls, 'pixels': pixels}


def exercise_edge_rows(module, backend):
    """Check row bytes and disk bucket IDs separately from aggregate counts."""
    import numpy as np
    triangles = np.array([[[0, 0, 0], [-3, 0, 0], [0, 2, 0]],
                          [[0, 0, -5], [0, 0, 0], [0, -4, -5]],
                          [[1, 2, 3], [1, 2, 3], [1.25, -9, 0]]], dtype='<f4')
    bits = triangles.view('<u4')
    before = bits.tobytes()
    rows = np.empty(len(bits) * 3, dtype=module._BJT_EDGE_DTYPE)
    ids = np.empty(len(rows), dtype=np.uint16)
    actual, buckets = np.empty_like(rows), np.empty_like(ids)
    with np.errstate(over='ignore'):
        module._bjt_edges_and_buckets(bits, rows, ids, 255)
    if (not backend.build_edge_rows(bits, actual, buckets, 255) or bits.tobytes() != before
            or actual.tobytes() != rows.tobytes() or buckets.tobytes() != ids.tobytes()):
        raise RuntimeError('Frozen Rust edge rows or bucket IDs differ from the reference')
    return True


def exercise_slices():
    from io import BytesIO
    from PIL import Image
    from ir_feedback import slice_data as sd
    result = {}
    config = sd.SliceConfig(1.75, 100, 120, False, 73)
    for fmt in ('PNG', 'BMP'):
        img = Image.frombytes('RGB', (37, 23), bytes(i * 71 % 256 for i in range(37 * 23 * 3)))
        stream = BytesIO()
        img.save(stream, fmt)
        raw = stream.getvalue()
        geometry = (img.size, *sd._circle(*img.size, config))
        with Image.open(BytesIO(raw)) as check:
            native = sd.slice_native.measure(raw, check, config, geometry)
        fn = sd.slice_native.backend
        try:
            sd.slice_native.backend = lambda: None
            reference, _ = sd._measure(raw, config, geometry)
        finally:
            sd.slice_native.backend = fn
        if native != reference or sd._measure(raw, config, geometry)[0] != reference:
            raise RuntimeError('IR native decode or coverage mismatch ' + fmt)
        result[fmt.lower()] = True
    return dict(result, parity=True)


def exercise_ir(expected_path, root):
    """Read an owned synthetic job through the production reader, without a UI."""
    from ir_feedback import csv_source as source
    parser = source.rust_parser
    original_backend = parser.backend
    backend = original_backend()
    if backend is None or backend.path != expected_path:
        raise RuntimeError('Production IR must use the same verified native DLL')
    logs = root / 'Logs'
    logs.mkdir(parents=True)
    monitoring = root / f'20261027_060143_{IR_ROWS}-layer'
    monitoring.mkdir()
    log = logs / 'fixture_M2.log'
    csv = monitoring / 'LayerDatasheet_20261027_060143.csv'
    log.write_bytes(b'2026-10-27 AM060139...[BJT - AUTO]: AutoPrint started!\r\n' +
        b''.join(b'plain status line\r\n' * 64 +
                 f'2026-10-27 AM060143...[BJT - AUTO]: Layer: {i} -> Current Z = 1.0\r\n'.encode()
                 for i in range(IR_ROWS)))
    csv.write_bytes((','.join(source.MonitoringCsvReader.REQUIRED) + '\r\n').encode() +
        b''.join(f'{i+1},10/27/2026 06:01:43,2026-10-27 06:01:45.25,10/27/2026 06:01:49,75\r\n'.encode()
                 for i in range(IR_ROWS)))
    target = source.MachineWindow('M2', 1, 2, 'fixture', str(root / 'fixture.exe'))

    def read():
        return source.MonitoringCsvReader(target, roots=[root], clock=lambda: 1800000000).read()

    calls = dict.fromkeys(('record_time', 'log_spans', 'csv_ends'), 0)
    methods = {name: getattr(backend, name) for name in calls}
    def instrument(name):
        def execute(data):
            result = methods[name](data)
            if result:
                calls[name] += 1
            return result
        return execute
    try:
        for name in calls:
            setattr(backend, name, instrument(name))
        snapshot = read()
    finally:
        for name, method in methods.items():
            setattr(backend, name, method)
    if (calls != {'record_time': 3 * IR_ROWS, 'log_spans': 1, 'csv_ends': 1}
            or not snapshot.token or not snapshot.token.get('job')
            or snapshot.sample.layer_index != IR_ROWS - 1 or snapshot.sample.delay_seconds != 3.75):
        raise RuntimeError('IR fixture did not use all three native parser functions')
    # Record paired medians, not a machine-dependent wall-time release cutoff.
    timings = {'rust': [], 'python': []}
    try:
        parser.backend = lambda: None
        if read() != snapshot:
            raise RuntimeError('IR Rust and Python job, CSV or evidence differs')
        for index in range(IR_REPETITIONS):
            for mode in (('rust', 'python') if index % 2 == 0 else ('python', 'rust')):
                parser.backend = original_backend if mode == 'rust' else (lambda: None)
                start = perf_counter_ns()
                actual = read()
                timings[mode].append(perf_counter_ns() - start)
                if actual != snapshot:
                    raise RuntimeError('IR parity changed during repeated reads')
    finally:
        parser.backend = original_backend
    return {'abi_version': parser.ABI_VERSION, 'rows': IR_ROWS, 'parity': True, 'calls': calls,
            'repetitions': IR_REPETITIONS, 'median_ns': {key: median(values) for key, values in timings.items()}}


def run(base):
    from suite_loader import ToolLoader
    base = Path(base).resolve()
    if not getattr(sys, 'frozen', False) or base.name != '_internal':
        raise RuntimeError('Rust release proof must run inside the frozen Windows bundle')
    native = verify_native(base / 'native')
    loader = ToolLoader()
    module = loader.load('bjt')
    backend = module._bjt_native_edge_backend('rust')
    expected_path = (base / 'native/bjt_mesh_native.dll').resolve()
    if (backend.path != expected_path or not backend.can_pack_grid
            or not backend.can_build_edge_rows or not backend.can_overlay):
        raise RuntimeError('Production BJT must load the bundled mesh and overlay kernels')
    rejected = reject_missing_dll(module, backend, base)
    backend = module._bjt_native_edge_backend('rust')
    if (backend.path != expected_path or not backend.can_pack_grid
            or not backend.can_build_edge_rows or not backend.can_overlay):
        raise RuntimeError('Production Rust backend changed after the absence test')
    overlay = exercise_overlay(loader.load('overlay'), backend)
    edge_rows_parity = exercise_edge_rows(module, backend)
    helper = base / 'frozen_validation/bjt_fixtures.py'
    spec = importlib.util.spec_from_file_location('_bjt_frozen_rust_fixtures', helper)
    fixtures = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fixtures
    spec.loader.exec_module(fixtures)
    usage = {name: {'success_calls': 0, 'rows': 0}
             for name in ('sort_count', 'pack_grid_triangles', 'build_edge_rows')}
    originals = {name: getattr(backend, name) for name in usage}
    def instrument(name):
        def execute(rows, *args, **kwargs):
            value = originals[name](rows, *args, **kwargs)
            if name == 'build_edge_rows' and value is not True:
                raise RuntimeError('Production Rust edge row preparation declined a fixture')
            if len(rows):
                usage[name]['success_calls'] += 1
                usage[name]['rows'] += len(rows) * (3 if name == 'build_edge_rows' else 1)
            return value
        return execute
    previous = os.environ.get('BJT_MESH_BACKEND')
    try:
        for name in usage:
            setattr(backend, name, instrument(name))
        with tempfile.TemporaryDirectory(prefix='BJT_frozen_Rust_') as directory:
            os.environ['BJT_MESH_BACKEND'] = 'rust'
            if module._bjt_native_edge_backend() is not backend:
                raise RuntimeError('Instrumented instance is not the production Rust backend')
            rust = fixtures.run(module, Path(directory) / 'rust')
            if any(value['success_calls'] <= 0 or value['rows'] <= 0 for value in usage.values()):
                raise RuntimeError('BJT fixtures did not execute all nonempty Rust mesh kernels')
            rust_usage = {name: dict(value) for name, value in usage.items()}
            os.environ['BJT_MESH_BACKEND'] = 'python'
            if module._bjt_native_edge_backend() is not None:
                raise RuntimeError('Python parity fixtures must use the Python backend')
            python = fixtures.run(module, Path(directory) / 'python')
            if usage != rust_usage:
                raise RuntimeError('Forced Python fixtures unexpectedly called Rust')
            cases = compare_fixtures(rust, python)
            slices = exercise_slices()
            ir_parser = exercise_ir(expected_path, Path(directory) / 'ir')
    finally:
        for name, original in originals.items():
            setattr(backend, name, original)
        if previous is None:
            os.environ.pop('BJT_MESH_BACKEND', None)
        else:
            os.environ['BJT_MESH_BACKEND'] = previous
    return {'passed': True, 'frozen': True, 'commit': os.environ.get('BJT_RELEASE_COMMIT'),
            'native': native, 'backend_path': str(backend.path), 'can_pack_grid': True,
            'missing_dll_rejected': rejected, 'native_calls': rust_usage,
            'slices': slices, 'ir_parser': ir_parser, 'overlay': overlay, 'edge_rows_parity': edge_rows_parity,
            'parity': True, 'fixture_count': len(cases), 'cases': cases,
            'rust_fixtures': rust, 'python_fixtures': python,
            'source_manifest_sha256': digest(base / 'source_manifest.json'),
            'executable_sha256': digest(sys.executable)}
