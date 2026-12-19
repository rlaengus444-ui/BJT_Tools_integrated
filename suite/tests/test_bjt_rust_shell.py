"""Byte-level parity and safe fallbacks for the optional Shell Printing kernels."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bjt_mesh_native as native
from suite_loader import ToolLoader
import test_bjt_mesh_io as fixtures
from test_bjt_release_gates import probe
from test_bjt_rust_backend import fake_library, Function


class OptionalShellTests(unittest.TestCase):
    def test_older_or_incomplete_library_still_supports_original_mesh_backend(self):
        for version in (None, 0, 1, 2):
            lib = fake_library()
            if version is not None:
                lib.bjt_mesh_edge_rows_abi_version = Function(version)
                lib.bjt_overlay_abi_version = Function(version)
                if version != 1:
                    lib.bjt_mesh_build_edge_rows = Function(0)
                    lib.bjt_overlay_reduce_u8 = Function(0)
            with self.subTest(version=version), patch.object(native.ctypes, 'CDLL', return_value=lib):
                backend = native.NativeBackend('example')
                self.assertFalse(backend.can_build_edge_rows)
                self.assertFalse(backend.can_overlay)
                self.assertEqual(backend.sort_count(np.empty(0, native.EDGE_DTYPE)), (0,) * 5)


@unittest.skipUnless(native.backend_status()['can_overlay'] and native.backend_status()['can_build_edge_rows'],
                     'optional Rust Shell Printing kernels are absent')
class RustShellTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'BJT_MESH_BACKEND': 'rust'})
        env.start()
        self.addCleanup(env.stop)
        self.overlay = ToolLoader().load('overlay')
        self.backend = fixtures.KERNEL['_bjt_native_edge_backend']('rust')
        self.assertIs(self.overlay._overlay_backend(), self.backend)

    def test_all_pixel_pairs_polarities_thresholds_and_clamp(self):
        left, right = np.indices((256, 256), dtype=np.uint8)
        left.flags.writeable = right.flags.writeable = False
        before = left.tobytes(), right.tobytes()
        for mode in ('grayscale max', 'grayscale min', 'add clamp', 'binary union', 'or'):
            for white in (True, False):
                for threshold in (-1, 0, 1, 127, 128, 254, 255, 300):
                    args = ([left, right], mode, threshold, white, 219, 23)
                    with patch.dict(os.environ, {'BJT_MESH_BACKEND': 'python'}):
                        reference = self.overlay.overlay_arrays(*args)
                    with patch.object(np, 'stack', side_effect=AssertionError('unexpected fallback')):
                        actual = self.overlay.overlay_arrays(*args)
                    self.assertEqual(actual.dtype, np.uint8)
                    np.testing.assert_array_equal(actual, reference)
        self.assertEqual(before, (left.tobytes(), right.tobytes()))
        planes = [np.array([[255, 1, 0]], dtype=np.uint8)] * 258
        actual = self.overlay.overlay_arrays(planes, '더하기', 0, False, 0, 255)
        np.testing.assert_array_equal(actual, [[255, 255, 0]])

    def test_overlay_unsupported_or_partial_failure_restarts_with_original_inputs(self):
        planes = [np.full((3, 4), value, dtype=np.uint8) for value in (75, 50, 10)]
        before = [a.tobytes() for a in planes]
        original = self.backend._overlay
        calls = []

        def decline_second(*args):
            calls.append(args[4])
            return original(*args) if len(calls) == 1 else 8

        with patch.object(self.backend, '_overlay', side_effect=decline_second):
            result = self.overlay.overlay_arrays(planes, 'add', 0, True, 0, 255)
        self.assertEqual(calls, [2, 2])
        np.testing.assert_array_equal(result, np.full((3, 4), 135))
        self.assertEqual(before, [a.tobytes() for a in planes])
        with patch.object(self.backend, '_overlay', side_effect=AssertionError('unsupported input')):
            for group in (planes[:1], [a[:, ::2] for a in planes], [a.astype(np.uint16) for a in planes]):
                actual = self.overlay.overlay_arrays(group, 'max', 0, True, 0, 255)
                np.testing.assert_array_equal(actual, group[0])
            with self.assertRaises(ValueError):
                self.overlay.overlay_arrays([planes[0], planes[1][:1]], 'max', 0, True, 0, 255)
            with self.assertRaises(ValueError):
                self.overlay.overlay_arrays([], 'max', 0, True, 0, 255)

    def test_edge_keys_direction_contact_and_bucket_bytes_for_every_mask(self):
        rng = np.random.default_rng(1135)
        limit = np.finfo(np.float32)
        tri = np.concatenate((fixtures.cube((-2, -1, -1)), fixtures.cube((1, 1, 0)),
                              rng.normal(size=(137, 3, 3)).astype('<f4'),
                              np.array([[[1, 2, 3], [1, 2, 3], [1, 2, 3]],
                                        [[-0., 0, 0], [-limit.max, 0, 0], [0, limit.smallest_subnormal, 0]],
                                        [[0, limit.tiny, 0], [0, -limit.tiny, 0], [0, 0, limit.max]]], '<f4')))
        tri[tri == 0] = 0.0
        bits = tri.view('<u4')
        self.assertFalse(bits.flags.owndata)
        bits.flags.writeable = False
        before = bits.tobytes()
        rows = np.empty(len(tri) * 3, native.EDGE_DTYPE)
        ids = np.empty(len(rows), np.uint16)
        with np.errstate(over='ignore'):
            fixtures.KERNEL['_bjt_edges_and_buckets'](bits, rows, ids, 255)
        actual, buckets = np.empty_like(rows), np.empty_like(ids)
        for mask in range(256):
            self.assertTrue(self.backend.build_edge_rows(bits, actual, buckets, mask))
            self.assertEqual(rows.tobytes(), actual.tobytes())
            self.assertEqual((ids & mask).tobytes(), buckets.tobytes())
        self.assertEqual(before, bits.tobytes())
        with patch.object(self.backend, '_edge_rows', side_effect=AssertionError('invalid buffer')):
            for args in ((bits, rows, ids, 256), (bits, rows, ids, -1),
                         (bits, rows[:], ids, 0), (bits, rows, ids[:], 0),
                         (bits[:, :, ::-1], rows, ids, 0), (tri, rows, ids, 0)):
                self.assertFalse(self.backend.build_edge_rows(*args))

    def test_mixed_native_and_reference_chunks_keep_disk_bucket_matches(self):
        case = fixtures.ExactEdgeVerifierTests('test_multiple_input_chunks')
        self.addCleanup(case.doCleanups)
        case.setUp()
        triangles = np.zeros((1001, 3, 3), dtype=np.float32)
        triangles[:, :, 0] = np.arange(1001, dtype=np.float32)[:, None] * 3
        triangles[:, 1, 0] += 1
        triangles[:, 2, 1] = 1
        triangles[-1] = triangles[0, [0, 2, 1]]
        triangles[triangles == 0] = -0.0
        reference = case.verify(triangles, budget=80_000, backend='python')
        self.assertEqual(reference, fixtures.expected_metrics(boundary=2997, unique=3000))
        original = self.backend._edge_rows
        calls = []

        def decline_second(*args):
            calls.append((args[1], args[-1]))
            return original(*args) if len(calls) == 1 else 8

        with patch.object(self.backend, '_edge_rows', side_effect=decline_second):
            self.assertEqual(case.verify(triangles, budget=80_000, backend='rust'), reference)
        self.assertEqual(calls, [(1000, 7), (1, 7)])

    def test_frozen_probes_require_real_production_results(self):
        module = SimpleNamespace(**{key: fixtures.KERNEL[key] for key in ('_BJT_EDGE_DTYPE', '_bjt_edges_and_buckets')})
        self.assertTrue(probe.exercise_edge_rows(module, self.backend))
        self.assertTrue(probe.exercise_overlay(self.overlay, self.backend)['parity'])
        with patch.object(self.backend, '_edge_rows', return_value=8), self.assertRaises(RuntimeError):
            probe.exercise_edge_rows(module, self.backend)
        with patch.object(self.backend, '_overlay', return_value=8), self.assertRaises(RuntimeError):
            probe.exercise_overlay(self.overlay, self.backend)
        self.assertEqual(os.environ['BJT_MESH_BACKEND'], 'rust')
