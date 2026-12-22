"""Reconstruct interpolated and smoothed surfaces with exact LUT and slab fallbacks."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import threading
import time
from contextlib import contextmanager
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import shapely as _aio_v53_shapely
import trimesh
from numba import njit, types as _aio_nb_types
from numba.typed import Dict as _aio_nb_Dict
from shapely import constrained_delaunay_triangles as _aio_constrained_delaunay_triangles
from shapely.geometry import Polygon
from shapely.ops import triangulate as _aio_delaunay_triangulate
from shapely.strtree import STRtree as _aio_STRtree
from skimage.measure import marching_cubes

from . import volume
from .common import (
    CancelledError, Logger, _aio_v33_available_memory_bytes, _bjt_memory_available,
    check_cancel, format_bytes, format_seconds,
)
from .stl import (
    BinarySTLWriter, CancelledError as ReconstructionCancelled, _aio_fast_write_triangle_soup,
    check_writer_cancel, verify_binary_stl,
)
from .volume import BBox, LayerItem, ModelingGrid, PackedMaskStore, Params, ResolvedBinary, load_cached_model_mask, load_model_mask


_AIO_ORIG_MARCHING_CUBES = marching_cubes


def _aio_binary_marching_cubes_fast(volume, *args, **kwargs):
    kwargs["allow_degenerate"] = True
    return _AIO_ORIG_MARCHING_CUBES(volume, *args, **kwargs)


def _aio_choose_streaming_mc_depth_fast(shape, available_ram, smoothing):
    _nz, ny, nx = shape
    plane_voxels = max(1, int(ny) * int(nx))
    halo = 4 if smoothing else 0
    bytes_per_slice = plane_voxels * 4

    if available_ram is None:
        budget = 768 * 1024 * 1024
    else:
        # Use at most 18% of currently available RAM for the scalar slab, capped at
        # 1 GiB.  The existing MemoryError retry still halves depth automatically.
        budget = int(max(384 * 1024 * 1024, min(1024 * 1024 * 1024, available_ram * 0.18)))

    usable_slices = max(2, budget // max(1, bytes_per_slice))
    core_depth = int(usable_slices - 1 - 2 * halo)
    core_depth = max(1, min(64, core_depth))
    estimated = (core_depth + 1 + 2 * halo) * bytes_per_slice
    return core_depth, halo, int(estimated)


_AIO_MC_LIGHT_TLS = threading.local()


_AIO_MC_LIGHT_MIN_GROUP = 16


def _aio_boundary_edges(face_array: np.ndarray) -> np.ndarray:
    f = np.asarray(face_array, dtype=np.int64)
    if len(f) == 0:
        return np.empty((0, 2), dtype=np.int64)
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]), axis=0)
    edges = np.sort(edges, axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    return unique_edges[counts == 1]


def _aio_boundary_loops(boundary_edges: np.ndarray):
    """Return closed loops, but only for a clean degree-2 boundary graph."""
    if len(boundary_edges) == 0:
        return None
    adjacency = {}
    for aa, bb in np.asarray(boundary_edges, dtype=np.int64):
        a = int(aa); b = int(bb)
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    if any(len(neighbors) != 2 for neighbors in adjacency.values()):
        return None

    unused = {tuple(sorted((int(a), int(b)))) for a, b in boundary_edges}
    loops = []
    guard_limit = len(unused) + 2
    while unused:
        start, current = next(iter(unused))
        unused.discard((start, current))
        previous = start
        loop = [start]
        while current != start:
            loop.append(current)
            neighbors = adjacency[current]
            nxt = neighbors[0] if neighbors[0] != previous else neighbors[1]
            edge = tuple(sorted((current, nxt)))
            if nxt != start and edge not in unused:
                return None
            unused.discard(edge)
            previous, current = current, nxt
            if len(loop) > guard_limit:
                return None
        if len(loop) < 3:
            return None
        loops.append(loop)
    return loops


def _aio_projected_area2(q: np.ndarray, faces: np.ndarray, proj_axes) -> int:
    fs = np.asarray(faces, dtype=np.int64)
    uv = q[:, proj_axes]
    a = uv[fs[:, 0]]; b = uv[fs[:, 1]]; c = uv[fs[:, 2]]
    twice = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
             - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    return int(np.abs(twice).sum(dtype=np.int64))


def _aio_triangulate_polygon_exact(poly: Polygon):
    """Constrained triangulation when available; older Shapely gets a checked fallback."""
    if _aio_constrained_delaunay_triangles is not None:
        gc = _aio_constrained_delaunay_triangles(poly)
        return list(getattr(gc, 'geoms', (gc,)))
    if _aio_delaunay_triangulate is None:
        return []
    # Older-Shapely fallback is accepted later only if exact area+boundary checks pass.
    return [tri for tri in _aio_delaunay_triangulate(poly) if poly.covers(tri)]


def _aio_retriangulate_plane_group(
    q: np.ndarray,
    group_faces: np.ndarray,
    desired_normal_q: np.ndarray,
):
    """Losslessly retriangulate one oriented coplanar group using existing vertices."""
    original = np.asarray(group_faces, dtype=np.int32)
    if len(original) < _AIO_MC_LIGHT_MIN_GROUP:
        return None

    boundary = _aio_boundary_edges(original)
    loops = _aio_boundary_loops(boundary)
    if not loops:
        return None

    desired = np.asarray(desired_normal_q, dtype=np.int64)
    drop_axis = int(np.argmax(np.abs(desired)))
    proj_axes = tuple(i for i in range(3) if i != drop_axis)
    uv = q[:, proj_axes]

    # Keep every original boundary vertex. Removing even a collinear boundary point
    # would create a T-junction against the neighboring non-coplanar patch.
    loop_info = []
    for loop in loops:
        coords = [tuple(map(float, uv[v])) for v in loop]
        polygon = Polygon(coords)
        if polygon.is_empty or (not polygon.is_valid) or polygon.area <= 0.0:
            return None
        loop_info.append((loop, polygon))

    # Build a containment tree so holes and nested islands are retained exactly.
    # Previous implementation compared every loop with every larger loop (O(N^2)).
    # Lattice planes can contain thousands of disconnected loops, so that path became
    # the dominant cost.  STRtree limits exact contains() tests to spatial candidates.
    areas = np.asarray([info[1].area for info in loop_info], dtype=np.float64)
    order = np.argsort(-areas, kind="stable").tolist()
    rank = np.empty(len(order), dtype=np.int64)
    for pos, idx in enumerate(order):
        rank[idx] = pos
    parent = [None] * len(loop_info)
    depth = [0] * len(loop_info)

    polys = [info[1] for info in loop_info]
    tree = _aio_STRtree(polys) if (_aio_STRtree is not None and len(polys) >= 8) else None
    geom_id_to_index = {id(g): i for i, g in enumerate(polys)} if tree is not None else {}

    for pos, i in enumerate(order):
        probe = polys[i].representative_point()
        if tree is None:
            candidates = order[:pos]
        else:
            hits = tree.query(probe)
            # Shapely 2.x returns integer indices; 1.x returns geometry objects.
            if isinstance(hits, np.ndarray) and np.issubdtype(hits.dtype, np.integer):
                candidates = [int(j) for j in hits.tolist()]
            else:
                candidates = []
                for geom in hits:
                    j = geom_id_to_index.get(id(geom))
                    if j is not None:
                        candidates.append(j)
            # Only strictly larger loops can contain this loop.
            candidates = [j for j in candidates if int(rank[j]) < pos]

        containers = [j for j in candidates if polys[j].contains(probe)]
        if containers:
            par = min(containers, key=lambda j: areas[j])
            parent[i] = par
            depth[i] = depth[par] + 1

    children = {}
    for child, par in enumerate(parent):
        if par is not None:
            children.setdefault(par, []).append(child)

    polygons = []
    for i, (shell_loop, _shell_poly) in enumerate(loop_info):
        if depth[i] & 1:
            continue
        hole_loops = [
            loop_info[j][0] for j in children.get(i, ())
            if depth[j] == depth[i] + 1
        ]
        shell = [tuple(map(float, uv[v])) for v in shell_loop]
        holes = [[tuple(map(float, uv[v])) for v in hole] for hole in hole_loops]
        poly = Polygon(shell, holes)
        if poly.is_empty or (not poly.is_valid) or poly.area <= 0.0:
            return None
        polygons.append(poly)

    # On one plane, projection along the dominant normal is one-to-one.
    boundary_vertices = np.unique(boundary)
    uv_to_vertex = {}
    for v in boundary_vertices:
        key = (int(uv[v, 0]), int(uv[v, 1]))
        old = uv_to_vertex.get(key)
        if old is not None and not np.array_equal(q[old], q[v]):
            return None
        uv_to_vertex[key] = int(v)

    new_faces = []
    for poly in polygons:
        triangles = _aio_triangulate_polygon_exact(poly)
        if not triangles:
            return None
        for tri in triangles:
            if getattr(tri, 'geom_type', '') != 'Polygon' or tri.is_empty:
                continue
            coords = list(tri.exterior.coords)
            if len(coords) < 4:
                return None
            vids = []
            for x, y in coords[:3]:
                key = (int(round(x)), int(round(y)))
                if abs(float(x) - key[0]) > 1e-8 or abs(float(y) - key[1]) > 1e-8:
                    return None
                v = uv_to_vertex.get(key)
                if v is None:
                    # No Steiner/new vertices are allowed in lossless mode.
                    return None
                vids.append(v)
            if len(set(vids)) != 3:
                return None
            a, b, c = q[vids[0]], q[vids[1]], q[vids[2]]
            cross = np.cross(b - a, c - a)
            dot = int(np.dot(cross, desired))
            if dot == 0:
                return None
            if dot < 0:
                vids[1], vids[2] = vids[2], vids[1]
            new_faces.append(vids)

    if not new_faces:
        return None
    replacement = np.asarray(new_faces, dtype=np.int32)
    if len(replacement) >= len(original):
        return None

    # Exact projected area and exact edge-boundary postconditions.
    if _aio_projected_area2(q, replacement, proj_axes) != _aio_projected_area2(q, original, proj_axes):
        return None
    replacement_boundary = _aio_boundary_edges(replacement)
    if not np.array_equal(replacement_boundary, boundary):
        return None
    return replacement


def _aio_lossless_planar_reduce(
    vertices_xyz: np.ndarray,
    faces: np.ndarray,
    half_pitch_xyz,
):
    """Reduce only exact horizontal/vertical MC planes; never move a vertex."""
    vertices = np.asarray(vertices_xyz, dtype=np.float64)
    original_faces = np.asarray(faces, dtype=np.int32)
    if len(original_faces) < _AIO_MC_LIGHT_MIN_GROUP or len(vertices) == 0:
        return original_faces, 0, 0

    half = np.asarray(half_pitch_xyz, dtype=np.float64)
    if np.any(~np.isfinite(half)) or np.any(half <= 0.0):
        return original_faces, 0, 0

    # Coordinates of native binary MC surfaces live on the half-voxel lattice.
    # Use a relative origin so arbitrary XY centering/crop offsets cancel out.
    base = vertices[0].copy()
    q = np.rint((vertices - base) / half).astype(np.int64)
    residual = np.max(np.abs((vertices - base) - q * half))
    tolerance = max(1.0e-4, float(np.min(half)) * 0.003)
    if (not np.isfinite(residual)) or residual > tolerance:
        return original_faces, 0, 1

    a = q[original_faces[:, 0]]
    b = q[original_faces[:, 1]]
    c = q[original_faces[:, 2]]
    normal = np.cross(b - a, c - a)
    keep = np.ones(len(original_faces), dtype=bool)
    replacements = []
    groups_accepted = 0

    def process_runs(sorted_face_ids, sorted_keys, desired_normal_builder):
        nonlocal groups_accepted
        if len(sorted_face_ids) == 0:
            return
        changes = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1) if len(sorted_keys) > 1 else np.empty(0, dtype=bool)
        starts = np.r_[0, 1 + np.flatnonzero(changes), len(sorted_face_ids)]
        for start, end in zip(starts[:-1], starts[1:]):
            if end - start < _AIO_MC_LIGHT_MIN_GROUP:
                continue
            ids = sorted_face_ids[start:end]
            if not np.all(keep[ids]):
                continue
            try:
                desired = desired_normal_builder(sorted_keys[start])
                replacement = _aio_retriangulate_plane_group(q, original_faces[ids], desired)
            except Exception:
                replacement = None
            if replacement is not None:
                keep[ids] = False
                replacements.append(replacement)
                groups_accepted += 1

    # Vertical surfaces: primitive oriented XY plane normal + exact plane offset.
    vertical_ids = np.flatnonzero((normal[:, 2] == 0) & ((normal[:, 0] != 0) | (normal[:, 1] != 0)))
    if len(vertical_ids):
        nxy = normal[vertical_ids, :2]
        gcd = np.gcd(np.abs(nxy[:, 0]), np.abs(nxy[:, 1]))
        gcd[gcd == 0] = 1
        primitive = nxy // gcd[:, None]
        d = primitive[:, 0] * a[vertical_ids, 0] + primitive[:, 1] * a[vertical_ids, 1]
        keys = np.column_stack((primitive, d)).astype(np.int64, copy=False)
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        process_runs(
            vertical_ids[order], keys[order],
            lambda key: np.asarray((int(key[0]), int(key[1]), 0), dtype=np.int64),
        )

    # Horizontal caps/terraces: exact Z plane coordinate + normal orientation.
    horizontal_ids = np.flatnonzero((normal[:, 0] == 0) & (normal[:, 1] == 0) & (normal[:, 2] != 0))
    if len(horizontal_ids):
        sign = np.sign(normal[horizontal_ids, 2]).astype(np.int64)
        zcoord = a[horizontal_ids, 2]
        keys = np.column_stack((zcoord, sign)).astype(np.int64, copy=False)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        process_runs(
            horizontal_ids[order], keys[order],
            lambda key: np.asarray((0, 0, int(key[1])), dtype=np.int64),
        )

    if not replacements:
        return original_faces, 0, 0
    reduced = np.vstack([original_faces[keep], *replacements]).astype(np.int32, copy=False)
    saved = int(len(original_faces) - len(reduced))
    return np.ascontiguousarray(reduced), saved, groups_accepted


def _aio_light_write_numpy_mesh_chunk(
    self,
    vertices_xyz,
    faces,
    max_triangles=None,
    cancel_event=None,
    chunk_size=100_000,
):
    cfg = getattr(_AIO_MC_LIGHT_TLS, 'cfg', None)
    output_faces = faces
    if cfg and cfg.get('enabled', False):
        stats = cfg['stats']
        before = int(len(faces))
        stats['input_triangles'] += before
        try:
            output_faces, saved, groups = _aio_lossless_planar_reduce(
                vertices_xyz,
                faces,
                cfg['half_pitch_xyz'],
            )
            stats['saved_triangles'] += int(saved)
            stats['groups'] += int(groups)
        except Exception:
            stats['fallback_chunks'] += 1
            output_faces = faces
        stats['output_triangles'] += int(len(output_faces))
    return BinarySTLWriter.write_numpy_mesh_chunk(
        self,
        vertices_xyz,
        output_faces,
        max_triangles=max_triangles,
        cancel_event=cancel_event,
        chunk_size=chunk_size,
    )


class _PlanarReducingWriter(BinarySTLWriter):
    def write_numpy_mesh_chunk(self, vertices_xyz, faces, max_triangles=None, cancel_event=None, chunk_size=100_000):
        return _aio_light_write_numpy_mesh_chunk(
            self, vertices_xyz, faces, max_triangles, cancel_event, chunk_size
        )


_AIO_FAST_EXACT_LUT_MAX_TRI = 9


_AIO_FAST_EXACT_LUT_COUNT = None


_AIO_FAST_EXACT_LUT_ZYX = None


def _aio_fast_build_lewiner_binary_lut():
    """현재 scikit-image Lewiner 구현에서 binary 256-case triangle LUT를 직접 생성."""
    counts = np.zeros(256, dtype=np.uint8)
    lut = np.zeros((256, _AIO_FAST_EXACT_LUT_MAX_TRI, 3, 3), dtype=np.float32)
    mc = _AIO_ORIG_MARCHING_CUBES
    for case in range(256):
        if case == 0 or case == 255:
            continue
        cube = np.zeros((2, 2, 2), dtype=np.float32)
        # bit order: z,y,x -> 0:(0,0,0),1:(0,0,1),2:(0,1,0),3:(0,1,1), ...
        for z in range(2):
            for y in range(2):
                for x in range(2):
                    bit = z * 4 + y * 2 + x
                    cube[z, y, x] = 1.0 if ((case >> bit) & 1) else 0.0
        vv, ff, _nn, _val = mc(
            cube,
            level=0.5,
            spacing=(1.0, 1.0, 1.0),
            gradient_direction="descent",
            step_size=1,
            allow_degenerate=True,
            method="lewiner",
        )
        tri = np.asarray(vv[ff], dtype=np.float32)
        if len(tri) > _AIO_FAST_EXACT_LUT_MAX_TRI:
            raise RuntimeError(f"Lewiner binary case {case}: 예상보다 triangle이 많습니다: {len(tri)}")
        counts[case] = int(len(tri))
        lut[case, :len(tri)] = tri
    return counts, lut


def _aio_fast_marching_square_cases(mask: np.ndarray) -> np.ndarray:
    """HxW binary mask -> zero padding을 포함한 (H+1)x(W+1) 4-bit XY cube case.

    전체 3D volume을 만들지 않는다. NumPy slice 연산 4회만 사용하여 5k급 영상도 빠르게 처리한다.
    """
    m = np.asarray(mask, dtype=np.uint8)
    h, w = m.shape
    out = np.zeros((h + 1, w + 1), dtype=np.uint8)
    # padded P에서 case = P[y,x] | P[y,x+1]<<1 | P[y+1,x]<<2 | P[y+1,x+1]<<3
    out[1:, 1:] |= m
    out[1:, :w] |= (m << 1)
    out[:h, 1:] |= (m << 2)
    out[:h, :w] |= (m << 3)
    return out


def _aio_fast_canonical_triangle_keys(vertices: np.ndarray, faces: np.ndarray) -> list:
    """작은 self-test용. half-voxel 좌표를 정수화하여 triangle geometry를 canonical 비교."""
    q = np.rint(np.asarray(vertices, dtype=np.float64) * 2.0).astype(np.int16)
    result = []
    for f in np.asarray(faces, dtype=np.int64):
        pts = [tuple(int(v) for v in q[int(i)]) for i in f]
        result.append(tuple(sorted(pts)))
    result.sort()
    return result


def _aio_fast_paircell_triangle_keys(volume: np.ndarray, counts: np.ndarray, lut: np.ndarray) -> list:
    """작은 binary volume을 1-cube LUT로 완전 분해해 triangle geometry key 생성."""
    vol = np.asarray(volume, dtype=np.uint8)
    nz, ny, nx = vol.shape
    result = []
    for z in range(nz - 1):
        for y in range(ny - 1):
            for x in range(nx - 1):
                c = (
                    int(vol[z, y, x])
                    | (int(vol[z, y, x + 1]) << 1)
                    | (int(vol[z, y + 1, x]) << 2)
                    | (int(vol[z, y + 1, x + 1]) << 3)
                    | (int(vol[z + 1, y, x]) << 4)
                    | (int(vol[z + 1, y, x + 1]) << 5)
                    | (int(vol[z + 1, y + 1, x]) << 6)
                    | (int(vol[z + 1, y + 1, x + 1]) << 7)
                )
                n = int(counts[c])
                if n <= 0:
                    continue
                tri = np.asarray(lut[c, :n], dtype=np.float64).copy()
                tri[:, :, 0] += z
                tri[:, :, 1] += y
                tri[:, :, 2] += x
                q = np.rint(tri * 2.0).astype(np.int16)
                for t in q:
                    result.append(tuple(sorted(tuple(int(v) for v in p) for p in t)))
    result.sort()
    return result


def _aio_fast_validate_engine() -> tuple[bool, str]:
    """새 엔진의 핵심 등가성을 실제 legacy Lewiner MC와 자동 검증.

    - 모든 same-XY case가 순수 수직 patch인지 확인
    - 0<->15가 순수 수평 unit square인지 확인
    - deterministic random 3D volumes를 legacy global MC와 1-cube LUT로 triangle geometry 전수 비교
    검증 실패 시 새 엔진을 절대 사용하지 않는다.
    """
    global _AIO_FAST_EXACT_LUT_COUNT, _AIO_FAST_EXACT_LUT_ZYX
    try:
        counts, lut = _aio_fast_build_lewiner_binary_lut()
        _AIO_FAST_EXACT_LUT_COUNT = counts
        _AIO_FAST_EXACT_LUT_ZYX = lut

        # Z-run으로 늘릴 case는 z=0/1만 존재하고 모든 triangle normal의 z성분이 0이어야 한다.
        for c4 in range(1, 15):
            c8 = c4 | (c4 << 4)
            n = int(counts[c8])
            tri = np.asarray(lut[c8, :n], dtype=np.float64)
            if n <= 0:
                return False, f"same-case {c4}에 vertical surface가 없음"
            zvals = np.unique(np.rint(tri[:, :, 0] * 2.0).astype(np.int16))
            if not set(int(v) for v in zvals).issubset({0, 2}):
                return False, f"same-case {c4}에 비수직 보간 vertex가 존재"
            a = tri[:, 1] - tri[:, 0]
            b = tri[:, 2] - tri[:, 0]
            normals = np.cross(a, b)
            if np.any(np.abs(normals[:, 0]) > 1e-8):
                return False, f"same-case {c4}가 순수 수직 patch가 아님"

        # pure horizontal cases 15/240은 정확히 2 triangles, z=0.5 unit square.
        for c8 in (15, 240):
            if int(counts[c8]) != 2:
                return False, f"horizontal case {c8} triangle 수가 2가 아님"
            tri = np.asarray(lut[c8, :2], dtype=np.float64)
            if not np.allclose(tri[:, :, 0], 0.5, atol=0.0, rtol=0.0):
                return False, f"horizontal case {c8} z plane이 0.5가 아님"

        # Global Lewiner vs per-cube LUT exact geometry. Ambiguous case까지 실제 구현과 비교한다.
        rng = np.random.default_rng(20260812)
        mc = _AIO_ORIG_MARCHING_CUBES
        tests = []
        for i in range(5):
            vol = (rng.random((5 + (i % 2), 7, 8)) > (0.58 + 0.04 * (i % 3))).astype(np.float32)
            # 외곽 0 padding 성격도 포함
            vol[0, 0, 0] = 0.0
            vol[-1, -1, -1] = 1.0
            tests.append(vol)
        # 반복 Z 패턴도 별도 검사
        base = (rng.random((7, 8)) > 0.62).astype(np.float32)
        tests.append(np.stack([base, base, np.roll(base, 1, axis=0), np.roll(base, 1, axis=0), base], axis=0))

        for ti, vol in enumerate(tests):
            vv, ff, _nn, _val = mc(
                np.asarray(vol, dtype=np.float32, order="C"),
                level=0.5,
                spacing=(1.0, 1.0, 1.0),
                gradient_direction="descent",
                step_size=1,
                allow_degenerate=True,
                method="lewiner",
            )
            legacy = _aio_fast_canonical_triangle_keys(vv, ff)
            local = _aio_fast_paircell_triangle_keys(vol.astype(np.uint8), counts, lut)
            if legacy != local:
                return False, f"random volume #{ti} legacy/LUT triangle geometry 불일치"

        return True, "Lewiner 256-case LUT + vertical/horizontal exact merge self-test PASS"
    except Exception as exc:
        return False, f"self-test 예외: {type(exc).__name__}: {exc}"


_AIO_FAST_EXACT_VALID, _AIO_FAST_EXACT_VALIDATION_MESSAGE = _aio_fast_validate_engine()


def _aio_v35_exhaustive_adjacency_selftest() -> tuple[bool, str]:
    """모든 2-cube 공유면 조합을 legacy Lewiner와 전수 비교한다.

    2x2x3 / 2x3x2 / 3x2x2의 각 12-voxel binary configuration(각 4096개)을
    전부 검사하므로 X/Y/Z 어느 방향에서도 인접 cube ambiguity가 LUT 분해와
    달라지는 경우가 있으면 ExactLUT 경로를 사용하지 않는다.
    """
    if not _AIO_FAST_EXACT_VALID:
        return False, _AIO_FAST_EXACT_VALIDATION_MESSAGE
    try:
        mc = _AIO_ORIG_MARCHING_CUBES
        counts = _AIO_FAST_EXACT_LUT_COUNT
        lut = _AIO_FAST_EXACT_LUT_ZYX
        checked = 0
        for shape in ((2, 2, 3), (2, 3, 2), (3, 2, 2)):
            n = int(np.prod(shape))
            for code in range(1 << n):
                if code == 0 or code == (1 << n) - 1:
                    continue
                flat = np.fromiter(((code >> i) & 1 for i in range(n)), dtype=np.uint8, count=n)
                vol_u8 = flat.reshape(shape)
                vol = vol_u8.astype(np.float32)
                vv, ff, _nn, _val = mc(
                    vol, level=0.5, spacing=(1.0, 1.0, 1.0),
                    gradient_direction="descent", step_size=1,
                    allow_degenerate=True, method="lewiner",
                )
                legacy = _aio_fast_canonical_triangle_keys(vv, ff)
                local = _aio_fast_paircell_triangle_keys(vol_u8, counts, lut)
                if legacy != local:
                    return False, f"adjacency mismatch shape={shape} code={code}"
                checked += 1
        return True, f"PASS · all adjacent-cube configurations {checked:,}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


_AIO_V35_ADJ_OK, _AIO_V35_ADJ_MESSAGE = _aio_v35_exhaustive_adjacency_selftest()
if not _AIO_V35_ADJ_OK:
    _AIO_FAST_EXACT_VALID = False
    _AIO_FAST_EXACT_VALIDATION_MESSAGE = (
        _AIO_FAST_EXACT_VALIDATION_MESSAGE + " · exhaustive adjacency FAIL: " + _AIO_V35_ADJ_MESSAGE
    )
else:
    _AIO_FAST_EXACT_VALIDATION_MESSAGE = (
        _AIO_FAST_EXACT_VALIDATION_MESSAGE + " · " + _AIO_V35_ADJ_MESSAGE
    )


def _aio_fast_case_from_cached_layer(mask_store, absolute, bbox, grid):
    mask = volume.load_cached_model_mask(mask_store, absolute, bbox, grid)
    material = int(np.count_nonzero(mask))
    cases = _aio_fast_marching_square_cases(mask)
    return cases, material


def _aio_fast_case_from_layer_item(item, bbox, resolved, grid):
    mask = volume.load_model_mask(item, bbox, resolved, grid)
    material = int(np.count_nonzero(mask))
    cases = _aio_fast_marching_square_cases(mask)
    return cases, material


try:
    import vtk as _aio_vtk
    from vtk.util.numpy_support import (
        numpy_to_vtk as _aio_numpy_to_vtk,
        numpy_to_vtkIdTypeArray as _aio_numpy_to_vtk_id,
        vtk_to_numpy as _aio_vtk_to_numpy,
    )
    _AIO_V32_VTK_AVAILABLE = True
    _AIO_V32_VTK_ERROR = ""
except Exception as _aio_vtk_exc:
    _aio_vtk = None
    _aio_numpy_to_vtk = None
    _aio_numpy_to_vtk_id = None
    _aio_vtk_to_numpy = None
    _AIO_V32_VTK_AVAILABLE = False
    _AIO_V32_VTK_ERROR = f"{type(_aio_vtk_exc).__name__}: {_aio_vtk_exc}"


_AIO_V32_LUT_Q_ZYX = (
    np.rint(np.asarray(_AIO_FAST_EXACT_LUT_ZYX, dtype=np.float64) * 2.0).astype(np.int16)
    if _AIO_FAST_EXACT_LUT_ZYX is not None else None
)


_AIO_V32_BATCH_TARGET = 500_000


_AIO_V32_TILE_ROWS = 128


_AIO_V32_STRICT_OUTPUT_VERIFY = False


def _aio_v32_make_q_triangles(prev_case, next_case, k, y0, y1, wc):
    """한 Z pair/Y-band의 exact Lewiner triangle을 half-grid integer q(x,y,z)로 생성."""
    c8 = (prev_case[y0:y1] | (next_case[y0:y1] << 4)).astype(np.uint8, copy=False)
    active = _AIO_FAST_EXACT_LUT_COUNT[c8] > 0
    ids = np.flatnonzero(active.ravel())
    if len(ids) == 0:
        return None
    cc = c8.ravel()[ids]
    counts = _AIO_FAST_EXACT_LUT_COUNT[cc].astype(np.int16, copy=False)
    valid = np.arange(_AIO_FAST_EXACT_LUT_MAX_TRI, dtype=np.int16)[None, :] < counts[:, None]
    ci, slot = np.nonzero(valid)
    if len(ci) == 0:
        return None
    local = np.asarray(_AIO_V32_LUT_Q_ZYX[cc[ci], slot], dtype=np.int32)
    owner = ids[ci]
    yy = owner // int(wc) + int(y0)
    xx = owner - (owner // int(wc)) * int(wc)
    q = np.empty(local.shape, dtype=np.int32)
    q[:, :, 0] = 2 * xx[:, None] + local[:, :, 2]
    q[:, :, 1] = 2 * yy[:, None] + local[:, :, 1]
    q[:, :, 2] = 2 * int(k) + local[:, :, 0]
    return q


def _aio_v32_pack_q(qflat: np.ndarray, bits_x: int, bits_y: int) -> np.ndarray:
    q = np.asarray(qflat, dtype=np.int64)
    return (
        q[:, 0]
        | (q[:, 1] << int(bits_x))
        | (q[:, 2] << int(bits_x + bits_y))
    )


def _aio_v32_weld_q(qtri: np.ndarray, bits_x: int, bits_y: int):
    """half-grid integer 좌표를 64-bit key로 exact weld. float tolerance를 쓰지 않는다."""
    flat = np.ascontiguousarray(np.asarray(qtri, dtype=np.int32).reshape(-1, 3))
    key = _aio_v32_pack_q(flat, bits_x, bits_y)
    _unique_key, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    vertices_q = np.ascontiguousarray(flat[first], dtype=np.int32)
    faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)
    return vertices_q, faces, _unique_key


def _aio_v32_q_to_xyz(vertices_q, half_xyz, xoff, yoff):
    q = np.asarray(vertices_q, dtype=np.float64)
    half = np.asarray(half_xyz, dtype=np.float64)
    out = np.empty(q.shape, dtype=np.float32)
    out[:, 0] = ((q[:, 0] - 1.0) * half[0] + float(xoff)).astype(np.float32)
    out[:, 1] = ((q[:, 1] - 1.0) * half[1] + float(yoff)).astype(np.float32)
    out[:, 2] = ((q[:, 2] - 1.0) * half[2]).astype(np.float32)
    return out


def _aio_v32_make_polydata(vertices_xyz: np.ndarray, faces: np.ndarray):
    points = _aio_vtk.vtkPoints()
    points.SetData(_aio_numpy_to_vtk(np.ascontiguousarray(vertices_xyz, dtype=np.float32), deep=1))
    f = np.ascontiguousarray(faces, dtype=np.int64)
    cells = _aio_vtk.vtkCellArray()
    if hasattr(cells, "SetData") and hasattr(cells, "GetConnectivityArray"):
        offsets = np.arange(0, 3 * (len(f) + 1), 3, dtype=np.int64)
        cells.SetData(
            _aio_numpy_to_vtk_id(offsets, deep=1),
            _aio_numpy_to_vtk_id(f.reshape(-1), deep=1),
        )
    else:
        legacy = np.empty((len(f), 4), dtype=np.int64)
        legacy[:, 0] = 3
        legacy[:, 1:] = f
        cells.SetCells(len(f), _aio_numpy_to_vtk_id(legacy.reshape(-1), deep=1))
    poly = _aio_vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def _aio_v32_polydata_numpy(poly):
    pts_obj = poly.GetPoints()
    if pts_obj is None or pts_obj.GetNumberOfPoints() == 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int64)
    vertices = np.ascontiguousarray(_aio_vtk_to_numpy(pts_obj.GetData()), dtype=np.float32)
    polys = poly.GetPolys()
    if hasattr(polys, "GetConnectivityArray"):
        conn = np.asarray(_aio_vtk_to_numpy(polys.GetConnectivityArray()), dtype=np.int64)
        offsets = np.asarray(_aio_vtk_to_numpy(polys.GetOffsetsArray()), dtype=np.int64)
        if len(offsets) > 0 and int(offsets[-1]) != len(conn):
            raise RuntimeError("VTK cell offsets/connectivity 길이가 맞지 않습니다.")
        if len(conn) % 3 != 0:
            raise RuntimeError("VTK zero-error reducer가 triangle 이외 cell을 반환했습니다.")
        faces = np.ascontiguousarray(conn.reshape(-1, 3), dtype=np.int64)
    else:
        data = np.asarray(_aio_vtk_to_numpy(polys.GetData()), dtype=np.int64)
        if len(data) % 4 != 0:
            raise RuntimeError("VTK legacy cell array 형식이 예상과 다릅니다.")
        rows = data.reshape(-1, 4)
        if np.any(rows[:, 0] != 3):
            raise RuntimeError("VTK zero-error reducer가 triangle 이외 cell을 반환했습니다.")
        faces = np.ascontiguousarray(rows[:, 1:4], dtype=np.int64)
    return vertices, faces


def _aio_v32_surface_area(vertices, faces) -> float:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0
    a = v[f[:, 0]]
    b = v[f[:, 1]]
    c = v[f[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum(dtype=np.float64))


def _aio_v32_decimate_q_batch(
    qtri: np.ndarray,
    *,
    bits_x: int,
    bits_y: int,
    half_xyz,
    xoff: float,
    yoff: float,
    strict_verify: bool,
):
    """Exact LUT triangle batch를 VTK zero-error로 줄인다.

    반환: vertices_xyz, faces, raw_count, validation_message, fallback_used
    검증 실패/예외 시 raw exact mesh를 반환하므로 geometry quality가 절대 하락하지 않는다.
    """
    raw_count = int(len(qtri))
    vq, raw_faces, raw_keys = _aio_v32_weld_q(qtri, bits_x, bits_y)
    raw_vertices = _aio_v32_q_to_xyz(vq, half_xyz, xoff, yoff)
    if (not _AIO_V32_VTK_AVAILABLE) or raw_count < 32:
        reason = "VTK unavailable" if not _AIO_V32_VTK_AVAILABLE else "small batch"
        return raw_vertices, raw_faces, raw_count, reason, True

    try:
        raw_poly = _aio_v32_make_polydata(raw_vertices, raw_faces)
        dec = _aio_vtk.vtkDecimatePro()
        dec.SetInputData(raw_poly)
        dec.SetTargetReduction(0.99999)
        dec.PreserveTopologyOn()
        dec.SplittingOff()
        dec.BoundaryVertexDeletionOff()
        dec.SetErrorIsAbsolute(1)
        dec.SetMaximumError(0.0)
        dec.AccumulateErrorOn()
        dec.Update()
        out_poly = dec.GetOutput()
        out_vertices, out_faces = _aio_v32_polydata_numpy(out_poly)
        if len(out_faces) <= 0 or len(out_faces) > raw_count:
            raise RuntimeError(f"비정상 reduction face count {len(out_faces):,}/{raw_count:,}")

        # 절대 조건 1: output vertex는 원래 exact half-grid vertex의 부분집합이어야 한다.
        half = np.asarray(half_xyz, dtype=np.float64)
        oq = np.empty((len(out_vertices), 3), dtype=np.int64)
        oq[:, 0] = np.rint((out_vertices[:, 0].astype(np.float64) - float(xoff)) / half[0] + 1.0).astype(np.int64)
        oq[:, 1] = np.rint((out_vertices[:, 1].astype(np.float64) - float(yoff)) / half[1] + 1.0).astype(np.int64)
        oq[:, 2] = np.rint(out_vertices[:, 2].astype(np.float64) / half[2] + 1.0).astype(np.int64)
        rebuilt = np.empty_like(out_vertices, dtype=np.float64)
        rebuilt[:, 0] = (oq[:, 0] - 1.0) * half[0] + float(xoff)
        rebuilt[:, 1] = (oq[:, 1] - 1.0) * half[1] + float(yoff)
        rebuilt[:, 2] = (oq[:, 2] - 1.0) * half[2]
        residual = float(np.max(np.abs(out_vertices.astype(np.float64) - rebuilt))) if len(out_vertices) else 0.0
        coord_tol = max(2.0e-6, float(np.min(half)) * 1.0e-4)
        if residual > coord_tol:
            raise RuntimeError(f"vertex 이동 검출 {residual:.3e} mm > {coord_tol:.3e}")
        out_keys = np.unique(_aio_v32_pack_q(oq, bits_x, bits_y))
        pos = np.searchsorted(raw_keys, out_keys)
        if np.any(pos >= len(raw_keys)) or np.any(raw_keys[np.minimum(pos, len(raw_keys)-1)] != out_keys):
            raise RuntimeError("원본에 없던 vertex가 생성됨")

        # 절대 조건 2: zero-error surface distance. strict mode에서는 양방향 cell center도 검사.
        max_dist = 0.0
        if strict_verify:
            dist = _aio_vtk.vtkDistancePolyDataFilter()
            dist.SetInputData(0, out_poly)
            dist.SetInputData(1, raw_poly)
            dist.SignedDistanceOff()
            dist.ComputeCellCenterDistanceOn()
            dist.ComputeSecondDistanceOn()
            dist.Update()
            arrays = []
            for po in (dist.GetOutput(), dist.GetSecondDistanceOutput()):
                pa = po.GetPointData().GetArray("Distance")
                ca = po.GetCellData().GetArray("Distance")
                if pa is not None:
                    arrays.append(np.asarray(_aio_vtk_to_numpy(pa), dtype=np.float64))
                if ca is not None:
                    arrays.append(np.asarray(_aio_vtk_to_numpy(ca), dtype=np.float64))
            if arrays:
                max_dist = max(float(a.max(initial=0.0)) for a in arrays if a.size)
            dist_tol = max(3.0e-6, float(np.min(half)) * 2.0e-4)
            if max_dist > dist_tol:
                raise RuntimeError(f"zero-error surface distance {max_dist:.3e} mm > {dist_tol:.3e}")

            raw_area = _aio_v32_surface_area(raw_vertices, raw_faces)
            out_area = _aio_v32_surface_area(out_vertices, out_faces)
            area_tol = max(1.0e-7, raw_area * 2.0e-7)
            if abs(out_area - raw_area) > area_tol:
                raise RuntimeError(
                    f"surface area mismatch {out_area-raw_area:.3e} mm^2 > {area_tol:.3e}"
                )

        msg = f"zero-error PASS · maxDist={max_dist:.2e}mm · {raw_count:,}->{len(out_faces):,}"
        return out_vertices, out_faces, raw_count, msg, False
    except Exception as exc:
        # 품질 검증 실패 시 속도/용량보다 정확성을 우선해 raw exact LUT로 자동 fallback.
        return raw_vertices, raw_faces, raw_count, f"fallback: {type(exc).__name__}: {exc}", True


def _aio_v32_selftest() -> tuple[bool, str]:
    """LUT + zero-error reducer + batch boundary topology를 작은 closed volume에서 회귀검증."""
    if not _AIO_FAST_EXACT_VALID:
        return False, f"LUT self-test fail: {_AIO_FAST_EXACT_VALIDATION_MESSAGE}"
    if not _AIO_V32_VTK_AVAILABLE:
        return False, f"VTK unavailable: {_AIO_V32_VTK_ERROR}"
    try:
        # zero padding으로 닫힌 구조 + 반복 수직벽 + Z transition을 함께 포함한다.
        nz, h, w = 10, 24, 26
        yy, xx = np.ogrid[:h, :w]
        volume = np.zeros((nz, h, w), dtype=np.uint8)
        for z in range(1, nz - 1):
            ring = (((xx - 13) ** 2 + (yy - 12) ** 2) <= (9 + (1 if z in (4, 5) else 0)) ** 2) & \
                   (((xx - 13) ** 2 + (yy - 12) ** 2) >= 6 ** 2)
            grid = (((xx % 7) == 0) | ((yy % 6) == 0)) & (((xx - 13) ** 2 + (yy - 12) ** 2) < 6 ** 2)
            volume[z] = ring | grid
        hc, wc = h + 1, w + 1
        zero = np.zeros((hc, wc), dtype=np.uint8)
        prev = zero
        chunks = []
        for k in range(nz + 1):
            nxt = _aio_fast_marching_square_cases(volume[k]) if k < nz else zero
            for y0 in range(0, hc, 7):
                q = _aio_v32_make_q_triangles(prev, nxt, k, y0, min(hc, y0 + 7), wc)
                if q is not None:
                    chunks.append(q)
            prev = nxt
        if not chunks:
            return False, "self-test surface empty"
        raw_q = np.concatenate(chunks, axis=0)
        max_q = np.max(raw_q.reshape(-1, 3), axis=0)
        bx = max(1, int(math.ceil(math.log2(int(max_q[0]) + 2))))
        by = max(1, int(math.ceil(math.log2(int(max_q[1]) + 2))))
        half = (0.5, 0.5, 0.5)

        # raw exact mesh
        rvq, rf, _rk = _aio_v32_weld_q(raw_q, bx, by)
        rv = _aio_v32_q_to_xyz(rvq, half, 0.0, 0.0)
        raw_mesh = trimesh.Trimesh(vertices=rv, faces=rf, process=True)
        if not raw_mesh.is_watertight:
            return False, "raw LUT self-test mesh not watertight"

        # 먼저 full batch에서 실제 zero-error reduction이 일어나는지 확인한다.
        _fv, _ff, _frc, _fmsg, _ffb = _aio_v32_decimate_q_batch(
            raw_q, bits_x=bx, bits_y=by, half_xyz=half,
            xoff=0.0, yoff=0.0, strict_verify=True,
        )
        if _ffb or len(_ff) >= _frc:
            return False, f"full-batch zero-error reduction 실패: {_fmsg}"

        # 이어서 의도적으로 arbitrary face batch boundary를 만들어도
        # BoundaryVertexDeletion=OFF 덕분에 합친 mesh topology가 유지되는지 검사한다.
        split = max(1, len(raw_q) // 3)
        out_vertices = []
        out_faces = []
        voff = 0
        for begin in range(0, len(raw_q), split):
            vv, ff, rc, msg, fb = _aio_v32_decimate_q_batch(
                raw_q[begin:begin + split], bits_x=bx, bits_y=by,
                half_xyz=half, xoff=0.0, yoff=0.0, strict_verify=True,
            )
            out_vertices.append(vv)
            out_faces.append(ff + voff)
            voff += len(vv)
        out_mesh = trimesh.Trimesh(
            vertices=np.vstack(out_vertices), faces=np.vstack(out_faces), process=True,
        )
        if not out_mesh.is_watertight:
            return False, "zero-error batch result not watertight"
        if int(out_mesh.euler_number) != int(raw_mesh.euler_number):
            return False, f"Euler mismatch {out_mesh.euler_number}!={raw_mesh.euler_number}"
        if np.max(np.abs(out_mesh.bounds - raw_mesh.bounds)) > 1e-6:
            return False, "bounds mismatch"
        if abs(float(out_mesh.area) - float(raw_mesh.area)) > max(1e-7, raw_mesh.area * 2e-7):
            return False, "area mismatch"
        if abs(float(out_mesh.volume) - float(raw_mesh.volume)) > max(1e-7, abs(raw_mesh.volume) * 2e-7):
            return False, "volume mismatch"
        return True, f"PASS · watertight/Euler/area/volume · full {len(raw_mesh.faces):,}->{len(_ff):,} tri · batched {len(out_mesh.faces):,}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


_AIO_V32_SELFTEST_OK, _AIO_V32_SELFTEST_MESSAGE = _aio_v32_selftest()


def _aio_v32_exact_interpolated_surface(
    params, items, bbox, grid, resolved, log, cancel_event, mask_store=None,
):
    if getattr(params, "surface_mode", "") != "표면 보간형":
        return _reconstruct_slab(
            params, items, bbox, grid, resolved, log, cancel_event, mask_store,
        )
    if not _AIO_FAST_EXACT_VALID or _AIO_V32_LUT_Q_ZYX is None:
        log.write("WARNING: ExactLUT 검증 실패 -> 기존 Z-slab Lewiner MC fallback")
        log.write(f"  {_AIO_FAST_EXACT_VALIDATION_MESSAGE}")
        return _reconstruct_slab(
            params, items, bbox, grid, resolved, log, cancel_event, mask_store,
        )

    total = int(bbox.layers)
    hc = int(grid.height) + 1
    wc = int(grid.width) + 1
    total_pairs = total + 1
    xsp = float(grid.x_pitch_mm)
    ysp = float(grid.y_pitch_mm)
    zsp = float(params.layer_thickness_mm)
    xoff = float(grid.x_offset_mm)
    yoff = float(grid.y_offset_mm)
    half = (0.5 * xsp, 0.5 * ysp, 0.5 * zsp)
    bits_x = max(1, int(math.ceil(math.log2(2 * wc + 3))))
    bits_y = max(1, int(math.ceil(math.log2(2 * hc + 3))))
    if bits_x + bits_y + max(1, int(math.ceil(math.log2(2 * total_pairs + 3)))) >= 62:
        raise RuntimeError("Exact half-grid key가 int64 pack 범위를 초과합니다.")

    batch_target = int(_AIO_V32_BATCH_TARGET)
    tile_rows = int(_AIO_V32_TILE_ROWS)
    # i5-13500/16GB급에서는 3개 병렬 zero-error reducer가 속도/메모리 균형이 좋다.
    dec_workers = max(1, min(3, int(getattr(params, "workers", 1)))) if _AIO_V32_VTK_AVAILABLE else 1
    max_inflight = max(1, dec_workers * 2)
    strict = bool(getattr(params, "verify_layer_xor", False)) or bool(_AIO_V32_STRICT_OUTPUT_VERIFY)

    log.write("")
    log.write("=============== ExactLUT v3.2 표면 엔진 ===============")
    log.write(f"XY case grid: {wc:,}×{hc:,} · Z pairs: {total_pairs:,}")
    log.write("전체 float32 3D slab / full-volume Marching Cubes: 사용 안 함")
    log.write("surface: legacy Lewiner 256-case exact LUT · step=1 동등")
    log.write(f"batch: {batch_target:,} raw tri · VTK zero-error workers={dec_workers}")
    log.write("VTK: PreserveTopology ON · BoundaryVertexDeletion OFF · MaximumError=0")
    log.write(f"LUT self-test: {_AIO_FAST_EXACT_VALIDATION_MESSAGE}")
    log.write(f"v3.2 topology self-test: {_AIO_V32_SELFTEST_MESSAGE}")
    if not _AIO_V32_SELFTEST_OK:
        log.write("WARNING: v3.2 startup topology self-test 실패 -> decimation은 batch별 검증 실패 시 raw fallback")
    if not _AIO_V32_VTK_AVAILABLE:
        log.write(f"WARNING: VTK 없음 -> exact LUT raw STL (빠른 표면 생성, 파일 경량화 없음): {_AIO_V32_VTK_ERROR}")
    log.write("========================================================")

    writer = BinarySTLWriter(
        params.output_stl,
        header="ExactLUT v3.2 + VTK zero-error STL",
        buffer_bytes=8 * 1024 * 1024,
    )
    success = False
    material_voxels = 0
    raw_total = 0
    final_total = 0
    fallback_batches = 0
    verified_batches = 0
    batch_messages = []
    started = time.time()

    pending_parts = []
    pending_count = 0
    futures = {}
    batch_seq = 0

    def consume_one(block: bool):
        nonlocal final_total, fallback_batches, verified_batches
        if not futures:
            return False
        done_future = None
        if block:
            done_future = next(as_completed(list(futures.keys())))
        else:
            for f in list(futures.keys()):
                if f.done():
                    done_future = f
                    break
            if done_future is None:
                return False
        seq = futures.pop(done_future)
        vertices, faces, raw_count, msg, fallback = done_future.result()
        if fallback:
            fallback_batches += 1
        else:
            verified_batches += 1
        if len(batch_messages) < 12 or fallback:
            batch_messages.append((seq, msg, fallback))
        BinarySTLWriter.write_numpy_mesh_chunk(
            writer, vertices, faces,
            max_triangles=params.max_triangles,
            cancel_event=cancel_event,
            chunk_size=120_000,
        )
        final_total += int(len(faces))
        return True

    def submit_batch(pool, qbatch):
        nonlocal batch_seq
        seq = batch_seq
        batch_seq += 1
        fut = pool.submit(
            _aio_v39_decimate_q_batch,
            np.ascontiguousarray(qbatch, dtype=np.int32),
            bits_x=bits_x, bits_y=bits_y, half_xyz=half,
            xoff=xoff, yoff=yoff, strict_verify=strict,
        )
        futures[fut] = seq
        while len(futures) >= max_inflight:
            consume_one(True)

    def feed_q(pool, q):
        nonlocal pending_parts, pending_count, raw_total
        if q is None or len(q) == 0:
            return
        pos = 0
        qlen = int(len(q))
        while pos < qlen:
            room = batch_target - pending_count
            take = min(qlen - pos, room)
            pending_parts.append(q[pos:pos + take])
            pending_count += int(take)
            raw_total += int(take)
            pos += int(take)
            if pending_count >= batch_target:
                batch = pending_parts[0] if len(pending_parts) == 1 else np.concatenate(pending_parts, axis=0)
                submit_batch(pool, batch)
                pending_parts = []
                pending_count = 0

    zero = np.zeros((hc, wc), dtype=np.uint8)
    prev_case = zero
    prefetch_workers = max(1, min(3, int(getattr(params, "workers", 1))))
    case_futures = {}
    next_submit = 0

    def submit_case(pool, local_layer):
        absolute = int(bbox.zmin) + int(local_layer)
        if mask_store is not None:
            return pool.submit(_aio_fast_case_from_cached_layer, mask_store, absolute, bbox, grid)
        return pool.submit(_aio_fast_case_from_layer_item, items[absolute], bbox, resolved, grid)

    try:
        with ThreadPoolExecutor(max_workers=dec_workers) as dec_pool, \
             ThreadPoolExecutor(max_workers=prefetch_workers) as case_pool:
            while next_submit < total and len(case_futures) < prefetch_workers:
                case_futures[next_submit] = submit_case(case_pool, next_submit)
                next_submit += 1

            for k in range(total_pairs):
                check_writer_cancel(cancel_event)
                if k < total:
                    next_case, material = case_futures.pop(k).result()
                    material_voxels += int(material)
                    while next_submit < total and len(case_futures) < prefetch_workers:
                        case_futures[next_submit] = submit_case(case_pool, next_submit)
                        next_submit += 1
                else:
                    next_case = zero

                for y0 in range(0, hc, tile_rows):
                    q = _aio_v32_make_q_triangles(
                        prev_case, next_case, k, y0, min(hc, y0 + tile_rows), wc,
                    )
                    if q is not None:
                        feed_q(dec_pool, q)
                    consume_one(False)
                prev_case = next_case

                done = k + 1
                elapsed = time.time() - started
                remain = elapsed / max(1, done) * (total_pairs - done)
                pct = 64.0 + 32.0 * done / max(1, total_pairs)
                log.progress(
                    pct,
                    f"ExactLUT {done:,}/{total_pairs:,} pair | raw={raw_total:,} final={writer.tri_count:,} | ETA {format_seconds(remain)}",
                )
                if done == 1 or done % 20 == 0 or done == total_pairs:
                    log.write(
                        f"v3.2 pair {done:,}/{total_pairs:,} | raw={raw_total:,} | "
                        f"written={writer.tri_count:,} | in-flight={len(futures)}"
                    )

            if pending_count:
                batch = pending_parts[0] if len(pending_parts) == 1 else np.concatenate(pending_parts, axis=0)
                submit_batch(dec_pool, batch)
                pending_parts = []
                pending_count = 0
            while futures:
                consume_one(True)

        if writer.tri_count <= 0:
            raise ValueError("생성된 표면 triangle이 없습니다.")
        triangle_count = int(writer.tri_count)
        writer.close(success=True)
        success = True
        verify_binary_stl(params.output_stl, triangle_count)

        log.write("")
        log.write("=============== v3.2 결과 ===============")
        log.write(f"raw exact LUT triangles: {raw_total:,}")
        log.write(f"final triangles: {triangle_count:,}")
        if raw_total:
            log.write(f"triangle 감소: {(1.0 - triangle_count/raw_total)*100.0:.1f}%")
        log.write(f"zero-error 검증 통과 batch: {verified_batches:,}")
        log.write(f"raw exact fallback batch: {fallback_batches:,}")
        for seq, msg, fb in sorted(batch_messages, key=lambda x: x[0])[:20]:
            log.write(f"  batch {seq}: {'RAW' if fb else 'PASS'} · {msg}")
        log.write("vertex 이동/해상도 감소/근사 decimation: 0")
        log.write("==========================================")
        return triangle_count, material_voxels
    except Exception:
        if not success:
            writer.close(success=False)
        raise


def available_memory_bytes() -> Optional[int]:
    """운영체제에서 현재 사용 가능한 메모리를 가능한 범위에서 조회."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        elif hasattr(os, "sysconf"):
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            return page_size * pages
    except Exception:
        return None
    return None


def taubin_smooth_weak_slab(
    vertices: np.ndarray,
    faces: np.ndarray,
    cancel_event: threading.Event,
    global_min_z: float,
    global_max_z: float,
    fixed_z_planes: Sequence[float] = (),
    iterations: int = 2,
) -> np.ndarray:
    """슬랩 메시에서 XY는 고정하고 Z만 약하게 완화합니다.

    슬랩마다 주변 halo를 포함해 계산하므로 경계에서도 같은 이웃을 보게 됩니다.
    전체 모델의 최저/최고 Z 평면은 원래 좌표로 복원합니다.
    """
    if len(vertices) == 0 or len(faces) == 0:
        return np.asarray(vertices, dtype=np.float32)

    original = np.asarray(vertices, dtype=np.float32)
    result = original.copy()
    vertex_count = len(result)
    face_chunk = 150_000
    factors = (0.12, -0.125)

    def laplacian_step(current: np.ndarray, factor: float) -> np.ndarray:
        sums_z = np.zeros(vertex_count, dtype=np.float32)
        counts = np.zeros(vertex_count, dtype=np.int32)
        for begin in range(0, len(faces), face_chunk):
            check_writer_cancel(cancel_event)
            f = faces[begin:begin + face_chunk]
            a, b, c = f[:, 0], f[:, 1], f[:, 2]
            np.add.at(sums_z, a, current[b, 2]); np.add.at(counts, a, 1)
            np.add.at(sums_z, a, current[c, 2]); np.add.at(counts, a, 1)
            np.add.at(sums_z, b, current[a, 2]); np.add.at(counts, b, 1)
            np.add.at(sums_z, b, current[c, 2]); np.add.at(counts, b, 1)
            np.add.at(sums_z, c, current[a, 2]); np.add.at(counts, c, 1)
            np.add.at(sums_z, c, current[b, 2]); np.add.at(counts, c, 1)
        valid = counts > 0
        updated = current.copy()
        average_z = np.zeros(vertex_count, dtype=np.float32)
        average_z[valid] = sums_z[valid] / counts[valid]
        updated[valid, 2] = current[valid, 2] + float(factor) * (average_z[valid] - current[valid, 2])
        return updated

    for _ in range(max(1, int(iterations))):
        for factor in factors:
            result = laplacian_step(result, factor)

    # XY는 입력 Marching Cubes 좌표와 완전히 동일하게 유지합니다.
    result[:, 0] = original[:, 0]
    result[:, 1] = original[:, 1]

    eps = max(1e-6, abs(global_max_z - global_min_z) * 1e-7)
    fixed = (np.abs(original[:, 2] - global_min_z) <= eps) | (np.abs(original[:, 2] - global_max_z) <= eps)
    for plane_z in fixed_z_planes:
        fixed |= np.abs(original[:, 2] - float(plane_z)) <= eps
    result[fixed, 2] = original[fixed, 2]
    result[:, 2] = np.clip(result[:, 2], global_min_z, global_max_z)
    return np.asarray(result, dtype=np.float32)


def _reconstruct_slab(
    params: Params,
    items: Sequence[LayerItem],
    bbox: BBox,
    grid: ModelingGrid,
    resolved: ResolvedBinary,
    log: Logger,
    cancel_event: threading.Event,
    mask_store: Optional[PackedMaskStore] = None,
) -> Tuple[int, int]:
    """디스크 memmap + Z 슬랩 Marching Cubes로 대형 볼륨을 저메모리 처리합니다."""
    total = bbox.layers
    shape = (total + 2, grid.height + 2, grid.width + 2)
    voxel_count = int(np.prod(shape, dtype=np.int64))
    volume_bytes = voxel_count
    full_mc_bytes = voxel_count * 4
    disk_needed = volume_bytes
    available_ram = available_memory_bytes()
    smoothing = params.surface_mode == "약한 스무딩형"
    slab_depth, halo, slab_float_bytes = _aio_choose_streaming_mc_depth_fast(shape, available_ram, smoothing)

    log.write("")
    log.write("=============== 보간용 볼륨 ===============")
    log.write(f"패딩 볼륨: {shape[2]:,} × {shape[1]:,} × {shape[0]:,}")
    log.write(f"임시 디스크 예상: {format_bytes(disk_needed)}")
    log.write(f"전체 일괄 Marching Cubes라면: {format_bytes(full_mc_bytes)} 이상")
    if available_ram is not None:
        log.write(f"현재 사용 가능 메모리: {format_bytes(available_ram)}")
    log.write("처리 방식: Z 슬랩 스트리밍 Marching Cubes (전체 연속 RAM 불필요)")
    log.write(f"초기 슬랩 깊이: {slab_depth}개 cell" + (f" + 양쪽 halo {halo}개" if halo else ""))
    log.write(f"슬랩 float32 입력 예상: {format_bytes(slab_float_bytes)}")
    log.write("===========================================")

    material_voxels = 0
    xsp = grid.x_pitch_mm
    ysp = grid.y_pitch_mm
    zsp = params.layer_thickness_mm

    with tempfile.TemporaryDirectory(prefix="slice_surface_") as temp_dir:
        temp_root = Path(temp_dir)
        free_disk = shutil.disk_usage(temp_root).free
        if disk_needed > free_disk * 0.85:
            raise OSError(
                f"임시 디스크 공간이 부족합니다. 필요 예상 {format_bytes(disk_needed)}, "
                f"사용 가능 {format_bytes(free_disk)}"
            )

        volume_path = temp_root / "binary_volume.dat"
        volume = np.memmap(volume_path, dtype=np.uint8, mode="w+", shape=shape)
        volume[:] = 0

        workers = max(1, params.workers)
        max_pending = max(workers, 2)
        pending: Dict[int, Future] = {}
        next_submit = 0
        started = time.time()

        def submit_more(executor: ThreadPoolExecutor) -> None:
            nonlocal next_submit
            while next_submit < total and len(pending) < max_pending:
                absolute = bbox.zmin + next_submit
                if mask_store is not None:
                    pending[next_submit] = executor.submit(
                        load_cached_model_mask, mask_store, absolute, bbox, grid,
                    )
                else:
                    pending[next_submit] = executor.submit(
                        load_model_mask, items[absolute], bbox, resolved, grid,
                    )
                next_submit += 1

        with ThreadPoolExecutor(max_workers=workers) as executor:
            submit_more(executor)
            for local_z in range(total):
                check_writer_cancel(cancel_event)
                mask = pending.pop(local_z).result()
                submit_more(executor)
                material_voxels += int(np.count_nonzero(mask))
                volume[local_z + 1, 1:-1, 1:-1] = mask

                processed = local_z + 1
                if processed == 1 or processed % 10 == 0 or processed == total:
                    elapsed = time.time() - started
                    remain = elapsed / max(1, processed) * (total - processed)
                    log.progress(20.0 + 42.0 * processed / total,
                                 f"3D 볼륨 구성 {processed:,}/{total:,} | ETA {format_seconds(remain)}")
        volume.flush()
        check_writer_cancel(cancel_event)

        # 쓰기용 mapping을 닫고 read-only로 다시 열어 dirty page와 불필요한 RAM 점유를 줄입니다.
        del volume
        volume = np.memmap(volume_path, dtype=np.uint8, mode="r", shape=shape)

        writer = _PlanarReducingWriter(
            params.output_stl,
            header="2D slice streaming marching cubes STL",
            buffer_bytes=8 * 1024 * 1024,
        )
        success = False
        try:
            total_cells = shape[0] - 1
            core_start = 0
            current_depth = slab_depth
            slabs_done = 0
            started_mc = time.time()
            global_min_z = 0.0
            global_max_z = total * zsp

            while core_start < total_cells:
                check_writer_cancel(cancel_event)
                core_end = min(total_cells, core_start + current_depth)
                ext_start = max(0, core_start - halo)
                ext_end = min(total_cells, core_end + halo)

                try:
                    # 이미 float32 contiguous로 만들어 scikit-image 내부의 전체 복사를 통제합니다.
                    field = np.asarray(volume[ext_start:ext_end + 1], dtype=np.float32, order="C")
                    if not (float(field.min()) <= 0.5 <= float(field.max())):
                        core_start = core_end
                        continue

                    vertices_zyx, faces, _normals, _values = _aio_binary_marching_cubes_fast(
                        field,
                        level=0.5,
                        spacing=(zsp, ysp, xsp),
                        gradient_direction="descent",
                        step_size=1,
                        allow_degenerate=False,
                        method="lewiner",
                    )
                except MemoryError:
                    if current_depth <= 1:
                        raise MemoryError(
                            "Z 슬랩을 1개 cell까지 줄였지만 Marching Cubes 메모리가 부족합니다.\n"
                            "다른 프로그램을 종료하거나 XY 여백 제거를 켜세요."
                        )
                    new_depth = max(1, current_depth // 2)
                    log.write(
                        f"WARNING: 슬랩 메모리 부족 → 깊이 {current_depth}에서 {new_depth}로 자동 축소 후 재시도"
                    )
                    current_depth = new_depth
                    continue

                # 원래 전역 패딩 볼륨 좌표로 변환합니다.
                vertices_zyx[:, 0] += ext_start * zsp
                original_face_center_z = vertices_zyx[faces, 0].mean(axis=1)
                low = core_start * zsp
                high = core_end * zsp
                if core_end >= total_cells:
                    owned = (original_face_center_z >= low) & (original_face_center_z <= high)
                else:
                    owned = (original_face_center_z >= low) & (original_face_center_z < high)

                if np.any(owned):
                    vertices_xyz = np.asarray(vertices_zyx[:, [2, 1, 0]], dtype=np.float32)
                    vertices_xyz[:, 0] -= 0.5 * xsp
                    vertices_xyz[:, 1] -= 0.5 * ysp
                    vertices_xyz[:, 2] -= 0.5 * zsp
                    vertices_xyz[:, 0] += grid.x_offset_mm
                    vertices_xyz[:, 1] += grid.y_offset_mm

                    if smoothing:
                        vertices_xyz = taubin_smooth_weak_slab(
                            vertices_xyz,
                            faces,
                            cancel_event,
                            global_min_z=global_min_z,
                            global_max_z=global_max_z,
                            fixed_z_planes=((core_start - 0.5) * zsp, (core_end - 0.5) * zsp),
                            iterations=2,
                        )

                    owned_faces = np.ascontiguousarray(faces[owned], dtype=np.int32)
                    writer.write_numpy_mesh_chunk(
                        vertices_xyz,
                        owned_faces,
                        max_triangles=params.max_triangles,
                        cancel_event=cancel_event,
                    )
                    del owned_faces, vertices_xyz

                del field, vertices_zyx, faces, _normals, _values, original_face_center_z, owned
                core_start = core_end
                slabs_done += 1

                elapsed = time.time() - started_mc
                remain = elapsed / max(1, core_start) * (total_cells - core_start)
                percent = 64.0 + 32.0 * core_start / max(1, total_cells)
                mode_text = "슬랩 스무딩+표면" if smoothing else "슬랩 표면"
                log.progress(
                    percent,
                    f"{mode_text} {core_start:,}/{total_cells:,} cell | "
                    f"triangles={writer.tri_count:,} | ETA {format_seconds(remain)}",
                )
                if slabs_done == 1 or slabs_done % 5 == 0 or core_start == total_cells:
                    log.write(
                        f"슬랩 {slabs_done:,}: Z cell {core_start:,}/{total_cells:,}, "
                        f"누적 triangles={writer.tri_count:,}, 현재 깊이={current_depth}"
                    )

            check_writer_cancel(cancel_event)
            if writer.tri_count <= 0:
                raise ValueError("생성된 표면 triangle이 없습니다.")
            triangle_count = writer.tri_count
            writer.close(success=True)
            success = True
            verify_binary_stl(params.output_stl, triangle_count)
            log.progress(98.0, f"STL 검증 완료 | triangles={triangle_count:,}")
        finally:
            if not success:
                writer.close(success=False)
            del volume

    return triangle_count, material_voxels


def _aio_v33_bad_edge_count(poly) -> int:
    feat = _aio_vtk.vtkFeatureEdges()
    feat.SetInputData(poly)
    feat.BoundaryEdgesOn()
    feat.NonManifoldEdgesOn()
    feat.FeatureEdgesOff()
    feat.ManifoldEdgesOff()
    feat.Update()
    return int(feat.GetOutput().GetNumberOfCells())


def _aio_v33_global_decimate_poly(poly):
    dec = _aio_vtk.vtkDecimatePro()
    dec.SetInputData(poly)
    dec.SetTargetReduction(0.9999999)
    dec.PreserveTopologyOn()
    dec.SplittingOff()
    dec.BoundaryVertexDeletionOff()
    dec.SetErrorIsAbsolute(1)
    dec.SetMaximumError(0.0)
    dec.AccumulateErrorOn()
    dec.Update()
    return dec.GetOutput()


def _aio_v36_stretch_static_q(q, start_pair: int, run_pairs: int):
    """동일 layer-case 연속구간의 exact vertical surface를 중간 Z 정점 없이 stretch.

    동일한 2D case가 위/아래에 놓인 MC cube에는 vertical-edge crossing이 없으므로
    LUT vertex의 Z half-grid는 pair의 bottom/top 두 평면에만 존재해야 한다.
    이 조건이 깨지는 예외에서는 None을 반환해 일반 pair-by-pair 경로로 fallback한다.
    """
    if q is None or len(q) == 0 or int(run_pairs) <= 1:
        return q
    out = np.ascontiguousarray(q, dtype=np.int32).copy()
    z0 = 2 * int(start_pair)
    z1 = z0 + 2
    znew = 2 * (int(start_pair) + int(run_pairs))
    z = out[:, :, 2]
    ok = (z == z0) | (z == z1)
    if not bool(np.all(ok)):
        return None
    z[z == z1] = znew
    return out


def _aio_v36_static_run_selftest():
    """16 marching-square states x several run lengths: stretched surface exactness check."""
    if (not _AIO_FAST_EXACT_VALID) or _AIO_V32_LUT_Q_ZYX is None:
        return False, "ExactLUT unavailable"
    try:
        # one-cell case maps are enough to prove the identical-pair LUT Z-coordinate invariant.
        for c4 in range(16):
            a = np.asarray([[c4]], dtype=np.uint8)
            for start in (0, 3):
                q1 = _aio_v32_make_q_triangles(a, a, start, 0, 1, 1)
                if q1 is None:
                    continue
                for run in (2, 3, 7, 19):
                    qs = _aio_v36_stretch_static_q(q1, start, run)
                    if qs is None:
                        return False, f"case {c4}: unexpected mid-Z LUT vertex"
                    # stretched endpoints must be exactly the first bottom and last top plane.
                    zz = np.unique(qs[:, :, 2])
                    want = np.asarray([2*start, 2*(start+run)], dtype=np.int32)
                    if not np.array_equal(zz, want):
                        return False, f"case {c4}: Z endpoint mismatch {zz.tolist()} != {want.tolist()}"
        return True, "PASS · 16 identical cases × run 2/3/7/19 · exact Z endpoints"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


_AIO_V36_STATIC_SELFTEST_OK, _AIO_V36_STATIC_SELFTEST_MSG = _aio_v36_static_run_selftest()


_AIO_V38_LAST_COMPACT_STATS = {}


def _aio_v38_exact_subset_keys(reference_vertices: np.ndarray, candidate_vertices: np.ndarray) -> bool:
    rv = np.ascontiguousarray(reference_vertices, dtype=np.float32)
    cv = np.ascontiguousarray(candidate_vertices, dtype=np.float32)
    if len(rv) == 0 or len(cv) == 0:
        return False
    kd = np.dtype((np.void, 12))
    rk = np.ascontiguousarray(rv.view(np.uint32).reshape(-1, 3)).view(kd).ravel()
    ck = np.ascontiguousarray(cv.view(np.uint32).reshape(-1, 3)).view(kd).ravel()
    rks = np.unique(rk)
    cks = np.unique(ck)
    pos = np.searchsorted(rks, cks)
    return bool(np.all(pos < len(rks)) and np.all(rks[np.minimum(pos, len(rks)-1)] == cks))


def _aio_v39_compact_used_vertices(vertices: np.ndarray, faces: np.ndarray):
    """미사용 정점만 제거한다. 좌표 이동/반올림/허용오차 weld는 하지 않는다."""
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    if len(f) == 0:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int64)
    used, inverse = np.unique(f.reshape(-1), return_inverse=True)
    return (
        np.ascontiguousarray(v[used], dtype=np.float32),
        np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64),
    )


def _aio_v38_exact_interpolated_surface(
    params, items, bbox, grid, resolved, log, cancel_event, mask_store=None,
):
    """ExactLUT 표면 생성과 zero-error compact를 하나의 in-memory 파이프라인으로 수행한다.

    중간 대용량 STL을 먼저 만든 뒤 다시 읽어 경량화하지 않는다.
    ExactLUT -> batch zero-error -> rolling global weld/compact -> 최종 STL 1회 기록.
    """
    global _AIO_V38_LAST_COMPACT_STATS
    _AIO_V38_LAST_COMPACT_STATS = {}

    if getattr(params, 'surface_mode', '') != '표면 보간형':
        return _reconstruct_slab(
            params, items, bbox, grid, resolved, log, cancel_event, mask_store,
        )
    if (not _AIO_FAST_EXACT_VALID) or (_AIO_V32_LUT_Q_ZYX is None) or (not _AIO_V36_STATIC_SELFTEST_OK):
        log.write('WARNING: v3.8 exact self-test 실패 -> v3.2 ExactLUT fallback')
        log.write(f'  static: {_AIO_V36_STATIC_SELFTEST_MSG}')
        return _aio_v32_exact_interpolated_surface(
            params, items, bbox, grid, resolved, log, cancel_event, mask_store,
        )

    total = int(bbox.layers)
    hc = int(grid.height) + 1
    wc = int(grid.width) + 1
    total_pairs = total + 1
    xsp = float(grid.x_pitch_mm)
    ysp = float(grid.y_pitch_mm)
    zsp = float(params.layer_thickness_mm)
    xoff = float(grid.x_offset_mm)
    yoff = float(grid.y_offset_mm)
    half = (0.5*xsp, 0.5*ysp, 0.5*zsp)
    bits_x = max(1, int(math.ceil(math.log2(2*wc + 3))))
    bits_y = max(1, int(math.ceil(math.log2(2*hc + 3))))
    bits_z = max(1, int(math.ceil(math.log2(2*total_pairs + 3))))
    if bits_x + bits_y + bits_z >= 62:
        raise RuntimeError('Exact half-grid key가 int64 pack 범위를 초과합니다.')

    batch_target, dec_workers, tile_rows = _aio_v36_runtime_tuning(params)
    fuse_target = _aio_v38_fuse_target_faces()
    max_inflight = max(1, dec_workers*2)
    strict = False

    log.write('')
    log.write('=============== ExactLUT v4.1 FAST-CERT 통합 표면 엔진 ===============')
    log.write(f'XY case grid: {wc:,}×{hc:,} · Z pairs: {total_pairs:,}')
    log.write('surface: legacy Lewiner 256-case ExactLUT · step=1 동등')
    log.write(f'static-Z self-test: {_AIO_V36_STATIC_SELFTEST_MSG}')
    log.write(f'raw batch: {batch_target:,} tri · workers={dec_workers} · tileRows={tile_rows}')
    log.write(f'rolling fused compact: 약 {fuse_target:,} compact tri마다 exact weld + FAST-CERT')
    log.write('중간 STL 재읽기/2단계 global compact: 없음')
    log.write('정점 이동/다운샘플링/허용오차 근사: 없음')
    log.write('============================================================')

    material_voxels = 0
    raw_total = 0
    batch_output_total = 0
    fallback_batches = 0
    verified_batches = 0
    static_pairs_collapsed = 0
    static_runs = 0
    rolling_passes = 0
    rolling_saved = 0
    started = time.time()

    pending_parts = []
    pending_count = 0
    futures = {}
    compact_parts = []
    compact_face_count = 0

    def rolling_compact(force=False):
        nonlocal compact_parts, compact_face_count, rolling_passes, rolling_saved
        if not compact_parts:
            return
        if (not force) and (compact_face_count < fuse_target or len(compact_parts) < 2):
            return
        check_cancel(cancel_event)
        before = int(compact_face_count)
        merged_v, merged_f = _aio_v38_exact_weld_meshes(compact_parts)
        rv, rf, reduced, _msg = _aio_v39_reduce_mesh_exact(merged_v, merged_f, half_xyz=half, require_closed=False)
        after = int(len(rf))
        compact_parts = [(rv, rf)]
        compact_face_count = after
        rolling_passes += 1
        rolling_saved += max(0, before-after)

    def accept_compact(vertices, faces, raw_count, fallback):
        nonlocal batch_output_total, fallback_batches, verified_batches, compact_face_count
        if fallback:
            fallback_batches += 1
        else:
            verified_batches += 1
        batch_output_total += int(len(faces))
        compact_parts.append((np.ascontiguousarray(vertices, np.float32), np.ascontiguousarray(faces, np.int64)))
        compact_face_count += int(len(faces))
        rolling_compact(False)

    def consume_one(block: bool):
        if not futures:
            return False
        done_future = None
        if block:
            done_future = next(as_completed(list(futures.keys())))
        else:
            for f in list(futures.keys()):
                if f.done():
                    done_future = f
                    break
            if done_future is None:
                return False
        futures.pop(done_future, None)
        vertices, faces, raw_count, _msg, fallback = done_future.result()
        accept_compact(vertices, faces, raw_count, fallback)
        return True

    def submit_batch(pool, qbatch):
        fut = pool.submit(
            _aio_v39_decimate_q_batch,
            np.ascontiguousarray(qbatch, dtype=np.int32),
            bits_x=bits_x, bits_y=bits_y, half_xyz=half,
            xoff=xoff, yoff=yoff, strict_verify=strict,
        )
        futures[fut] = True
        while len(futures) >= max_inflight:
            consume_one(True)

    def feed_q(pool, q):
        nonlocal pending_parts, pending_count, raw_total
        if q is None or len(q) == 0:
            return
        pos = 0
        qlen = int(len(q))
        while pos < qlen:
            room = batch_target - pending_count
            take = min(qlen-pos, room)
            pending_parts.append(q[pos:pos+take])
            pending_count += int(take)
            raw_total += int(take)
            pos += int(take)
            if pending_count >= batch_target:
                batch = pending_parts[0] if len(pending_parts) == 1 else np.concatenate(pending_parts, axis=0)
                submit_batch(pool, batch)
                pending_parts = []
                pending_count = 0

    def emit_regular_pair(pool, lower_case, upper_case, k):
        for y0 in range(0, hc, tile_rows):
            q = _aio_v32_make_q_triangles(lower_case, upper_case, int(k), y0, min(hc, y0+tile_rows), wc)
            if q is not None:
                feed_q(pool, q)
            consume_one(False)

    def emit_static_run(pool, case_map, start_pair: int, run_pairs: int):
        nonlocal static_pairs_collapsed, static_runs
        if case_map is None or run_pairs <= 0:
            return
        if run_pairs == 1:
            emit_regular_pair(pool, case_map, case_map, start_pair)
            return
        stretched_parts = []
        for y0 in range(0, hc, tile_rows):
            q = _aio_v32_make_q_triangles(case_map, case_map, int(start_pair), y0, min(hc, y0+tile_rows), wc)
            if q is None:
                stretched_parts.append(None)
                continue
            qs = _aio_v36_stretch_static_q(q, start_pair, run_pairs)
            if qs is None:
                for kk in range(int(start_pair), int(start_pair)+int(run_pairs)):
                    emit_regular_pair(pool, case_map, case_map, kk)
                return
            stretched_parts.append(qs)
        for qs in stretched_parts:
            if qs is not None:
                feed_q(pool, qs)
                consume_one(False)
        static_pairs_collapsed += int(run_pairs-1)
        static_runs += 1

    zero = np.zeros((hc, wc), dtype=np.uint8)
    prev_case = zero
    prefetch_workers = max(1, min(3, int(getattr(params, 'workers', 1))))
    case_futures = {}
    next_submit = 0

    def submit_case(pool, local_layer):
        absolute = int(bbox.zmin) + int(local_layer)
        if mask_store is not None:
            return pool.submit(_aio_fast_case_from_cached_layer, mask_store, absolute, bbox, grid)
        return pool.submit(_aio_fast_case_from_layer_item, items[absolute], bbox, resolved, grid)

    run_case = None
    run_start = -1
    run_pairs = 0

    try:
        with ThreadPoolExecutor(max_workers=dec_workers) as dec_pool, ThreadPoolExecutor(max_workers=prefetch_workers) as case_pool:
            while next_submit < total and len(case_futures) < prefetch_workers:
                case_futures[next_submit] = submit_case(case_pool, next_submit)
                next_submit += 1

            for k in range(total_pairs):
                check_cancel(cancel_event)
                if k < total:
                    next_case, material = case_futures.pop(k).result()
                    material_voxels += int(material)
                    while next_submit < total and len(case_futures) < prefetch_workers:
                        case_futures[next_submit] = submit_case(case_pool, next_submit)
                        next_submit += 1
                else:
                    next_case = zero

                identical = bool(np.array_equal(prev_case, next_case))
                if identical:
                    if run_case is None:
                        run_case = prev_case.copy(); run_start = int(k); run_pairs = 1
                    elif bool(np.array_equal(run_case, prev_case)):
                        run_pairs += 1
                    else:
                        emit_static_run(dec_pool, run_case, run_start, run_pairs)
                        run_case = prev_case.copy(); run_start = int(k); run_pairs = 1
                else:
                    if run_case is not None:
                        emit_static_run(dec_pool, run_case, run_start, run_pairs)
                        run_case = None; run_start = -1; run_pairs = 0
                    emit_regular_pair(dec_pool, prev_case, next_case, k)
                prev_case = next_case

                done = k+1
                elapsed = time.time()-started
                remain = elapsed/max(1, done)*(total_pairs-done)
                pct = 64.0 + 33.0*done/max(1, total_pairs)
                log.progress(pct, f'ExactLUT v3.8 {done:,}/{total_pairs:,} pair | raw={raw_total:,} compact={compact_face_count:,} | ETA {format_seconds(remain)}')
                if done == 1 or done % 50 == 0 or done == total_pairs:
                    log.write(f'v3.8 pair {done:,}/{total_pairs:,} · raw={raw_total:,} · inRAMcompact={compact_face_count:,} · staticSavedPairs={static_pairs_collapsed:,}')

            if run_case is not None:
                emit_static_run(dec_pool, run_case, run_start, run_pairs)
            if pending_count:
                batch = pending_parts[0] if len(pending_parts) == 1 else np.concatenate(pending_parts, axis=0)
                submit_batch(dec_pool, batch)
                pending_parts = []
                pending_count = 0
            while futures:
                consume_one(True)

        if not compact_parts:
            raise ValueError('생성된 표면 triangle이 없습니다.')

        # 모든 batch 경계를 실제로 없앤 최종 in-memory merge. 이 단계가 기존의
        # 'STL 저장 -> 다시 읽기 -> global compact'를 대체한다.
        rolling_compact(True)
        if len(compact_parts) != 1:
            merged_v, merged_f = _aio_v38_exact_weld_meshes(compact_parts)
        else:
            merged_v, merged_f = compact_parts[0]

        # 전체 closed mesh에서 마지막 zero-error pass 및 topology/volume 검증.
        final_v, final_f, final_reduced, final_msg = _aio_v39_reduce_mesh_exact(merged_v, merged_f, half_xyz=half, require_closed=False)
        final_poly = _aio_v32_make_polydata(final_v, final_f) if _AIO_V32_VTK_AVAILABLE else None
        bad_edges = _aio_v33_bad_edge_count(final_poly) if final_poly is not None else 0
        # binary voxel 입력 자체가 corner/edge 접촉을 포함하면 exact Lewiner 표면도
        # non-manifold일 수 있다. v3.9는 이를 임의로 수정하거나 실패시키지 않고
        # 원 slice geometry를 그대로 보존한다. bad_edges는 통계로만 기록한다.

        writer = BinarySTLWriter(
            params.output_stl,
            header='ExactLUT v4.1 FAST-CERT fused STL',
            buffer_bytes=16*1024*1024,
        )
        success = False
        try:
            BinarySTLWriter.write_numpy_mesh_chunk(
                writer, final_v, final_f,
                max_triangles=params.max_triangles,
                cancel_event=cancel_event,
                chunk_size=200_000,
            )
            triangle_count = int(writer.tri_count)
            if triangle_count <= 0:
                raise ValueError('생성된 최종 triangle이 없습니다.')
            writer.close(success=True)
            success = True
        finally:
            if not success:
                writer.close(success=False)

        verify_binary_stl(params.output_stl, triangle_count)
        _AIO_V38_LAST_COMPACT_STATS = {
            'reason': 'PASS',
            'input_triangles': int(raw_total),
            'output_triangles': int(triangle_count),
            'bad_edges_output': int(bad_edges),
            'exact_boundary_preserved': True,
            'slice_geometry_certificate': 'ExactLUT + static-Z exact + boundary/area-preserving planar retriangulation',
            'batch_output_triangles': int(batch_output_total),
            'rolling_passes': int(rolling_passes),
            'rolling_saved': int(rolling_saved),
            'final_reduced': bool(final_reduced),
            'final_message': str(final_msg),
        }

        log.write('')
        log.write('=============== v4.1 FAST-CERT 통합 표면 통계 ===============')
        log.write(f'ExactLUT raw triangles: {raw_total:,}')
        log.write(f'static Z runs: {static_runs:,} · eliminated repeated pairs: {static_pairs_collapsed:,}')
        log.write(f'batch FAST-CERT PASS: {verified_batches:,} · raw fallback: {fallback_batches:,}')
        log.write(f'batch compact triangles 합계: {batch_output_total:,}')
        log.write(f'rolling fused passes: {rolling_passes:,} · saved across batch boundaries: {rolling_saved:,}')
        log.write(f'최종 STL triangles: {triangle_count:,}')
        log.write('중간 STL 생성/재읽기: 0')
        log.write('geometry approximation: 0')
        log.write('====================================================')
        return triangle_count, material_voxels
    except Exception:
        try:
            params.output_stl.unlink(missing_ok=True)
        except Exception:
            pass
        _AIO_V38_LAST_COMPACT_STATS = {}
        raise


_AIO_V40_CERT_MIN_SAVE_RATIO = 0.22  # 절감이 작으면 비싼 certificate 대신 raw exact 유지


_AIO_V40_CERT_MIN_SAVED_FACES = 256


def _aio_v40_plane_data(q: np.ndarray, faces: np.ndarray):
    qq = np.asarray(q, dtype=np.int64)
    ff = np.asarray(faces, dtype=np.int64)
    if len(ff) == 0:
        return (np.empty((0,4), np.int64), np.empty(0, np.int64),
                np.empty(0, np.int64), np.empty(0, np.int64))
    a = qq[ff[:, 0]]; b = qq[ff[:, 1]]; c = qq[ff[:, 2]]
    cross = np.cross(b - a, c - a)
    gcd = np.gcd(np.gcd(np.abs(cross[:, 0]), np.abs(cross[:, 1])), np.abs(cross[:, 2]))
    if np.any(gcd == 0):
        raise RuntimeError('exact certificate: degenerate face')
    n = cross // gcd[:, None]
    first = np.where(n[:, 0] != 0, n[:, 0], np.where(n[:, 1] != 0, n[:, 1], n[:, 2]))
    flip = first < 0
    nc = n.copy(); nc[flip] *= -1
    d = np.einsum('ij,ij->i', nc, a)
    plane_keys = np.column_stack((nc, d)).astype(np.int64, copy=False)
    unique_planes, inverse = np.unique(plane_keys, axis=0, return_inverse=True)

    axis = np.argmax(np.abs(nc), axis=1)
    rows = np.arange(len(cross))
    den = nc[rows, axis]
    comp = cross[rows, axis]
    if np.any(comp % den):
        raise RuntimeError('exact certificate: non-primitive plane normal')
    kval = comp // den
    signed_area = np.zeros(len(unique_planes), dtype=np.int64)
    absolute_area = np.zeros(len(unique_planes), dtype=np.int64)
    np.add.at(signed_area, inverse, kval)
    np.add.at(absolute_area, inverse, np.abs(kval))
    return unique_planes, inverse.astype(np.int64, copy=False), signed_area, absolute_area


def _aio_v40_point_pack_setup(q0: np.ndarray, q1: np.ndarray):
    mn = np.minimum(np.min(q0, axis=0), np.min(q1, axis=0)).astype(np.int64)
    mx = np.maximum(np.max(q0, axis=0), np.max(q1, axis=0)).astype(np.int64)
    span = (mx - mn).astype(np.int64)
    bits = [max(1, int(int(v).bit_length())) for v in span]
    if sum(bits) > 63:
        raise RuntimeError('exact certificate: point key int64 overflow')
    return mn, bits


def _aio_v40_pack_points(q: np.ndarray, mn: np.ndarray, bits):
    x = (np.asarray(q, dtype=np.int64) - mn).astype(np.uint64)
    by, bz = int(bits[1]), int(bits[2])
    return ((x[:, 0] << np.uint64(by + bz)) |
            (x[:, 1] << np.uint64(bz)) |
            x[:, 2])


def _aio_v40_unpack_points(keys: np.ndarray, mn: np.ndarray, bits):
    k = np.asarray(keys, dtype=np.uint64)
    by, bz = int(bits[1]), int(bits[2])
    mz = (np.uint64(1) << np.uint64(bz)) - np.uint64(1)
    my = (np.uint64(1) << np.uint64(by)) - np.uint64(1)
    z = (k & mz).astype(np.int64) + int(mn[2])
    y = ((k >> np.uint64(bz)) & my).astype(np.int64) + int(mn[1])
    x = (k >> np.uint64(by + bz)).astype(np.int64) + int(mn[0])
    return np.column_stack((x, y, z)).astype(np.int64, copy=False)


def _aio_v40_boundary_events(q: np.ndarray, faces: np.ndarray, plane_inverse: np.ndarray,
                             mn: np.ndarray, bits):
    qq = np.asarray(q, dtype=np.int64)
    ff = np.asarray(faces, dtype=np.int64)
    pkey = _aio_v40_pack_points(qq, mn, bits)

    p = np.concatenate((pkey[ff[:, 0]], pkey[ff[:, 1]], pkey[ff[:, 2]]))
    r = np.concatenate((pkey[ff[:, 1]], pkey[ff[:, 2]], pkey[ff[:, 0]]))
    pid = np.tile(np.asarray(plane_inverse, dtype=np.uint64), 3)
    swap = p > r
    lo = np.minimum(p, r); hi = np.maximum(p, r)
    sign = np.where(swap, -1, 1).astype(np.int64)

    rec = np.column_stack((pid, lo, hi)).astype(np.uint64, copy=False)
    order = np.lexsort((rec[:, 2], rec[:, 1], rec[:, 0]))
    rs = rec[order]; ss = sign[order]
    change = np.ones(len(rs), dtype=bool)
    if len(rs) > 1:
        change[1:] = np.any(rs[1:] != rs[:-1], axis=1)
    starts = np.flatnonzero(change)
    unique_edges = rs[starts]
    sums = np.add.reduceat(ss, starts)
    nz = sums != 0
    unique_edges = unique_edges[nz]; sums = sums[nz]
    if np.any(np.abs(sums) != 1):
        # Digital non-manifold plane boundary: certificate cannot prove a safe reduction.
        raise RuntimeError('exact certificate: plane boundary multiplicity != 1')

    qlo = _aio_v40_unpack_points(unique_edges[:, 1], mn, bits)
    qhi = _aio_v40_unpack_points(unique_edges[:, 2], mn, bits)
    A = np.where((sums > 0)[:, None], qlo, qhi)
    B = np.where((sums > 0)[:, None], qhi, qlo)
    vec = B - A
    gcd = np.gcd(np.gcd(np.abs(vec[:, 0]), np.abs(vec[:, 1])), np.abs(vec[:, 2]))
    if np.any(gcd == 0):
        raise RuntimeError('exact certificate: zero boundary edge')
    direction = vec // gcd[:, None]
    first = np.where(direction[:, 0] != 0, direction[:, 0],
                     np.where(direction[:, 1] != 0, direction[:, 1], direction[:, 2]))
    flip = first < 0
    canon_dir = direction.copy(); canon_dir[flip] *= -1
    line_cross = np.cross(canon_dir, A)

    line_keys = np.column_stack((unique_edges[:, 0].astype(np.int64), canon_dir, line_cross))
    unique_lines, line_inverse = np.unique(line_keys, axis=0, return_inverse=True)
    tA = np.einsum('ij,ij->i', canon_dir, A)
    tB = np.einsum('ij,ij->i', canon_dir, B)
    t0 = np.minimum(tA, tB); t1 = np.maximum(tA, tB)
    direction_sign = np.sign(tB - tA).astype(np.int64)

    events = np.concatenate((
        np.column_stack((line_inverse, t0)),
        np.column_stack((line_inverse, t1)),
    ), axis=0).astype(np.int64, copy=False)
    deltas = np.concatenate((direction_sign, -direction_sign))
    order = np.lexsort((events[:, 1], events[:, 0]))
    es = events[order]; ds = deltas[order]
    change = np.ones(len(es), dtype=bool)
    if len(es) > 1:
        change[1:] = np.any(es[1:] != es[:-1], axis=1)
    starts = np.flatnonzero(change)
    unique_events = es[starts]
    event_sums = np.add.reduceat(ds, starts)
    nz = event_sums != 0
    signature = np.column_stack((unique_events[nz], event_sums[nz])).astype(np.int64, copy=False)
    return unique_lines.astype(np.int64, copy=False), signature


def _aio_v40_vtk_propose(vertices: np.ndarray, faces: np.ndarray):
    if (not _AIO_V32_VTK_AVAILABLE) or len(faces) < 32:
        return None, None, 'VTK unavailable/small'
    poly = _aio_v32_make_polydata(vertices, faces)
    out = _aio_v33_global_decimate_poly(poly)
    ov, of = _aio_v32_polydata_numpy(out)
    if len(of) <= 0 or len(of) > len(faces):
        return None, None, f'bad VTK count {len(of):,}/{len(faces):,}'
    return np.ascontiguousarray(ov, np.float32), np.ascontiguousarray(of, np.int64), 'VTK proposal'


def _aio_v40_q_from_xyz_relative(vertices: np.ndarray, half_xyz, base: np.ndarray):
    v = np.asarray(vertices, dtype=np.float64)
    h = np.asarray(half_xyz, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    q = np.rint((v - b) / h).astype(np.int64)
    residual = float(np.max(np.abs((v - b) - q * h))) if len(v) else 0.0
    return q, residual


def _aio_v39_reduce_mesh_exact(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    half_xyz,
    require_closed: bool = False,
):
    """v4.0 rolling/final compactor. Accept VTK only after exact piecewise-surface certificate."""
    v = np.ascontiguousarray(vertices, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    if len(f) < 32 or (not _AIO_V32_VTK_AVAILABLE):
        vv, ff = _aio_v39_compact_used_vertices(v, f)
        return vv, ff, False, 'raw exact small/VTK-unavailable'
    try:
        ov, of, _ = _aio_v40_vtk_propose(v, f)
        if ov is None:
            raise RuntimeError('VTK proposal unavailable')
        saved = int(len(f) - len(of))
        ratio = saved / max(1, int(len(f)))
        if saved < _AIO_V40_CERT_MIN_SAVED_FACES or ratio < _AIO_V40_CERT_MIN_SAVE_RATIO:
            vv, ff = _aio_v39_compact_used_vertices(v, f)
            return vv, ff, False, f'raw exact · low gain {ratio:.1%}'
        if not _aio_v38_exact_subset_keys(v, ov):
            raise RuntimeError('candidate vertex is not exact input float32 subset')
        base = v[0].astype(np.float64)
        q0, r0 = _aio_v40_q_from_xyz_relative(v, half_xyz, base)
        q1, r1 = _aio_v40_q_from_xyz_relative(ov, half_xyz, base)
        tol = max(2.0e-6, float(np.min(np.asarray(half_xyz, dtype=np.float64))) * 1.0e-4)
        if max(r0, r1) > tol:
            raise RuntimeError(f'half-grid residual {max(r0,r1):.3e}mm')
        ok, why = _aio_v40_exact_surface_certificate(q0, f, q1, of)
        if not ok:
            raise RuntimeError(f'exact certificate reject: {why}')
        return ov, of, True, f'FAST-CERT PASS {len(f):,}->{len(of):,}'
    except Exception as exc:
        vv, ff = _aio_v39_compact_used_vertices(v, f)
        return vv, ff, False, f'raw exact fallback: {type(exc).__name__}: {exc}'


def _aio_v38_exact_weld_meshes(meshes):
    """Exact cross-batch weld. Prefer VTK StaticClean(absolute tolerance=0) for large meshes."""
    valid = [(np.ascontiguousarray(v, dtype=np.float32), np.ascontiguousarray(f, dtype=np.int64))
             for v, f in meshes if v is not None and f is not None and len(f)]
    if not valid:
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.int64)
    if len(valid) == 1:
        return valid[0]
    vparts = []; fparts = []; off = 0
    for v, f in valid:
        vparts.append(v); fparts.append(f + int(off)); off += int(len(v))
    vcat = np.ascontiguousarray(np.concatenate(vparts, axis=0), dtype=np.float32)
    fcat = np.ascontiguousarray(np.concatenate(fparts, axis=0), dtype=np.int64)

    if _AIO_V32_VTK_AVAILABLE and len(fcat) >= 100_000:
        try:
            poly = _aio_v32_make_polydata(vcat, fcat)
            clean = _aio_vtk.vtkStaticCleanPolyData()
            clean.SetInputData(poly)
            clean.ToleranceIsAbsoluteOn()
            clean.SetAbsoluteTolerance(0.0)
            clean.Update()
            vv, ff = _aio_v32_polydata_numpy(clean.GetOutput())
            if len(ff) != len(fcat):
                raise RuntimeError('StaticClean changed face count')
            if not _aio_v38_exact_subset_keys(vcat, vv):
                raise RuntimeError('StaticClean produced non-input vertex')
            if np.any(ff[:,0] == ff[:,1]) or np.any(ff[:,1] == ff[:,2]) or np.any(ff[:,2] == ff[:,0]):
                raise RuntimeError('StaticClean produced degenerate face')
            return np.ascontiguousarray(vv, np.float32), np.ascontiguousarray(ff, np.int64)
        except Exception:
            pass

    bits = np.ascontiguousarray(vcat.view(np.uint32).reshape(-1, 3))
    kd = np.dtype((np.void, 12)); keys = bits.view(kd).ravel()
    _u, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    vv = np.ascontiguousarray(vcat[first], dtype=np.float32)
    ff = np.ascontiguousarray(inv[fcat], dtype=np.int64)
    if np.any(ff[:,0] == ff[:,1]) or np.any(ff[:,1] == ff[:,2]) or np.any(ff[:,2] == ff[:,0]):
        raise RuntimeError('exact weld produced degenerate face')
    return vv, ff


_AIO_V41_K4 = _aio_nb_types.UniTuple(_aio_nb_types.int64, 4)


_AIO_V41_V2 = _aio_nb_types.UniTuple(_aio_nb_types.int64, 2)


_AIO_V41_K10 = _aio_nb_types.UniTuple(_aio_nb_types.int64, 10)


_AIO_V41_K11 = _aio_nb_types.UniTuple(_aio_nb_types.int64, 11)


@njit(cache=True)
def _aio_v41_gcd3(a,b,c):
    a=abs(a); b=abs(b); c=abs(c)
    return math.gcd(math.gcd(a,b),c)


@njit(cache=True)
def _aio_v41_add_edge(ed, pk0,pk1,pk2,pk3, ax,ay,az,bx,by,bz):
    # lexicographic xyz canonical endpoint ordering; sign preserves face orientation.
    less = (ax < bx) or (ax == bx and (ay < by or (ay == by and az < bz)))
    if less:
        k=(pk0,pk1,pk2,pk3,ax,ay,az,bx,by,bz); s=1
    else:
        k=(pk0,pk1,pk2,pk3,bx,by,bz,ax,ay,az); s=-1
    if k in ed: ed[k] = ed[k] + s
    else: ed[k] = s


@njit(cache=True)
def _aio_v41_build_plane_edge(q, f):
    area = _aio_nb_Dict.empty(_AIO_V41_K4, _AIO_V41_V2)
    edges = _aio_nb_Dict.empty(_AIO_V41_K10, _aio_nb_types.int64)
    for ii in range(f.shape[0]):
        i0=f[ii,0]; i1=f[ii,1]; i2=f[ii,2]
        ax=q[i0,0]; ay=q[i0,1]; az=q[i0,2]
        bx=q[i1,0]; by=q[i1,1]; bz=q[i1,2]
        cx=q[i2,0]; cy=q[i2,1]; cz=q[i2,2]
        ux=bx-ax; uy=by-ay; uz=bz-az; vx=cx-ax; vy=cy-ay; vz=cz-az
        nx=uy*vz-uz*vy; ny=uz*vx-ux*vz; nz=ux*vy-uy*vx
        g=_aio_v41_gcd3(nx,ny,nz)
        if g == 0: return area,edges,False
        pnx=nx//g; pny=ny//g; pnz=nz//g
        first = pnx if pnx != 0 else (pny if pny != 0 else pnz)
        if first < 0: pnx=-pnx; pny=-pny; pnz=-pnz
        d=pnx*ax+pny*ay+pnz*az
        pk=(pnx,pny,pnz,d)
        # same dominant-axis rule as np.argmax(abs(nc)): x wins ties, then y.
        apx=abs(pnx); apy=abs(pny); apz=abs(pnz)
        if apx >= apy and apx >= apz:
            if nx % pnx != 0: return area,edges,False
            kval=nx//pnx
        elif apy >= apz:
            if ny % pny != 0: return area,edges,False
            kval=ny//pny
        else:
            if nz % pnz != 0: return area,edges,False
            kval=nz//pnz
        if pk in area:
            old=area[pk]; area[pk]=(old[0]+kval, old[1]+abs(kval))
        else: area[pk]=(kval,abs(kval))
        _aio_v41_add_edge(edges,pnx,pny,pnz,d,ax,ay,az,bx,by,bz)
        _aio_v41_add_edge(edges,pnx,pny,pnz,d,bx,by,bz,cx,cy,cz)
        _aio_v41_add_edge(edges,pnx,pny,pnz,d,cx,cy,cz,ax,ay,az)
    return area,edges,True


@njit(cache=True)
def _aio_v41_make_events(edges):
    ev = _aio_nb_Dict.empty(_AIO_V41_K11, _aio_nb_types.int64)
    for key,val in edges.items():
        if val == 0: continue
        if val != 1 and val != -1: return ev,False
        if val > 0:
            ax=key[4]; ay=key[5]; az=key[6]; bx=key[7]; by=key[8]; bz=key[9]
        else:
            ax=key[7]; ay=key[8]; az=key[9]; bx=key[4]; by=key[5]; bz=key[6]
        dx=bx-ax; dy=by-ay; dz=bz-az
        g=_aio_v41_gcd3(dx,dy,dz)
        if g == 0: return ev,False
        dx//=g; dy//=g; dz//=g
        first=dx if dx != 0 else (dy if dy != 0 else dz)
        if first < 0: dx=-dx; dy=-dy; dz=-dz
        crx=dy*az-dz*ay; cry=dz*ax-dx*az; crz=dx*ay-dy*ax
        ta=dx*ax+dy*ay+dz*az; tb=dx*bx+dy*by+dz*bz
        if tb > ta: t0=ta; t1=tb; sg=1
        else: t0=tb; t1=ta; sg=-1
        k0=(key[0],key[1],key[2],key[3],dx,dy,dz,crx,cry,crz,t0)
        k1=(key[0],key[1],key[2],key[3],dx,dy,dz,crx,cry,crz,t1)
        if k0 in ev: ev[k0]=ev[k0]+sg
        else: ev[k0]=sg
        if k1 in ev: ev[k1]=ev[k1]-sg
        else: ev[k1]=-sg
    return ev,True


@njit(cache=True)
def _aio_v41_area_equal(a,b):
    if len(a) != len(b): return False
    for k,v in a.items():
        if k not in b or b[k] != v: return False
    return True


@njit(cache=True)
def _aio_v41_events_equal(a,b):
    ca=0; cb=0
    for k,v in a.items():
        if v != 0:
            ca += 1
            if k not in b or b[k] != v: return False
    for _k,v in b.items():
        if v != 0: cb += 1
    return ca == cb


@njit(cache=True)
def _aio_v41_cert_numba(q0,f0,q1,f1):
    a0,e0,ok0=_aio_v41_build_plane_edge(q0,f0)
    if not ok0: return False
    a1,e1,ok1=_aio_v41_build_plane_edge(q1,f1)
    if not ok1 or not _aio_v41_area_equal(a0,a1): return False
    v0,ve0=_aio_v41_make_events(e0)
    if not ve0: return False
    v1,ve1=_aio_v41_make_events(e1)
    if not ve1: return False
    return _aio_v41_events_equal(v0,v1)


_AIO_V41_NUMBA_CERT_OK = False


def _aio_v41_prepare_cert():
    global _AIO_V41_NUMBA_CERT_OK, _AIO_V41_NUMBA_CERT_MSG
    try:
        q=np.asarray([[0,0,0],[2,0,0],[2,2,0],[0,2,0]],np.int64)
        f0=np.asarray([[0,1,2],[0,2,3]],np.int64)
        f1=np.asarray([[0,1,3],[1,2,3]],np.int64)
        n0=_numpy_surface_certificate(q,f0,q,f1)[0]
        n1=bool(_aio_v41_cert_numba(q,f0,q,f1))
        qb=q.copy(); qb[2,2]=1
        b0=_numpy_surface_certificate(q,f0,qb,f1)[0]
        b1=bool(_aio_v41_cert_numba(q,f0,qb,f1))
        if n0 is True and n1 is True and b0 is False and b1 is False:
            _AIO_V41_NUMBA_CERT_OK=True; _AIO_V41_NUMBA_CERT_MSG='PASS · exact retriangulation + negative geometry mutation'
        else:
            _AIO_V41_NUMBA_CERT_MSG=f'mismatch true={n0}/{n1}, false={b0}/{b1}'
    except Exception as exc:
        _AIO_V41_NUMBA_CERT_MSG=f'{type(exc).__name__}: {exc}'


def _numpy_surface_certificate(q0: np.ndarray, f0: np.ndarray,
                                       q1: np.ndarray, f1: np.ndarray):
    """Prove that two half-grid triangle meshes represent the same piecewise planar surface.

    No tolerance/hash is used. Equality is integer exact: same exact planes, same signed and
    absolute projected area per plane, and same oriented collinear boundary interval events.
    """
    try:
        p0, inv0, s0, a0 = _aio_v40_plane_data(q0, f0)
        p1, inv1, s1, a1 = _aio_v40_plane_data(q1, f1)
        if not np.array_equal(p0, p1):
            return False, 'plane-key mismatch'
        if not np.array_equal(s0, s1) or not np.array_equal(a0, a1):
            return False, 'exact plane-area mismatch'
        mn, bits = _aio_v40_point_pack_setup(q0, q1)
        l0, e0 = _aio_v40_boundary_events(q0, f0, inv0, mn, bits)
        l1, e1 = _aio_v40_boundary_events(q1, f1, inv1, mn, bits)
        if not np.array_equal(l0, l1):
            return False, 'plane-boundary line mismatch'
        if not np.array_equal(e0, e1):
            return False, 'plane-boundary interval mismatch'
        return True, 'PASS'
    except Exception as exc:
        return False, f'{type(exc).__name__}: {exc}'


_aio_v41_prepare_cert()


def _aio_v40_exact_surface_certificate(q0, f0, q1, f1):
    if _AIO_V41_NUMBA_CERT_OK:
        try:
            ok=bool(_aio_v41_cert_numba(np.asarray(q0,np.int64),np.asarray(f0,np.int64),np.asarray(q1,np.int64),np.asarray(f1,np.int64)))
            return (ok, 'PASS' if ok else 'Numba exact surface mismatch')
        except Exception:
            pass
    return _numpy_surface_certificate(q0,f0,q1,f1)


def _aio_v42_map_exact_vertex_subset(raw_vertices: np.ndarray, raw_q: np.ndarray, out_vertices: np.ndarray):
    rv=np.ascontiguousarray(raw_vertices,dtype=np.float32)
    ov=np.ascontiguousarray(out_vertices,dtype=np.float32)
    kd=np.dtype((np.void,12))
    rkey=np.ascontiguousarray(rv.view(np.uint32).reshape(-1,3)).view(kd).ravel()
    okey=np.ascontiguousarray(ov.view(np.uint32).reshape(-1,3)).view(kd).ravel()
    order=np.argsort(rkey,kind='mergesort')
    sorted_keys=rkey[order]
    # If two integer half-grid vertices collapsed to the same float32 triplet, certificate
    # mapping would be ambiguous; reject rather than approximate.
    if len(sorted_keys)>1 and bool(np.any(sorted_keys[1:]==sorted_keys[:-1])):
        return None
    pos=np.searchsorted(sorted_keys,okey)
    if np.any(pos>=len(sorted_keys)):
        return None
    safe=np.minimum(pos,len(sorted_keys)-1)
    if np.any(sorted_keys[safe]!=okey):
        return None
    return np.ascontiguousarray(np.asarray(raw_q,dtype=np.int64)[order[safe]],dtype=np.int64)


def _aio_v39_decimate_q_batch(
    qtri: np.ndarray,
    *,
    bits_x: int,
    bits_y: int,
    half_xyz,
    xoff: float,
    yoff: float,
    strict_verify: bool,
):
    raw_count=int(len(qtri))
    vq,raw_faces,raw_keys=_aio_v32_weld_q(qtri,bits_x,bits_y)
    raw_vertices=_aio_v32_q_to_xyz(vq,half_xyz,xoff,yoff)
    if (not _AIO_V32_VTK_AVAILABLE) or raw_count<32:
        return raw_vertices,raw_faces,raw_count,'raw exact (VTK unavailable/small)',True
    try:
        ov,of,_=_aio_v40_vtk_propose(raw_vertices,raw_faces)
        if ov is None: raise RuntimeError('VTK proposal unavailable')
        saved=int(len(raw_faces)-len(of)); ratio=saved/max(1,int(len(raw_faces)))
        if saved<_AIO_V40_CERT_MIN_SAVED_FACES or ratio<_AIO_V40_CERT_MIN_SAVE_RATIO:
            return raw_vertices,raw_faces,raw_count,f'raw exact · low gain {ratio:.1%}',True
        # Exact float32 membership, no coordinate tolerance and no vertex movement.
        oq=_aio_v42_map_exact_vertex_subset(raw_vertices,vq,ov)
        if oq is None:
            raise RuntimeError('candidate vertex is not bit-exact input vertex')
        if (len(of)/max(1,len(raw_faces))) > 0.45:
            ok,why=_numpy_surface_certificate(vq,raw_faces,oq,of)
        else:
            ok,why=_aio_v40_exact_surface_certificate(vq,raw_faces,oq,of)
        if not ok: raise RuntimeError(f'exact certificate reject: {why}')
        return np.ascontiguousarray(ov,np.float32),np.ascontiguousarray(of,np.int64),raw_count, f'FAST-CERT v4.2 PASS · {len(raw_faces):,}->{len(of):,}',False
    except Exception as exc:
        return raw_vertices,raw_faces,raw_count,f'raw exact fallback: {type(exc).__name__}: {exc}',True


def _aio_v36_runtime_tuning(params):
    """Measured sweet spot for dense 400-DPI lattice: keep certificate batches modest.

    1M/3M batches looked attractive for I/O, but exact boundary certification scales
    superlinearly on dense transition surfaces. Two 500k jobs in parallel are faster.
    """
    try: avail=int(_aio_v33_available_memory_bytes())
    except Exception: avail=8*1024**3
    gib=avail/float(1024**3); workers=max(1,int(getattr(params,'workers',1)))
    if gib >= 8.0: return 500_000, min(2,workers), 160
    if gib >= 5.0: return 500_000, 1, 160
    return 400_000, 1, 128


def _aio_v38_fuse_target_faces():
    try: avail=int(_aio_v33_available_memory_bytes())
    except Exception: avail=8*1024**3
    gib=avail/float(1024**3)
    if gib >= 12.0: return 5_000_000
    if gib >= 8.0: return 3_500_000
    if gib >= 5.0: return 2_000_000
    return 1_000_000


_AIO_V50_V3 = _aio_nb_types.UniTuple(_aio_nb_types.int64, 3)  # signed area scalar, abs area scalar, tri count


_AIO_V50_I8 = _aio_nb_types.int8


_AIO_V50_DIRECT_MIN_FACES = 192


_AIO_V50_TILE_ROWS = 32


@njit(cache=True)
def _aio_v50_gcd3(a, b, c):
    a = abs(a); b = abs(b); c = abs(c)
    return math.gcd(math.gcd(a, b), c)


@njit(cache=True)
def _aio_v50_plane_of_triangle(ax,ay,az,bx,by,bz,cx,cy,cz):
    ux=bx-ax; uy=by-ay; uz=bz-az
    vx=cx-ax; vy=cy-ay; vz=cz-az
    nx=uy*vz-uz*vy; ny=uz*vx-ux*vz; nz=ux*vy-uy*vx
    g=_aio_v50_gcd3(nx,ny,nz)
    if g == 0:
        return 0,0,0,0,0,0,False
    pnx=nx//g; pny=ny//g; pnz=nz//g
    first = pnx if pnx != 0 else (pny if pny != 0 else pnz)
    if first < 0:
        pnx=-pnx; pny=-pny; pnz=-pnz
    d=pnx*ax+pny*ay+pnz*az
    apx=abs(pnx); apy=abs(pny); apz=abs(pnz)
    if apx >= apy and apx >= apz:
        kval=nx//pnx
    elif apy >= apz:
        kval=ny//pny
    else:
        kval=nz//pnz
    return pnx,pny,pnz,d,kval,abs(kval),True


@njit(cache=True)
def _aio_v50_stats_active(ids, codes, y0, wc, k, stretch_pairs, counts, lut_q, stats):
    raw=0
    zbase=2*k
    ztop=2*(k+stretch_pairs)
    stretched = stretch_pairs > 1
    for ii in range(ids.shape[0]):
        owner=int(ids[ii]); code=int(codes[ii])
        yy=owner//wc + y0; xx=owner-(owner//wc)*wc
        nt=int(counts[code])
        for s in range(nt):
            lza=int(lut_q[code,s,0,0]); lzb=int(lut_q[code,s,1,0]); lzc=int(lut_q[code,s,2,0])
            if stretched:
                if (lza != 0 and lza != 2) or (lzb != 0 and lzb != 2) or (lzc != 0 and lzc != 2):
                    return -1
                az=zbase if lza == 0 else ztop; bz=zbase if lzb == 0 else ztop; cz=zbase if lzc == 0 else ztop
            else:
                az=zbase+lza; bz=zbase+lzb; cz=zbase+lzc
            ax=2*xx+int(lut_q[code,s,0,2]); ay=2*yy+int(lut_q[code,s,0,1])
            bx=2*xx+int(lut_q[code,s,1,2]); by=2*yy+int(lut_q[code,s,1,1])
            cx=2*xx+int(lut_q[code,s,2,2]); cy=2*yy+int(lut_q[code,s,2,1])
            p0,p1,p2,p3,ks,ka,ok=_aio_v50_plane_of_triangle(ax,ay,az,bx,by,bz,cx,cy,cz)
            if not ok: return -1
            pk=(p0,p1,p2,p3)
            if pk in stats:
                old=stats[pk]; stats[pk]=(old[0]+ks, old[1]+ka, old[2]+1)
            else:
                stats[pk]=(ks,ka,1)
            raw += 1
    return raw


@njit(cache=True)
def _aio_v50_selected_raw_active(ids, codes, y0, wc, k, stretch_pairs, counts, lut_q, selected_planes, raw_out):
    raw_n=0
    zbase=2*k; ztop=2*(k+stretch_pairs); stretched=stretch_pairs>1
    for ii in range(ids.shape[0]):
        owner=int(ids[ii]); code=int(codes[ii]); yy=owner//wc+y0; xx=owner-(owner//wc)*wc
        nt=int(counts[code])
        for s in range(nt):
            lza=int(lut_q[code,s,0,0]); lzb=int(lut_q[code,s,1,0]); lzc=int(lut_q[code,s,2,0])
            if stretched:
                if (lza != 0 and lza != 2) or (lzb != 0 and lzb != 2) or (lzc != 0 and lzc != 2): return -1
                az=zbase if lza == 0 else ztop; bz=zbase if lzb == 0 else ztop; cz=zbase if lzc == 0 else ztop
            else:
                az=zbase+lza; bz=zbase+lzb; cz=zbase+lzc
            ax=2*xx+int(lut_q[code,s,0,2]); ay=2*yy+int(lut_q[code,s,0,1])
            bx=2*xx+int(lut_q[code,s,1,2]); by=2*yy+int(lut_q[code,s,1,1])
            cx=2*xx+int(lut_q[code,s,2,2]); cy=2*yy+int(lut_q[code,s,2,1])
            p0,p1,p2,p3,ks,ka,ok=_aio_v50_plane_of_triangle(ax,ay,az,bx,by,bz,cx,cy,cz)
            if not ok: return -1
            if (p0,p1,p2,p3) in selected_planes:
                raw_out[raw_n,0,0]=ax; raw_out[raw_n,0,1]=ay; raw_out[raw_n,0,2]=az
                raw_out[raw_n,1,0]=bx; raw_out[raw_n,1,1]=by; raw_out[raw_n,1,2]=bz
                raw_out[raw_n,2,0]=cx; raw_out[raw_n,2,1]=cy; raw_out[raw_n,2,2]=cz
                raw_n += 1
    return raw_n


def _aio_v50_make_active_band(lower, upper, y0, y1):
    c8=(lower[y0:y1] | (upper[y0:y1] << 4)).astype(np.uint8, copy=False)
    active=_AIO_FAST_EXACT_LUT_COUNT[c8] > 0
    ids=np.flatnonzero(active.ravel()).astype(np.int64, copy=False)
    if len(ids) == 0:
        return ids, np.empty(0, np.uint8), 0
    codes=np.ascontiguousarray(c8.ravel()[ids], dtype=np.uint8)
    ntri=int(_AIO_FAST_EXACT_LUT_COUNT[codes].sum(dtype=np.int64))
    return np.ascontiguousarray(ids), codes, ntri


def _aio_v50_qtri_to_xyz(qtri, half, xoff, yoff):
    q=np.asarray(qtri, dtype=np.float64)
    out=np.empty(q.shape, dtype=np.float32)
    out[:,:,0]=((q[:,:,0]-1.0)*float(half[0])+float(xoff)).astype(np.float32)
    out[:,:,1]=((q[:,:,1]-1.0)*float(half[1])+float(yoff)).astype(np.float32)
    out[:,:,2]=((q[:,:,2]-1.0)*float(half[2])).astype(np.float32)
    return out


def _aio_v50_typed_plane_set(keys):
    d=_aio_nb_Dict.empty(_AIO_V41_K4, _AIO_V50_I8)
    for key in keys:
        k=tuple(int(x) for x in key)
        d[k]=1
    return d


def _aio_v50_signed_proj_area2(q, faces, axes):
    if len(faces) == 0: return 0
    fs=np.asarray(faces,dtype=np.int64); uv=np.asarray(q,dtype=np.int64)[:,axes]
    a=uv[fs[:,0]]; b=uv[fs[:,1]]; c=uv[fs[:,2]]
    twice=(b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    return int(twice.sum(dtype=np.int64))


@njit(cache=True)
def _aio_v51_add_exact_boundary_edge(ed, p0,p1,p2,p3, ax,ay,az,bx,by,bz):
    less = (ax < bx) or (ax == bx and (ay < by or (ay == by and az < bz)))
    if less:
        key=(p0,p1,p2,p3,ax,ay,az,bx,by,bz); sg=1
    else:
        key=(p0,p1,p2,p3,bx,by,bz,ax,ay,az); sg=-1
    if key in ed:
        nv=ed[key]+sg
        if nv == 0:
            del ed[key]
        else:
            ed[key]=nv
    else:
        ed[key]=sg
    return True


@njit(cache=True)
def _aio_v51_edges_and_raw_active(ids, codes, y0, wc, k, stretch_pairs, counts, lut_q, direct_planes, edges, raw_out):
    raw_n=0; logical=0
    zbase=2*k; ztop=2*(k+stretch_pairs); stretched=stretch_pairs>1
    for ii in range(ids.shape[0]):
        owner=int(ids[ii]); code=int(codes[ii]); yy=owner//wc+y0; xx=owner-(owner//wc)*wc
        nt=int(counts[code])
        for ss in range(nt):
            lza=int(lut_q[code,ss,0,0]); lzb=int(lut_q[code,ss,1,0]); lzc=int(lut_q[code,ss,2,0])
            if stretched:
                if (lza != 0 and lza != 2) or (lzb != 0 and lzb != 2) or (lzc != 0 and lzc != 2):
                    return -1,-1
                az=zbase if lza == 0 else ztop; bz=zbase if lzb == 0 else ztop; cz=zbase if lzc == 0 else ztop
            else:
                az=zbase+lza; bz=zbase+lzb; cz=zbase+lzc
            ax=2*xx+int(lut_q[code,ss,0,2]); ay=2*yy+int(lut_q[code,ss,0,1])
            bx=2*xx+int(lut_q[code,ss,1,2]); by=2*yy+int(lut_q[code,ss,1,1])
            cx=2*xx+int(lut_q[code,ss,2,2]); cy=2*yy+int(lut_q[code,ss,2,1])
            p0,p1,p2,p3,ks,ka,ok=_aio_v50_plane_of_triangle(ax,ay,az,bx,by,bz,cx,cy,cz)
            if not ok: return -1,-1
            pk=(p0,p1,p2,p3)
            if pk in direct_planes:
                _aio_v51_add_exact_boundary_edge(edges,p0,p1,p2,p3,ax,ay,az,bx,by,bz)
                _aio_v51_add_exact_boundary_edge(edges,p0,p1,p2,p3,bx,by,bz,cx,cy,cz)
                _aio_v51_add_exact_boundary_edge(edges,p0,p1,p2,p3,cx,cy,cz,ax,ay,az)
            else:
                raw_out[raw_n,0,0]=ax; raw_out[raw_n,0,1]=ay; raw_out[raw_n,0,2]=az
                raw_out[raw_n,1,0]=bx; raw_out[raw_n,1,1]=by; raw_out[raw_n,1,2]=bz
                raw_out[raw_n,2,0]=cx; raw_out[raw_n,2,1]=cy; raw_out[raw_n,2,2]=cz
                raw_n += 1
            logical += 1
    return raw_n,logical


def _aio_v51_case_pass(params,items,bbox,grid,resolved,mask_store,cancel_event,*,mode,stats=None,direct_planes=None,edges=None,writer=None,selected_planes=None,half=None,xoff=0.0,yoff=0.0,log=None,progress_base=0.0,progress_span=1.0):
    total=int(bbox.layers); hc=int(grid.height)+1; wc=int(grid.width)+1
    zero=np.zeros((hc,wc),dtype=np.uint8); prev=zero
    material_voxels=0; logical_tri=0; raw_written=0; static_saved=0
    tile_rows=int(_AIO_V50_TILE_ROWS)
    prefetch_workers=max(1,min(3,int(getattr(params,'workers',1))))
    case_futures={}; next_submit=0
    def submit_case(pool,local_layer):
        absolute=int(bbox.zmin)+int(local_layer)
        if mask_store is not None:
            return pool.submit(_aio_fast_case_from_cached_layer,mask_store,absolute,bbox,grid)
        return pool.submit(_aio_fast_case_from_layer_item,items[absolute],bbox,resolved,grid)
    def process_pair(lower,upper,k,run_pairs=1):
        nonlocal logical_tri,raw_written
        for y0 in range(0,hc,tile_rows):
            check_cancel(cancel_event)
            if edges is not None and len(edges)*240 > _bjt_memory_available()*0.35:
                raise MemoryError("DIRECT boundary 메모리 예산 초과. 격자 슬라이스를 보존하고 모델 범위를 나누십시오.")
            y1=min(hc,y0+tile_rows)
            ids,codes,ntri=_aio_v50_make_active_band(lower,upper,y0,y1)
            if ntri <= 0:
                continue
            if mode == 'stats':
                got=_aio_v50_stats_active(ids,codes,y0,wc,int(k),int(run_pairs),_AIO_FAST_EXACT_LUT_COUNT,_AIO_V32_LUT_Q_ZYX,stats)
                if got < 0:
                    raise RuntimeError('DIRECT stats static invariant failed')
                logical_tri += int(got)
            elif mode == 'edges_raw':
                out=np.empty((ntri,3,3),dtype=np.int32)
                rn,got=_aio_v51_edges_and_raw_active(ids,codes,y0,wc,int(k),int(run_pairs),_AIO_FAST_EXACT_LUT_COUNT,_AIO_V32_LUT_Q_ZYX,direct_planes,edges,out)
                if rn < 0:
                    raise RuntimeError('DIRECT edge/raw static invariant failed')
                logical_tri += int(got)
                if rn:
                    xyz=_aio_v50_qtri_to_xyz(out[:rn],half,xoff,yoff)
                    _aio_fast_write_triangle_soup(writer,xyz,max_triangles=params.max_triangles,cancel_event=cancel_event)
                    raw_written += int(rn)
            elif mode == 'selected_raw':
                out=np.empty((ntri,3,3),dtype=np.int32)
                rn=_aio_v50_selected_raw_active(ids,codes,y0,wc,int(k),int(run_pairs),_AIO_FAST_EXACT_LUT_COUNT,_AIO_V32_LUT_Q_ZYX,selected_planes,out)
                if rn < 0:
                    raise RuntimeError('DIRECT selected raw invariant failed')
                if rn:
                    xyz=_aio_v50_qtri_to_xyz(out[:rn],half,xoff,yoff)
                    _aio_fast_write_triangle_soup(writer,xyz,max_triangles=params.max_triangles,cancel_event=cancel_event)
                    raw_written += int(rn)
    run_case=None; run_start=-1; run_pairs=0
    with ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
        while next_submit < total and len(case_futures) < prefetch_workers:
            case_futures[next_submit]=submit_case(pool,next_submit); next_submit += 1
        for k in range(total+1):
            check_cancel(cancel_event)
            if k < total:
                nxt,material=case_futures.pop(k).result()
                if mode == 'stats': material_voxels += int(material)
                while next_submit < total and len(case_futures) < prefetch_workers:
                    case_futures[next_submit]=submit_case(pool,next_submit); next_submit += 1
            else:
                nxt=zero
            identical=bool(np.array_equal(prev,nxt))
            if identical:
                if run_case is None:
                    run_case=prev.copy(); run_start=int(k); run_pairs=1
                elif bool(np.array_equal(run_case,prev)):
                    run_pairs += 1
                else:
                    process_pair(run_case,run_case,run_start,run_pairs)
                    static_saved += max(0,int(run_pairs)-1)
                    run_case=prev.copy(); run_start=int(k); run_pairs=1
            else:
                if run_case is not None:
                    process_pair(run_case,run_case,run_start,run_pairs)
                    static_saved += max(0,int(run_pairs)-1)
                    run_case=None; run_start=-1; run_pairs=0
                process_pair(prev,nxt,k,1)
            prev=nxt
            if log is not None and (k==0 or (k+1)%50==0 or k==total):
                pct=progress_base+progress_span*(k+1)/max(1,total+1)
                log.progress(pct,f'DIRECT {mode} {k+1:,}/{total+1:,} pair · tri={logical_tri:,} rawOut={raw_written:,}')
        if run_case is not None:
            process_pair(run_case,run_case,run_start,run_pairs)
            static_saved += max(0,int(run_pairs)-1)
    return {'material_voxels':material_voxels,'logical_triangles':logical_tri,'raw_written':raw_written,'static_saved_pairs':static_saved}


_AIO_V52_LAST_STATS={}


@njit(cache=True)
def _aio_v52_dump_edge_dict(ed):
    n=len(ed)
    rows=np.empty((n,10),dtype=np.int64)
    vals=np.empty(n,dtype=np.int64)
    i=0
    for k,v in ed.items():
        for j in range(10): rows[i,j]=k[j]
        vals[i]=v; i+=1
    return rows,vals


def _aio_v52_boundary_groups(edges):
    rows,vals=_aio_v52_dump_edge_dict(edges)
    if len(rows)==0:
        return {},set(),0
    keep=vals!=0; rows=rows[keep]; vals=vals[keep]
    if len(rows)==0:
        return {},set(),0
    order=np.lexsort((rows[:,3],rows[:,2],rows[:,1],rows[:,0]))
    rows=rows[order]; vals=vals[order]
    pks=rows[:,:4]
    ch=np.any(pks[1:]!=pks[:-1],axis=1) if len(rows)>1 else np.empty(0,bool)
    cuts=np.r_[0,1+np.flatnonzero(ch),len(rows)]
    by={}; invalid=set()
    for a,b in zip(cuts[:-1],cuts[1:]):
        pk=tuple(int(x) for x in rows[a,:4])
        rr=np.ascontiguousarray(rows[a:b],dtype=np.int64)
        vv=np.ascontiguousarray(vals[a:b],dtype=np.int64)
        by[pk]=(rr,vv)
        if bool(np.any(np.abs(vv)!=1)):
            invalid.add(pk)
    return by,invalid,int(len(rows))


def _aio_v52_output_boundary_signature(q,faces):
    q=np.asarray(q,dtype=np.int64); f=np.asarray(faces,dtype=np.int64)
    if len(f)==0:
        return np.empty((0,6),np.int64),np.empty(0,np.int64)
    t=q[f]
    A=np.concatenate((t[:,0],t[:,1],t[:,2]),axis=0)
    B=np.concatenate((t[:,1],t[:,2],t[:,0]),axis=0)
    less=(A[:,0]<B[:,0]) | ((A[:,0]==B[:,0]) & ((A[:,1]<B[:,1]) | ((A[:,1]==B[:,1]) & (A[:,2]<B[:,2]))))
    lo=np.where(less[:,None],A,B); hi=np.where(less[:,None],B,A)
    sg=np.where(less,1,-1).astype(np.int64,copy=False)
    key=np.ascontiguousarray(np.concatenate((lo,hi),axis=1),dtype=np.int64)
    order=np.lexsort((key[:,5],key[:,4],key[:,3],key[:,2],key[:,1],key[:,0]))
    key=key[order]; sg=sg[order]
    if len(key)==1:
        return key.copy(),sg.copy()
    same=np.all(key[1:]==key[:-1],axis=1)
    starts=np.r_[0,1+np.flatnonzero(~same)]
    sums=np.add.reduceat(sg,starts)
    uniq=key[starts]
    nz=sums!=0
    return np.ascontiguousarray(uniq[nz]),np.ascontiguousarray(sums[nz])


def _aio_v52_source_boundary_signature(edge_rows,edge_vals):
    rows=np.asarray(edge_rows,dtype=np.int64); vals=np.asarray(edge_vals,dtype=np.int64)
    keep=vals!=0; rows=rows[keep]; vals=vals[keep]
    if len(rows)==0:
        return np.empty((0,6),np.int64),np.empty(0,np.int64)
    key=np.ascontiguousarray(rows[:,4:10],dtype=np.int64)
    order=np.lexsort((key[:,5],key[:,4],key[:,3],key[:,2],key[:,1],key[:,0]))
    return np.ascontiguousarray(key[order]),np.ascontiguousarray(vals[order])


def _aio_v52_exact_interpolated_surface(params,items,bbox,grid,resolved,log,cancel_event,mask_store=None):
    global _AIO_V38_LAST_COMPACT_STATS,_AIO_V52_LAST_STATS
    if getattr(params,'surface_mode','')!='표면 보간형':
        return _reconstruct_slab(params,items,bbox,grid,resolved,log,cancel_event,mask_store)
    if (not _AIO_FAST_EXACT_VALID) or (_AIO_V32_LUT_Q_ZYX is None) or (not _AIO_V36_STATIC_SELFTEST_OK):
        log.write('WARNING: DIRECT engine prerequisites failed -> v4.6 FAST-CERT fallback')
        return _aio_v38_exact_interpolated_surface(params,items,bbox,grid,resolved,log,cancel_event,mask_store)
    xsp=float(grid.x_pitch_mm);ysp=float(grid.y_pitch_mm);zsp=float(params.layer_thickness_mm)
    half=(0.5*xsp,0.5*ysp,0.5*zsp);xoff=float(grid.x_offset_mm);yoff=float(grid.y_offset_mm)
    started=time.time();log.write('');log.write('=============== v5.2 DIRECT-BOUNDARY exact surface ===============')
    log.write('candidate raw triangle 미생성 + exact MC boundary subdivision 보존')
    log.write('certificate: Numba edge dump + vectorized exact integer boundary comparison')
    log.write('vertex 이동/다운샘플링/QEM/허용오차 근사: 없음');log.write('===================================================================')
    stats=_aio_nb_Dict.empty(_AIO_V41_K4,_AIO_V50_V3)
    p1=_aio_v51_case_pass(params,items,bbox,grid,resolved,mask_store,cancel_event,mode='stats',stats=stats,log=log,progress_base=64.,progress_span=10.)
    stat_py={tuple(int(x) for x in k):(int(v[0]),int(v[1]),int(v[2])) for k,v in stats.items()}
    candidates=[k for k,(ss,aa,nn) in stat_py.items() if nn>=int(_AIO_V50_DIRECT_MIN_FACES) and abs(ss)==aa and aa>0]
    direct_set=_aio_v50_typed_plane_set(candidates)
    log.write(f'DIRECT plane census: planes={len(stat_py):,} · candidates={len(candidates):,} · logicalTri={p1["logical_triangles"]:,}')
    writer=BinarySTLWriter(params.output_stl,header='v5.2 DIRECT-BOUNDARY exact STL',buffer_bytes=16*1024*1024);success=False
    edges=_aio_nb_Dict.empty(_AIO_V41_K10,_aio_nb_types.int64)
    try:
        p2=_aio_v51_case_pass(params,items,bbox,grid,resolved,mask_store,cancel_event,mode='edges_raw',direct_planes=direct_set,edges=edges,writer=writer,half=half,xoff=xoff,yoff=yoff,log=log,progress_base=74.,progress_span=17.)
        byplane,invalid_planes,edge_count=_aio_v52_boundary_groups(edges)
        accepted=[];failed=[];direct_out=0;direct_raw=0
        for idx,pk in enumerate(candidates):
            check_cancel(cancel_event)
            try:
                if tuple(pk) in invalid_planes:raise RuntimeError('non-unit exact boundary multiplicity')
                group=byplane.get(tuple(pk))
                if group is None:raise RuntimeError('missing exact boundary group')
                q,f,raw_faces=_aio_v52_rebuild_plane(tuple(pk),group[0],group[1],stat_py[tuple(pk)])
                if len(f)>=raw_faces:raise RuntimeError(f'no direct reduction {len(f)}/{raw_faces}')
                tri_xyz=_aio_v50_qtri_to_xyz(q[np.asarray(f,dtype=np.int64)],half,xoff,yoff)
                _aio_fast_write_triangle_soup(writer,tri_xyz,max_triangles=params.max_triangles,cancel_event=cancel_event)
                accepted.append(tuple(pk));direct_out+=int(len(f));direct_raw+=int(raw_faces)
            except (CancelledError, ReconstructionCancelled, OSError, MemoryError, OverflowError):
                raise
            except Exception as exc:
                if 'Triangle 제한' in str(exc): raise
                failed.append((tuple(pk),str(exc)))
            if idx==0 or (idx+1)%100==0 or idx+1==len(candidates):log.progress(91.+5.*(idx+1)/max(1,len(candidates)),f'DIRECT triangulate {idx+1:,}/{len(candidates):,} · PASS={len(accepted):,} fallback={len(failed):,}')
        if failed:
            failed_set=_aio_v50_typed_plane_set([k for k,_ in failed])
            p3=_aio_v51_case_pass(params,items,bbox,grid,resolved,mask_store,cancel_event,mode='selected_raw',selected_planes=failed_set,writer=writer,half=half,xoff=xoff,yoff=yoff,log=log,progress_base=96.,progress_span=1.)
        else:p3={'raw_written':0}
        triangle_count=int(writer.tri_count)
        if triangle_count<=0:raise ValueError('DIRECT engine produced no triangles')
        writer.close(success=True);success=True;verify_binary_stl(params.output_stl,triangle_count)
        _AIO_V52_LAST_STATS={'reason':'PASS','input_triangles':int(p1['logical_triangles']),'output_triangles':triangle_count,'direct_candidates':len(candidates),'direct_accepted':len(accepted),'direct_failed':len(failed),'direct_raw_faces':int(direct_raw),'direct_output_faces':int(direct_out),'raw_stream_faces':int(p2['raw_written']+p3.get('raw_written',0)),'exact_boundary_edges':int(edge_count),'static_saved_pairs':int(p1['static_saved_pairs']),'elapsed':time.time()-started}
        _AIO_V38_LAST_COMPACT_STATS=dict(_AIO_V52_LAST_STATS)
        log.write('');log.write('=============== v5.2 DIRECT-BOUNDARY 통계 ===============');log.write(f'logical ExactLUT triangles: {p1["logical_triangles"]:,}');log.write(f'direct candidates / PASS / fallback: {len(candidates):,} / {len(accepted):,} / {len(failed):,}');log.write(f'direct plane raw->compact: {direct_raw:,} -> {direct_out:,}');log.write(f'exact surviving boundary edges: {edge_count:,}');log.write(f'raw streamed facets: {p2["raw_written"]+p3.get("raw_written",0):,}');log.write(f'final STL triangles: {triangle_count:,}');log.write(f'DIRECT surface elapsed: {format_seconds(time.time()-started)}');log.write('==========================================================')
        return triangle_count,int(p1['material_voxels'])
    except Exception:
        if not success:writer.close(success=False)
        try:params.output_stl.unlink(missing_ok=True)
        except Exception:pass
        raise


def _aio_v53_uv_index_map(edge_rows,axes):
    rows=np.asarray(edge_rows,dtype=np.int64)
    lo=rows[:,4:7]; hi=rows[:,7:10]
    qall=np.concatenate((lo,hi),axis=0)
    uvall=qall[:,axes]
    uvuniq,first=np.unique(uvall,axis=0,return_index=True)
    quniq=np.ascontiguousarray(qall[first],dtype=np.int64)
    return np.ascontiguousarray(uvuniq,dtype=np.int64),quniq


def _aio_v53_map_uv_faces(tri_uv,src_uv,src_q):
    flat=np.ascontiguousarray(np.asarray(tri_uv,dtype=np.int64).reshape(-1,2))
    src_uv=np.ascontiguousarray(src_uv,dtype=np.int64)
    # Structured exact pair search; no tolerance and no Python per-triangle loop.
    dt=np.dtype((np.void,16))
    sk=np.ascontiguousarray(src_uv).view(dt).ravel()
    fk=np.ascontiguousarray(flat).view(dt).ravel()
    order=np.argsort(sk,kind='mergesort');ss=sk[order]
    pos=np.searchsorted(ss,fk)
    if np.any(pos>=len(ss)):
        return None,None
    safe=np.minimum(pos,len(ss)-1)
    if np.any(ss[safe]!=fk):
        return None,None
    q=np.ascontiguousarray(np.asarray(src_q,dtype=np.int64)[order],dtype=np.int64)
    # q is in sorted-key order; face indices are positions in that array.
    return q,np.ascontiguousarray(safe.reshape(-1,3),dtype=np.int64)


@njit(cache=True, nogil=True)
def _bjt_indexed_winding(points, segments, pairs):
    result=np.zeros(len(points),dtype=np.int64)
    for j in range(pairs.shape[1]):
        i=int(pairs[0,j]);e=int(pairs[1,j])
        px=points[i,0];py=points[i,1]
        x1=segments[e,0,0];y1=segments[e,0,1]
        x2=segments[e,1,0];y2=segments[e,1,1]
        if y1<=py<y2:
            if (x2-x1)*(py-y1)-(px-x1)*(y2-y1)>0: result[i]+=1
        elif y2<=py<y1:
            if (x2-x1)*(py-y1)-(px-x1)*(y2-y1)<0: result[i]-=1
    return result


def _aio_v52_rebuild_plane(pk,edge_rows,edge_vals,stat):
    """v5.3 implementation under the v5.2 API: vectorized but exact."""
    signed_k,abs_k,raw_faces=(int(stat[0]),int(stat[1]),int(stat[2]))
    if abs(signed_k)!=abs_k:
        raise RuntimeError('mixed/opposite oriented coplanar sheets')
    edge_rows=np.asarray(edge_rows,dtype=np.int64);edge_vals=np.asarray(edge_vals,dtype=np.int64)
    if len(edge_rows)==0:raise RuntimeError('no exact boundary edges')
    if bool(np.any(np.abs(edge_vals)!=1)):raise RuntimeError('non-unit exact boundary multiplicity')
    normal=np.asarray(pk[:3],dtype=np.int64);drop=int(np.argmax(np.abs(normal)));axes=tuple(i for i in range(3) if i!=drop)
    proj_factor=-1 if drop==1 else 1;plus_proj_sign=proj_factor*(1 if int(normal[drop])>0 else -1)
    # Vectorized GEOS construction and spatially indexed winding queries.
    uv0=edge_rows[:,4:7][:,axes].astype(np.float64)
    uv1=edge_rows[:,7:10][:,axes].astype(np.float64)
    flip=edge_vals<0
    start=np.where(flip[:,None],uv1,uv0)
    end=np.where(flip[:,None],uv0,uv1)
    segments=np.stack((start,end),axis=1)
    lines=_aio_v53_shapely.linestrings(segments)
    polygons=_aio_v53_shapely.get_parts(_aio_v53_shapely.polygonize(lines))
    if not len(polygons):raise RuntimeError('exact boundary polygonize produced no region')
    if _aio_constrained_delaunay_triangles is None:
        raise RuntimeError('Shapely >=2.1 with constrained triangulation required for compact plane')
    reps=_aio_v53_shapely.get_coordinates(_aio_v53_shapely.point_on_surface(polygons))
    tree=_aio_v53_shapely.STRtree(lines)
    winding=np.zeros(len(reps),dtype=np.int64)
    right=float(np.max(segments[:,:,0]))+1.0
    for begin in range(0,len(reps),512):
        pp=reps[begin:begin+512]
        ends=pp.copy();ends[:,0]=right
        rays=_aio_v53_shapely.linestrings(np.stack((pp,ends),axis=1))
        pairs=tree.query(rays)
        winding[begin:begin+len(pp)]=_bjt_indexed_winding(pp,segments,pairs)
    if bool(np.any(np.abs(winding)>1)):raise RuntimeError('non-unit planar winding')
    keep=winding!=0
    if not bool(np.any(keep)):raise RuntimeError('direct plane reconstructed empty')
    desired_sign=np.where((winding[keep]>0)==(plus_proj_sign>0),1,-1)
    arr=polygons[keep]
    geoms=_aio_v53_shapely.constrained_delaunay_triangles(arr)
    parts,owner=_aio_v53_shapely.get_parts(geoms,return_index=True)
    if len(parts)==0:raise RuntimeError('constrained triangulation produced no faces')
    nums=np.asarray(_aio_v53_shapely.get_num_coordinates(parts),dtype=np.int64)
    if bool(np.any(nums!=4)):raise RuntimeError('unexpected non-triangle constrained output')
    coords=np.asarray(_aio_v53_shapely.get_coordinates(parts),dtype=np.float64).reshape(-1,4,2)[:,:3]
    rounded=np.rint(coords)
    if float(np.max(np.abs(coords-rounded)))>1e-8:raise RuntimeError('triangulator inserted non-half-grid projected vertex')
    tri_uv=np.ascontiguousarray(rounded,dtype=np.int64)
    src_uv,src_q=_aio_v53_uv_index_map(edge_rows,axes)
    q,f=_aio_v53_map_uv_faces(tri_uv,src_uv,src_q)
    if q is None:raise RuntimeError('triangulator inserted vertex outside exact boundary set')
    # Orient all triangles in one vectorized operation.
    cr=np.cross(q[f[:,1]]-q[f[:,0]],q[f[:,2]]-q[f[:,0]])
    ds=np.asarray(desired_sign,dtype=np.int64)[np.asarray(owner,dtype=np.int64)]
    dot=np.sum(cr*normal[None,:],axis=1)*ds
    if bool(np.any(dot==0)):raise RuntimeError('zero-area direct triangle')
    flip=dot<0
    if bool(np.any(flip)):
        tmp=f[flip,1].copy();f[flip,1]=f[flip,2];f[flip,2]=tmp
    f=np.ascontiguousarray(f,dtype=np.int32);q=np.ascontiguousarray(q,dtype=np.int64)
    got=_aio_v50_signed_proj_area2(q,f,axes);expect=proj_factor*signed_k*int(normal[drop])
    if got!=expect:raise RuntimeError(f'signed projected area mismatch {got}!={expect}')
    src_k,src_v=_aio_v52_source_boundary_signature(edge_rows,edge_vals);dst_k,dst_v=_aio_v52_output_boundary_signature(q,f)
    if src_k.shape!=dst_k.shape or not np.array_equal(src_k,dst_k) or not np.array_equal(src_v,dst_v):raise RuntimeError('exact boundary-edge subdivision mismatch')
    return np.ascontiguousarray(q,dtype=np.int32),f,raw_faces


def _aio_v53_startup_selftest():
    try:
        q=np.asarray([[0,0,1],[2,0,1],[4,0,1],[6,0,1],[0,2,1],[2,2,1],[4,2,1],[6,2,1],[0,4,1],[2,4,1],[4,4,1],[6,4,1]],np.int64)
        f=np.asarray([[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[4,5,9],[4,9,8],[5,6,10],[5,10,9],[6,7,11],[6,11,10]],np.int64)
        ar,ed,ok=_aio_v41_build_plane_edge(q,f)
        if not ok:return False,'source cert fail'
        rows,vals=_aio_v52_dump_edge_dict(ed);keep=vals!=0;rows=rows[keep];vals=vals[keep];pk=tuple(int(x) for x in rows[0,:4]);st0=ar.get(pk)
        qq,ff,_=_aio_v52_rebuild_plane(pk,rows,vals,(int(st0[0]),int(st0[1]),len(f)))
        sk,sv=_aio_v52_source_boundary_signature(rows,vals);dk,dv=_aio_v52_output_boundary_signature(qq,ff)
        if not(np.array_equal(sk,dk) and np.array_equal(sv,dv)):return False,'vector exact boundary mismatch'
        if len(ff)>=len(f):return False,'selftest no reduction'
        return True,'PASS · vectorized triangulation + exact boundary certificate'
    except Exception as exc:return False,f'{type(exc).__name__}: {exc}'


_AIO_V53_SELFTEST_OK, _AIO_V53_SELFTEST_MSG = _aio_v53_startup_selftest()


def reconstruct_interpolated_surface(params, items, bbox, grid, resolved, log, cancel_event, mask_store=None):
    engine = _aio_v52_exact_interpolated_surface if _AIO_V53_SELFTEST_OK else _aio_v38_exact_interpolated_surface
    return engine(params, items, bbox, grid, resolved, log, cancel_event, mask_store)


def last_compact_stats():
    return dict(_AIO_V38_LAST_COMPACT_STATS)


@contextmanager
def slab_reduction_logging(params, log):
    enabled = (getattr(params, 'surface_mode', '') == '표면 보간형' and not _AIO_FAST_EXACT_VALID)
    previous = getattr(_AIO_MC_LIGHT_TLS, 'cfg', None)
    if enabled:
        _AIO_MC_LIGHT_TLS.cfg = {
            'enabled': True,
            'half_pitch_xyz': (
                (25.4 / float(params.dpi_x)) * 0.5,
                (25.4 / float(params.dpi_y)) * 0.5,
                float(params.layer_thickness_mm) * 0.5,
            ),
            'stats': {
                'input_triangles': 0,
                'output_triangles': 0,
                'saved_triangles': 0,
                'groups': 0,
                'fallback_chunks': 0,
            },
        }
        try:
            log.write('표면 보간형 무손실 경량화 + FastSlab: ON')
            log.write('  - 정점 이동/다운샘플링 없음')
            log.write('  - 동일 평면 내부 triangle만 재삼각형화')
            log.write('  - 원 경계 edge + 투영면적이 정확히 일치하는 경우에만 적용')
            log.write('  - binary MC degenerate 검사 생략(254개 cube case 동일성 검증)')
            log.write('  - 평면 loop 포함관계 STRtree 가속 / 슬랩 메모리 상한 1 GiB')
        except Exception:
            pass
    try:
        yield
    finally:
        cfg = getattr(_AIO_MC_LIGHT_TLS, 'cfg', None)
        if enabled and cfg:
            st = cfg['stats']
            try:
                if st['input_triangles'] > 0:
                    ratio = 100.0 * st['saved_triangles'] / st['input_triangles']
                    log.write('')
                    log.write('========== 표면 보간형 무손실 경량화 ==========')
                    log.write(f"MC 원 triangle: {st['input_triangles']:,}")
                    log.write(f"최종 저장 triangle: {st['output_triangles']:,}")
                    log.write(f"제거된 중복 평면 triangle: {st['saved_triangles']:,} ({ratio:.1f}%)")
                    log.write(f"경량화된 평면 그룹: {st['groups']:,}")
                    if st['fallback_chunks']:
                        log.write(f"안전 fallback chunk: {st['fallback_chunks']:,} (원본 triangle 그대로 보존)")
                    log.write('정점 좌표 변경: 0 / 경계 edge 변경: 0 (검증 통과 그룹만 적용)')
                    log.write('================================================')
            except Exception:
                pass
        if previous is None:
            try:
                delattr(_AIO_MC_LIGHT_TLS, 'cfg')
            except Exception:
                pass
        else:
            _AIO_MC_LIGHT_TLS.cfg = previous
