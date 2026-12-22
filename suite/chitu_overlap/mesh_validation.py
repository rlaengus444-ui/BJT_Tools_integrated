"""Solid and topology validation shared by regular input and seam repair."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import manifold3d
import numpy as np

import trimesh

VALIDATION_FACE_CHUNK = 65_536
TOPOLOGY_SORT_BYTES = 64 * 1024 * 1024
TOPOLOGY_CHECK_PAIRS = 65_536


def _stopped(event):
    return event is not None and event.is_set()


def _geometry_key(mesh):
    # Filename/digest metadata alone cannot authorize validation reuse.
    try:
        from .chitubox import native_geometry_key
        return native_geometry_key(mesh)
    except ImportError:
        return None


def _strict_topology(mesh, cancel_event=None):
    """Require exactly two oppositely directed incidences per indexed edge.

    Manifold's constructor can accept/normalize some non-manifold soups, so
    native acceptance alone must not relax the original Trimesh contract.
    One uint64 per directed edge replaces cached two-column edge arrays,
    argsorts, triangle arrays and adjacency matrices. Larger sorts are backed
    by a temporary mapping; comparisons use fixed-size chunks.

    A false watertight result returns winding=None because winding is then
    irrelevant to solid certification. It does not claim that winding passed.
    """
    vertex_count = len(mesh.vertices)
    face_count = len(mesh.faces)
    bits = max(1, (vertex_count - 1).bit_length())
    if bits > 31:
        raise ValueError("Mesh has too many indexed vertices for strict topology certification")
    edge_count = face_count * 3
    if edge_count % 2:
        return False, None
    directory = None
    keys = view = None
    try:
        if edge_count * 8 > TOPOLOGY_SORT_BYTES:
            directory = tempfile.TemporaryDirectory(prefix="BJT_topology_")
            keys = np.memmap(Path(directory.name) / "edges.bin", mode="w+",
                             dtype=np.uint64, shape=(edge_count,))
        else:
            keys = np.empty(edge_count, dtype=np.uint64)
        for start in range(0, face_count, VALIDATION_FACE_CHUNK):
            if _stopped(cancel_event):
                raise InterruptedError("Inspection cancelled during topology validation.")
            faces = np.asarray(mesh.faces[start:start + VALIDATION_FACE_CHUNK])
            target = keys[start * 3:(start + len(faces)) * 3].reshape((-1, 3))
            for column, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
                left, right = faces[:, a], faces[:, b]
                low = np.minimum(left, right).astype(np.uint64)
                high = np.maximum(left, right).astype(np.uint64)
                target[:, column] = (((low << np.uint64(bits)) | high) << np.uint64(1)) | (left < right)
        if _stopped(cancel_event):
            raise InterruptedError("Inspection cancelled before topology sorting.")
        keys.sort(kind="quicksort")
        previous = None
        winding = True
        for start in range(0, edge_count, 2 * TOPOLOGY_CHECK_PAIRS):
            if _stopped(cancel_event):
                raise InterruptedError("Inspection cancelled during topology validation.")
            view = keys[start:start + 2 * TOPOLOGY_CHECK_PAIRS]
            left, right = view[0::2], view[1::2]
            bases = left >> np.uint64(1)
            if np.any(bases != (right >> np.uint64(1))):
                return False, None
            # Merely grouping neighboring entries in pairs would accept four
            # incidences as two pairs. Distinct consecutive keys reject that.
            if (previous is not None and int(bases[0]) == previous) or np.any(bases[1:] == bases[:-1]):
                return False, None
            if np.any(np.bitwise_xor(left, right) != 1):
                winding = False
            previous = int(bases[-1])
        return True, winding
    finally:
        # Drop every view before closing/unlinking a Windows file mapping.
        view = None
        if isinstance(keys, np.memmap):
            target = left = right = None
            keys.flush()
            keys._mmap.close()
        keys = None
        if directory is not None:
            directory.cleanup()


def _validate_object(index, obj, topology_cache=None, cancel_event=None):
    record = {"index": index, "name": obj.name, "valid": False, "errors": [],
              "bounds": None, "volume": None}
    errors = record["errors"]
    mesh = obj.mesh
    if not isinstance(mesh, trimesh.Trimesh):
        errors.append("Object does not contain a triangle mesh.")
        return record
    vertices, faces = mesh.vertices, mesh.faces
    if not len(vertices) or not len(faces):
        errors.append("Mesh is empty.")
        return record
    try:
        # Trimesh's cached edges/triangles/mass properties retained ~8 GB on
        # the 1.3 GB fixture. Working arrays here have a fixed chunk size.
        for start in range(0, len(vertices), VALIDATION_FACE_CHUNK * 4):
            if _stopped(cancel_event):
                raise InterruptedError("Inspection cancelled during mesh validation.")
            if not np.isfinite(vertices[start:start + VALIDATION_FACE_CHUNK * 4]).all():
                errors.append("Mesh contains non-finite coordinates.")
                return record
        first = np.asarray(faces[:1])
        if np.any(first < 0) or np.any(first >= len(vertices)):
            errors.append("Mesh contains invalid face indices.")
            return record
        origin = np.asarray(vertices[int(first[0, 0])], dtype=float)
        lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
        volumes = []
        for start in range(0, len(faces), VALIDATION_FACE_CHUNK):
            if _stopped(cancel_event):
                raise InterruptedError("Inspection cancelled during mesh validation.")
            indices = np.asarray(faces[start:start + VALIDATION_FACE_CHUNK])
            if np.any(indices < 0) or np.any(indices >= len(vertices)):
                errors.append("Mesh contains invalid face indices.")
                return record
            triangle = np.asarray(vertices[indices], dtype=np.float64)
            lower = np.minimum(lower, triangle.min(axis=(0, 1)))
            upper = np.maximum(upper, triangle.max(axis=(0, 1)))
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                cross = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
                squared = np.einsum("ij,ij->i", cross, cross)
            if not np.isfinite(squared).all() or np.any(squared <= 0):
                errors.append("Mesh contains degenerate or invalid triangles.")
                return record
            centered = triangle - origin
            with np.errstate(over="ignore", invalid="ignore"):
                tetra = np.einsum("ij,ij->i", centered[:, 0], np.cross(centered[:, 1], centered[:, 2]))
                volumes.append(float(np.sum(tetra, dtype=np.float64) / 6.0))
        volume = math.fsum(volumes)
        record["bounds"] = [lower.tolist(), upper.tolist()]
        if math.isfinite(volume):
            record["volume"] = volume
        if not math.isfinite(volume) or volume <= 0:
            errors.append("Mesh must have finite positive volume and outward-facing faces.")
            return record
        key = _geometry_key(mesh)
        cached = topology_cache.get(key) if topology_cache is not None and key is not None else None
        if cached is None:
            try:
                watertight, winding = _strict_topology(mesh, cancel_event)
                topology_errors = []
                if not watertight:
                    topology_errors.append("Mesh is not watertight; a solid volume is required.")
                if winding is False:
                    topology_errors.append("Mesh face winding is inconsistent.")
                if not topology_errors:
                    solid = _manifold(mesh)
                    del solid
                cached = (not topology_errors, tuple(topology_errors))
            except Exception as exc:
                cached = (False, (f"Geometry backend rejected mesh: {type(exc).__name__}: {exc}",))
            if topology_cache is not None and key is not None:
                topology_cache[key] = cached
        if not cached[0]:
            errors.extend(cached[1])
    except Exception as exc:
        errors.append(f"Mesh validation failed: {type(exc).__name__}: {exc}")
    finally:
        # Base coordinates/faces are unchanged; derived properties can be
        # recomputed later by callers without retaining inspection temporaries.
        mesh._cache.clear()
    record["valid"] = not errors
    return record


def _manifold(mesh):
    # Native-loader arrays are read-only, but nanobind requires writable input.
    solid = manifold3d.Manifold(manifold3d.Mesh64(
        vert_properties=np.array(mesh.vertices, dtype=np.float64, order="C", copy=True),
        tri_verts=np.array(mesh.faces, dtype=np.uint64, order="C", copy=True)))
    if solid.status() != manifold3d.Error.NoError:
        raise ValueError(f"Manifold rejected mesh (not watertight or invalid topology): {solid.status()}")
    return solid
