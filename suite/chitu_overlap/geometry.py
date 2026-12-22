"""Bounded-memory solid overlap, contact and placed-mesh spacing checks.

AABB bounds certify distant pairs in large scenes. They are never presented as
measured distances: every possible failure and the closest valid pair receive
exact triangle-surface queries.
"""
from __future__ import annotations

from collections import OrderedDict
from itertools import combinations
import math
from typing import Iterable

import fcl
import manifold3d
import numpy as np
import trimesh

from .mesh import MeshObject
from .mesh_validation import (VALIDATION_FACE_CHUNK, _manifold, _stopped,
                              _strict_topology, _validate_object)

LARGE_SCENE_FACE_THRESHOLD = 1_000_000
FCL_BLOCK_FACES = 100_000
_FCL_CACHE_BYTES = 256 * 1024 * 1024
_MANIFOLD_CACHE_BYTES = 64 * 1024 * 1024


def _collision_object(mesh):
    model = fcl.BVHModel()
    model.beginModel(len(mesh.faces), len(mesh.vertices))
    model.addSubModel(np.array(mesh.vertices, dtype=np.float64, order="C", copy=True),
                      np.array(mesh.faces, dtype=np.int32, order="C", copy=True))
    model.endModel()
    return fcl.CollisionObject(model)


def _surface_distance(a, b):
    collision = fcl.CollisionResult()
    if fcl.collide(a, b, fcl.CollisionRequest(), collision) > 0:
        return 0.0, None
    result = fcl.DistanceResult()
    distance = float(fcl.distance(a, b, fcl.DistanceRequest(enable_nearest_points=True), result))
    if not math.isfinite(distance) or distance < 0:
        raise ValueError(f"Surface-distance query returned invalid value: {distance}")
    points = np.asarray(result.nearest_points, dtype=float)
    nearest = points.tolist() if points.shape == (2, 3) and np.isfinite(points).all() else None
    return distance, nearest


def _bbox_distance(a, b):
    delta = np.maximum(np.maximum(a[0] - b[1], b[0] - a[1]), 0.0)
    return float(np.linalg.norm(delta))


def _surface_upper_bound(a, b):
    # Only vertices of referenced triangles are guaranteed surface points.
    points = []
    for mesh in (a, b):
        indices = np.linspace(0, len(mesh.faces) - 1, min(128, len(mesh.faces)), dtype=np.int64)
        points.append(np.asarray(mesh.vertices[np.asarray(mesh.faces[indices]).reshape(-1)], dtype=float))
    delta = points[0][:, None, :] - points[1][None, :, :]
    squared = np.einsum("ijk,ijk->ij", delta, delta)
    i, j = np.unravel_index(np.argmin(squared), squared.shape)
    return math.sqrt(float(squared[i, j])), [points[0][i].tolist(), points[1][j].tolist()]


def _near_triangle_indices(mesh, opposite_bounds, upper_bound, margin, cancel_event):
    selected = []
    for start in range(0, len(mesh.faces), VALIDATION_FACE_CHUNK):
        if _stopped(cancel_event):
            raise InterruptedError("Inspection cancelled during surface-distance query.")
        triangle = np.asarray(mesh.vertices[np.asarray(mesh.faces[start:start + VALIDATION_FACE_CHUNK])], dtype=float)
        lo, hi = triangle.min(axis=1), triangle.max(axis=1)
        delta = np.maximum(np.maximum(opposite_bounds[0] - hi, lo - opposite_bounds[1]), 0.0)
        keep = np.einsum("ij,ij->i", delta, delta) <= (upper_bound + margin) ** 2
        if keep.any():
            selected.append(np.flatnonzero(keep).astype(np.int64) + start)
    if not selected:
        raise ValueError("No triangles satisfy the proved distance upper bound")
    return np.concatenate(selected)


def _blocks(mesh, face_indices, cancel_event):
    blocks = []
    for start in range(0, len(face_indices), FCL_BLOCK_FACES):
        if _stopped(cancel_event):
            raise InterruptedError("Inspection cancelled while partitioning triangles.")
        indices = face_indices[start:start + FCL_BLOCK_FACES]
        triangle = np.asarray(mesh.vertices[np.asarray(mesh.faces[indices])], dtype=float)
        blocks.append((indices, np.array([triangle.min(axis=(0, 1)), triangle.max(axis=(0, 1))])))
    return blocks


def _block_collision(mesh, face_indices):
    indices = np.asarray(mesh.faces[face_indices])
    used, inverse = np.unique(indices.reshape(-1), return_inverse=True)
    patch = trimesh.Trimesh(vertices=np.asarray(mesh.vertices[used]),
                            faces=inverse.reshape((-1, 3)), process=False)
    return _collision_object(patch)


def _bounded_surface_distance(a, b, bounds_a, bounds_b, cancel_event):
    upper, nearest = _surface_upper_bound(a, b)
    scale = max(1.0, float(np.max(np.abs(np.stack((bounds_a, bounds_b))))))
    margin = max(1e-9 * (1.0 + upper), float(np.spacing(scale)) * 16)
    # A closest triangle must have AABB distance to the other whole mesh's
    # AABB no greater than the true distance, itself <= the sampled upper bound.
    # Thus this crop retains skew edge/edge and triangle-interior minima too.
    ia = _near_triangle_indices(a, bounds_b, upper, margin, cancel_event)
    ib = _near_triangle_indices(b, bounds_a, upper, margin, cancel_event)
    ba, bb = _blocks(a, ia, cancel_event), _blocks(b, ib, cancel_event)
    candidates = sorted((_bbox_distance(x[1], y[1]), i, j)
                        for i, x in enumerate(ba) for j, y in enumerate(bb))
    cache = OrderedDict()
    best = upper
    queries = 0
    for lower, i, j in candidates:
        if _stopped(cancel_event):
            raise InterruptedError("Inspection cancelled during surface-distance query.")
        if lower > best + margin:
            break
        native = []
        for side, mesh, block, number in ((0, a, ba[i], i), (1, b, bb[j], j)):
            key = (side, number)
            obj = cache.pop(key) if key in cache else _block_collision(mesh, block[0])
            cache[key] = obj
            while len(cache) > 4:
                cache.popitem(last=False)
            native.append(obj)
        distance, points = _surface_distance(*native)
        queries += 1
        if distance < best:
            best, nearest = distance, points
        elif distance == best and points is not None:
            nearest = points
        if best == 0:
            break
    if not queries:
        raise ValueError("No exact surface-distance query was evaluated")
    return best, nearest


class _SmallCollisionCache:
    def __init__(self):
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, index, mesh):
        if index in self.entries:
            obj, estimate = self.entries.pop(index)
            self.entries[index] = (obj, estimate)
            return obj
        estimate = len(mesh.faces) * 600 + len(mesh.vertices) * 32
        obj = _collision_object(mesh)
        if estimate <= _FCL_CACHE_BYTES:
            while self.entries and self.bytes + estimate > _FCL_CACHE_BYTES:
                _, (_, removed) = self.entries.popitem(last=False)
                self.bytes -= removed
            self.entries[index] = (obj, estimate)
            self.bytes += estimate
        return obj


class _SmallManifoldCache:
    """Reuse nearby small solids with a conservative, bounded LRU budget."""

    def __init__(self):
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, index, mesh):
        if index in self.entries:
            solid, estimate = self.entries.pop(index)
            self.entries[index] = (solid, estimate)
            return solid
        solid = _manifold(mesh)
        estimate = len(mesh.faces) * 512 + len(mesh.vertices) * 64
        if estimate <= _MANIFOLD_CACHE_BYTES:
            while self.entries and self.bytes + estimate > _MANIFOLD_CACHE_BYTES:
                _, (_, removed) = self.entries.popitem(last=False)
                self.bytes -= removed
            self.entries[index] = (solid, estimate)
            self.bytes += estimate
        return solid


def check_overlaps(objects: Iterable[MeshObject], *, volume_tolerance=1e-6,
                   min_gap_mm=0.0, distance_tolerance_mm=1e-6,
                   cancel_event=None, progress=None) -> dict:
    """Classify all pairs without keeping scene-wide native BVHs or solids.

    Ordinary small-scene pairs retain exact distances. Large scenes and pairs
    involving a normalized CAD mesh may certify distant clear pairs with
    distance_mm=None and a separate lower bound.
    Sorted branch-and-bound still finds the exact closest valid pair and checks
    every possible gap/contact failure. Exactly provable collinear CAD seams
    may be retriangulated on a private copy; other invalid meshes remain
    inconclusive. Ordinary valid meshes do not run this preparation step.
    """
    parameters = {"volume_tolerance": float(volume_tolerance), "min_gap_mm": float(min_gap_mm),
                  "distance_tolerance_mm": float(distance_tolerance_mm)}
    for name, value in parameters.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, non-negative number")
    volume_tolerance = parameters["volume_tolerance"]
    min_gap_mm = parameters["min_gap_mm"]
    distance_tolerance_mm = parameters["distance_tolerance_mm"]
    objects = list(objects)
    stopped = lambda: _stopped(cancel_event)
    large = sum(len(obj.mesh.faces) for obj in objects if isinstance(obj.mesh, trimesh.Trimesh)) > LARGE_SCENE_FACE_THRESHOLD
    topology_cache = {}
    records = []
    for i, obj in enumerate(objects):
        if stopped():
            records.append({"index": i, "name": obj.name, "valid": False,
                            "errors": ["Inspection cancelled before mesh validation."],
                            "bounds": None, "volume": None})
        else:
            if progress:
                progress(5 + 15 * i / max(1, len(objects)), f"오브젝트 {i + 1}/{len(objects)} 메쉬 검증 중입니다.")
            record = _validate_object(i, obj, topology_cache, cancel_event)
            if (not record["valid"] and not stopped()
                    and record["errors"] == ["Mesh contains degenerate or invalid triangles."]):
                try:
                    # Keep the normal valid-mesh path unchanged. This narrow
                    # fallback proves an exact triangle partition, never a
                    # tolerance weld, guessed hole fill or native auto-repair.
                    from .seams import exact_collinear_seam_repair

                    prepared, proof = exact_collinear_seam_repair(obj.mesh, cancel_event=cancel_event)
                    prepared_record = dict(proof["ordinary_validation"])
                    if not prepared_record["valid"]:
                        raise ValueError("Prepared mesh did not pass ordinary solid validation")
                    prepared_record.update(index=i, name=obj.name,
                                           source_errors=list(record["errors"]),
                                           normalization={key: value for key, value in proof.items()
                                                          if key != "ordinary_validation"})
                    # The caller's placed objects/arrays are never replaced.
                    # Query only the separately certified, identical surface.
                    objects[i] = MeshObject(obj.name, prepared)
                    record = prepared_record
                except Exception as exc:
                    record["normalization_error"] = f"{type(exc).__name__}: {exc}"
            records.append(record)
    normalized_indices = {row["index"] for row in records if row.get("normalization")}
    pairs, candidates, attempted = [], [], set()
    total_pair_count = len(objects) * (len(objects) - 1) // 2
    for i, j in combinations(range(len(objects)), 2):
        pair = {"index_a": i, "index_b": j, "object_a": objects[i].name,
                "object_b": objects[j].name, "status": "inconclusive",
                "intersection_volume": None, "distance_mm": None, "distance_is_exact": False}
        pairs.append(pair)
        if not records[i]["valid"] or not records[j]["valid"]:
            pair["error"] = "One or both objects failed solid-mesh validation."
            if not stopped():
                attempted.add(id(pair))
        else:
            bounds_a, bounds_b = np.asarray(records[i]["bounds"]), np.asarray(records[j]["bounds"])
            lower = _bbox_distance(bounds_a, bounds_b)
            candidates.append((lower, i, j, pair, bounds_a, bounds_b))
    if large:
        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
    elif normalized_indices:
        # Preserve every ordinary pair's exact measurement and source order.
        # Newly usable CAD objects add pairs that previously went unchecked.
        # Inspect those in bound order after the ordinary exact minimum is
        # known, and certify distant ones using the existing safe bound rule.
        ordinary = [row for row in candidates
                    if row[1] not in normalized_indices and row[2] not in normalized_indices]
        prepared = [row for row in candidates
                    if row[1] in normalized_indices or row[2] in normalized_indices]
        prepared.sort(key=lambda row: (row[0], row[1], row[2]))
        candidates = ordinary + prepared
    best, best_pair = math.inf, None
    collision_cache = _SmallCollisionCache()
    solid_cache = _SmallManifoldCache() if normalized_indices else None
    for done, (lower, i, j, pair, bounds_a, bounds_b) in enumerate(candidates):
        if stopped():
            break
        if progress:
            progress(20 + 80 * done / max(1, len(candidates)), f"오브젝트 쌍 {done:,}/{len(candidates):,} 검사 중입니다.")
        if stopped():
            break
        attempted.add(id(pair))
        safe_gap = lower > distance_tolerance_mm and lower + distance_tolerance_mm >= min_gap_mm
        use_bound = large or i in normalized_indices or j in normalized_indices
        if use_bound and safe_gap and lower >= best:
            pair.update(status="clear", intersection_volume=0.0,
                        distance_lower_bound_mm=lower, method="aabb-clearance-bound")
            continue
        try:
            extents = np.minimum(bounds_a[1], bounds_b[1]) - np.maximum(bounds_a[0], bounds_b[0])
            volume = 0.0
            if np.all(extents > 0):
                if solid_cache is None:
                    a, b = _manifold(objects[i].mesh), _manifold(objects[j].mesh)
                else:
                    a, b = solid_cache.get(i, objects[i].mesh), solid_cache.get(j, objects[j].mesh)
                intersection = a ^ b
                if intersection.status() != manifold3d.Error.NoError:
                    raise ValueError(f"Intersection failed: {intersection.status()}")
                volume = float(intersection.volume())
                del intersection, a, b
                if not math.isfinite(volume) or volume < 0:
                    raise ValueError("Boolean result has invalid intersection volume")
            if volume > 0:
                distance, nearest = 0.0, None
                status = "overlap" if volume > volume_tolerance else "touching"
            else:
                if large or max(len(objects[i].mesh.faces), len(objects[j].mesh.faces)) > FCL_BLOCK_FACES:
                    distance, nearest = _bounded_surface_distance(objects[i].mesh, objects[j].mesh,
                                                                 bounds_a, bounds_b, cancel_event)
                else:
                    distance, nearest = _surface_distance(collision_cache.get(i, objects[i].mesh),
                                                         collision_cache.get(j, objects[j].mesh))
                status = ("touching" if distance <= distance_tolerance_mm else
                          "too_close" if distance + distance_tolerance_mm < min_gap_mm else "clear")
            pair.update(status=status, intersection_volume=volume, distance_mm=distance,
                        distance_is_exact=True, method="manifold64+fcl")
            if 0 < volume <= volume_tolerance:
                pair["reason"] = "Positive intersection at or below volume tolerance."
            if nearest is not None:
                pair["nearest_points_mm"] = nearest
            if distance < best:
                best, best_pair = distance, [i, j]
        except Exception as exc:
            pair["error"] = f"Geometry query failed: {type(exc).__name__}: {exc}"
    if stopped():
        # Preserve only attempted records, in source index order. Preallocated
        # but unvisited pairs must not masquerade as completed error results.
        pairs = [pair for pair in pairs if id(pair) in attempted]
    overlaps = [pair for pair in pairs if pair["status"] == "overlap"]
    violations = [pair for pair in pairs if pair["status"] in {"overlap", "touching", "too_close"}]
    complete = bool(objects) and not stopped() and all(row["valid"] for row in records) and all(pair["status"] != "inconclusive" for pair in pairs)
    valid_scope_complete = not stopped() and all(pair["status"] != "inconclusive" for pair in pairs
                                                if records[pair["index_a"]]["valid"] and records[pair["index_b"]]["valid"])
    return {"status": "violation" if violations else "clear" if complete else "inconclusive",
            "complete": complete, "overlap_found": bool(overlaps), "violation_found": bool(violations),
            "cancelled": stopped(), "total_pair_count": total_pair_count, "object_count": len(objects), **parameters,
            "processing_completed": not stopped(),
            "objects": records, "pairs": pairs, "overlaps": overlaps, "violations": violations,
            "distance_mode": "certified-clearance" if large or normalized_indices else "exact-all-pairs",
            "pair_distances_complete": not stopped() and len(pairs) == total_pair_count and all(pair["distance_mm"] is not None for pair in pairs),
            "minimum_distance_mm": best if math.isfinite(best) else None,
            "minimum_distance_pair": best_pair,
            "closest_pair_scope": "all_objects" if all(row["valid"] for row in records) else "valid_objects",
            "closest_distance_is_global": math.isfinite(best) and complete,
            "closest_distance_is_global_for_scope": math.isfinite(best) and valid_scope_complete}
