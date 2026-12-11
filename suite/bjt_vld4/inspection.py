"""Find specimens and measure their centerlines."""

from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

from bjt_vld4.cylinder import CylinderFit, fit_cylinder
from bjt_vld4.scan_io import (
    STEP_SUFFIXES, ConversionError, atomic_output, check_cancel, load_step, load_stl, load_vld4,
)


AXES = ("X", "Y", "Z")
DIAMETER_AXES = ("D1", "D2", "D3")
SCAN_DIRECTIONS = {
    sign + name: vector * factor
    for name, vector in zip(AXES, np.eye(3))
    for sign, factor in (("+", 1), ("-", -1))
}


def make_reference(x_direction, z_direction):
    """Construct a right-handed frame with Z fixed and X projected perpendicular to Z."""
    directions = np.asarray((x_direction, z_direction), dtype=float)
    if directions.shape != (2, 3):
        raise ValueError("X와 Z에 각각 세 성분을 입력하세요.")
    x, z = directions
    if not np.isfinite((x, z)).all() or not np.any(x) or not np.any(z):
        raise ValueError("X와 Z에 0이 아닌 유한한 방향을 입력하세요.")
    # Normalize before the dot product to keep very large or small input safe.
    x = x / np.max(np.abs(x))
    z = z / np.max(np.abs(z))
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    size = np.linalg.norm(y)
    if size < 1e-6:
        raise ValueError("X와 Z가 평행합니다. 서로 다른 방향을 지정하세요.")
    y /= size
    return np.column_stack((np.cross(y, z), y, z))


def format_direction(vector):
    return "(" + " ".join(f"{value:.6g}" if abs(value) > 1e-10 else "0" for value in vector) + ")"


@dataclass
class Measurement:
    length: float
    start: np.ndarray
    end: np.ndarray
    note: str = ""


@dataclass
class Specimen:
    number: int
    face_ids: np.ndarray
    anchor: np.ndarray
    row_depth: float
    basis: np.ndarray
    center: np.ndarray
    triangles: np.ndarray
    base_plane: np.ndarray | None
    size: np.ndarray
    alignment: float

    def measure(self, axis, reference=None):
        axis_index = AXES.index(axis)
        world_basis = self.basis if reference is None else reference
        direction = self.basis.T @ world_basis[:, axis_index]
        triangles = self.triangles
        if reference is not None:
            triangles = triangles @ (self.basis.T @ world_basis)
        origin = np.zeros(3)
        hits = intersect_line(triangles, axis_index, origin)
        negative, positive = hits[hits < -1e-8], hits[hits > 1e-8]
        lower = negative.max() if len(negative) else None
        upper = positive.min() if len(positive) else None
        note = ""
        if (lower is None) != (upper is None):
            estimate = self.intersect_base(direction)
            if estimate is not None:
                if lower is None and estimate < 0:
                    lower = estimate
                    note = "하단 경계 추정"
                elif upper is None and estimate > 0:
                    upper = estimate
                    note = "하단 경계 추정"
        if lower is None or upper is None:
            return None
        world_direction = world_basis[:, axis_index]
        return Measurement(
            float(upper - lower), self.center + lower * world_direction,
            self.center + upper * world_direction, note,
        )

    def intersect_base(self, direction):
        if self.base_plane is None:
            return None
        x_slope, y_slope, intercept = self.base_plane
        denominator = direction[2] - x_slope * direction[0] - y_slope * direction[1]
        if abs(denominator) < 1e-8:
            return None
        parameter = intercept / denominator
        boundary_point = parameter * direction
        if np.any(np.abs(boundary_point[:2]) > 0.5 * self.size[:2]):
            return None
        return float(parameter)


@dataclass
class CylinderSpecimen:
    number: int
    face_ids: np.ndarray
    fit: CylinderFit

    @property
    def anchor(self):
        return self.fit.anchor

    @property
    def basis(self):
        return self.fit.basis

    @property
    def row_depth(self):
        return self.fit.row_depth

    @property
    def diameter(self):
        diameters = self.fit.diameters
        if any(axis is None for axis in diameters):
            return None
        return sum(axis.length for axis in diameters) / len(DIAMETER_AXES)

    def measurement_lines(self):
        return {**dict(zip(DIAMETER_AXES, self.fit.diameters)), "H": self.fit.height}

    def measurement_notes(self):
        notes = []
        if self.diameter is None:
            notes.append("지름 측정 불가")
        if self.fit.height is None:
            notes.append("높이 측정 불가")
        elif self.fit.height.note:
            notes.append(f"높이 {self.fit.height.note}")
        return notes


@dataclass
class Scan:
    source: Path
    buffers: tuple[bytes, bytes] | None
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    specimens: list[Specimen | CylinderSpecimen]


def load_scan(source, cancel=None):
    source = Path(source)
    suffix = source.suffix.lower()
    buffers = None
    if suffix == ".vld4":
        buffers = load_vld4(source, cancel)
        vertices = np.frombuffer(buffers[0], "<f4").reshape(-1, 8)[:, :3].copy()
        indices = np.frombuffer(buffers[1], "<u4")
        if indices.max() >= len(vertices):
            raise ConversionError("삼각형이 파일에 없는 정점을 참조합니다.")
        faces = indices.astype(np.int32).reshape(-1, 3)
    elif suffix == ".stl":
        vertices, faces = load_stl(source, cancel)
    elif suffix in STEP_SUFFIXES:
        vertices, faces = load_step(source, cancel)
    else:
        raise ConversionError("VLD4, STEP(.step·.stp) 또는 STL 파일을 선택하세요.")
    if not np.isfinite(vertices).all():
        raise ConversionError("메시에 유효하지 않은 좌표가 있습니다.")
    specimens = find_specimens(vertices, faces, cancel=cancel)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    magnitudes = np.linalg.norm(normal, axis=1, keepdims=True)
    np.divide(normal, magnitudes, out=normal, where=magnitudes > 0)
    return Scan(source, buffers, vertices, faces, normal, specimens)


def find_specimens(vertices, faces, *, reference=None, cancel=None):
    check_cancel(cancel)
    # Join coincident vertices for analysis to handle seams in vertex attributes.
    points, inverse = np.unique(vertices, axis=0, return_inverse=True)
    welded = inverse.reshape(-1)[faces]
    starts = welded.ravel()
    ends = welded[:, [1, 2, 0]].ravel()
    graph = coo_matrix(
        (np.ones(len(starts), dtype=bool), (starts, ends)),
        shape=(len(points), len(points)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[welded[:, 0]]
    order = np.argsort(face_labels, kind="stable")
    boundaries = np.flatnonzero(np.diff(face_labels[order])) + 1
    found = []
    if reference is not None:
        points = points @ reference
    for face_ids in np.split(order, boundaries):
        check_cancel(cancel)
        if len(face_ids) >= 8:
            component = welded[face_ids]
            part = fit_specimen(points, component, face_ids, cancel=cancel)
            if part is not None:
                if reference is not None:
                    part.basis = reference @ part.basis
                    part.center = reference @ part.center
                    part.anchor = reference @ part.anchor
                found.append(part)
            elif reference is None:
                cylinder = fit_cylinder(points, component, cancel=cancel)
                if cylinder is not None:
                    found.append(CylinderSpecimen(0, face_ids, cylinder))
    return number_specimens(found)


def fit_rectangle(xy, *, cancel=None):
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return None
    rim = xy[hull.vertices]
    vectors = np.roll(rim, -1, axis=0) - rim
    angles = (np.arctan2(vectors[:, 1], vectors[:, 0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    cos, sin = np.cos(angles), np.sin(angles)
    bases = np.stack((cos, -sin, sin, cos), axis=1).reshape(-1, 2, 2)
    # Project small batches so a dense hull does not allocate an H × H array.
    batch_size = max(1, min(64, 1_048_576 // len(rim)))
    best_area = np.inf
    best_basis = None
    for start in range(0, len(bases), batch_size):
        check_cancel(cancel)
        batch = bases[start:start + batch_size]
        areas = np.ptp(rim @ batch, axis=1).prod(axis=1)
        index = np.argmin(areas)
        if areas[index] < best_area:
            best_area = areas[index]
            best_basis = batch[index]
    if best_area <= 0 or hull.volume / best_area < 0.9:
        return None
    return best_basis


def fit_specimen(points, faces, face_ids, *, cancel=None):
    vertices = points[np.unique(faces)].astype(np.float64)
    xy_basis = fit_rectangle(vertices[:, :2], cancel=cancel)
    if xy_basis is None:
        return None
    basis = np.eye(3)
    basis[:2, :2] = xy_basis
    local_vertices = vertices @ basis
    lower, upper = local_vertices.min(axis=0), local_vertices.max(axis=0)
    size = upper - lower
    if np.any(size < 1e-6):
        return None
    midpoint = (upper + lower) / 2
    center = midpoint @ basis.T
    triangles = (points[faces] - center) @ basis
    centers = triangles.mean(axis=1)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    alignment = rectangular_surface_alignment(centers, normal, size)
    if alignment is None:
        return None
    base = estimate_base(points, faces, size, center, basis)
    anchor = center + (0, 0, size[2] / 2)
    return Specimen(0, face_ids, anchor, np.ptp(vertices[:, 1]), basis, center,
                    triangles, base, size, alignment)


def rectangular_surface_alignment(centers, normal, size):
    normal_abs = np.abs(normal)
    twice_area = np.linalg.norm(normal_abs, axis=1)
    top = (normal_abs[:, 2] >= 0.92 * twice_area) & (centers[:, 2] > 0)
    if normal_abs[top, 2].sum() < 0.9 * size[0] * size[1]:
        return None
    for axis in (0, 1):
        aligned = normal_abs[:, axis] >= 0.88 * twice_area
        minimum = 0.36 * size[1 - axis] * size[2]
        for sign in (-1, 1):
            wall = aligned & (sign * centers[:, axis] > 0.36 * size[axis])
            if normal_abs[wall, axis].sum() < minimum:
                return None
    # Area-weighted alignment of face normals to the fitted box directions.
    # A tilted part can pass both fits, so use the better-aligned box and bottom rim.
    return float(normal_abs.max(axis=1).sum() / twice_area.sum())


def estimate_base(points, faces, size, center, basis):
    """Estimate bottom Z at the center from a mostly visible lower perimeter."""
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = (points[edges[counts == 1]] - center) @ basis
    bottom_edges = boundary[(boundary[:, :, 2] < -0.33 * size[2]).all(axis=1)]
    bottom = bottom_edges.mean(axis=1)
    covered = 0
    for axis in (0, 1):
        across = 1 - axis
        for sign in (-1, 1):
            on_side = (sign * bottom_edges[:, :, axis] > 0.38 * size[axis]).all(axis=1)
            endpoints = bottom_edges[on_side, :, across]
            covered += endpoints.size > 0 and np.ptp(endpoints) >= 0.55 * size[across]
    if covered < 3:
        return None
    median = np.median(bottom[:, 2])
    residual = np.abs(bottom[:, 2] - median)
    tolerance = max(4 * np.median(residual), 0.015 * size[2])
    inliers = bottom[residual <= tolerance]
    xy = np.column_stack((inliers[:, :2], np.ones(len(inliers))))
    coefficients, _, rank, _ = np.linalg.lstsq(xy, inliers[:, 2], rcond=None)
    return coefficients if rank == 3 else np.array([0, 0, median])


def intersect_line(triangles, axis, origin):
    """Intersect an axis-aligned line with triangles via barycentric coordinates."""
    other = [index for index in range(3) if index != axis]
    a, b, c = (triangles[:, :, other] - origin[other]).transpose(1, 0, 2)
    u, v = b - a, c - a
    determinant = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    valid = np.abs(determinant) > 1e-12
    ua = np.zeros_like(determinant)
    va = np.zeros_like(determinant)
    np.divide(a[:, 1] * v[:, 0] - a[:, 0] * v[:, 1], determinant, out=ua, where=valid)
    np.divide(a[:, 0] * u[:, 1] - a[:, 1] * u[:, 0], determinant, out=va, where=valid)
    valid &= (ua >= -1e-7) & (va >= -1e-7) & (ua + va <= 1 + 1e-7)
    along = triangles[valid, :, axis]
    return along[:, 0] + ua[valid] * (along[:, 1] - along[:, 0]) + va[valid] * (along[:, 2] - along[:, 0])


def number_specimens(specimens):
    if not specimens:
        return []
    rows = []
    depth = np.median([item.row_depth for item in specimens])
    for item in sorted(specimens, key=lambda item: -item.anchor[1]):
        if not rows or rows[-1][0].anchor[1] - item.anchor[1] > depth / 2:
            rows.append([])
        rows[-1].append(item)
    ordered = [item for row in rows for item in sorted(row, key=lambda item: item.anchor[0])]
    for number, item in enumerate(ordered, 1):
        item.number = number
    return ordered


def merge_specimens(automatic, additional):
    """Prefer the better fit for a component while retaining its automatic number."""
    custom = {part.face_ids[0]: part for part in additional}
    merged = []
    for part in automatic:
        alternative = custom.pop(part.face_ids[0], None)
        if (isinstance(part, Specimen) and alternative is not None
                and alternative.alignment > part.alignment + 1e-12):
            alternative.number = part.number
            part = alternative
        merged.append(part)
    for part in custom.values():
        part.number = len(merged) + 1
        merged.append(part)
    return merged


def save_csv(destination, specimens, measurements, axes, overwrite=False, *, reference=None):
    has_cylinders = any(isinstance(item, CylinderSpecimen) for item in specimens)
    columns = [f"{axis} (mm)" for axis in axes]
    cylinder_columns = [
        "형상", "평균 지름 (mm)", "높이 (mm)", *(f"지름 {i} (mm)" for i in range(1, 4)),
        *(f"지름 {i} 방향 (스캔 XYZ)" for i in range(1, 4)), "높이 방향 (스캔 XYZ)",
    ] if has_cylinders else []
    with atomic_output(destination, overwrite, text=True) as stream:
        writer = csv.writer(stream)
        directions = [f"{axis} 방향 (스캔 XYZ)" for axis in axes]
        writer.writerow(["시편 번호", *columns, "측정 비고", "기준", *directions, *cylinder_columns])
        for item in specimens:
            if isinstance(item, CylinderSpecimen):
                fit = item.fit
                height = fit.height.length if fit.height is not None else None
                values = [item.diameter, height, *(d.length if d is not None else None for d in fit.diameters)]
                writer.writerow([
                    item.number, *[""] * len(axes), " / ".join(item.measurement_notes()),
                    "시편 자동", *[""] * len(axes), "원기둥",
                    *(f"{value:.3f}" if value is not None else "" for value in values),
                    *(format_direction(direction) for direction in fit.directions),
                    format_direction(fit.basis[:, 2]),
                ])
                continue
            records = measurements[item.number]
            values = []
            notes = []
            for axis in axes:
                value = records[axis]
                values.append(f"{value.length:.3f}" if value else "")
                if value is None or value.note:
                    notes.append(f"{axis} {value.note if value else '측정 불가'}")
            frame = item.basis if reference is None else reference
            label = "시편 자동" if reference is None else "사용자 지정"
            vectors = [format_direction(frame[:, AXES.index(axis)]) for axis in axes]
            shape = ["사각", *[""] * (len(cylinder_columns) - 1)] if has_cylinders else []
            writer.writerow([item.number, *values, " / ".join(notes), label, *vectors, *shape])
