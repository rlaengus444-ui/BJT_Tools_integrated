"""Find cylindrical specimens and measure their supported mesh envelope."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from bjt_vld4.scan_io import check_cancel


@dataclass(frozen=True)
class CylinderMeasurement:
    length: float
    start: np.ndarray
    end: np.ndarray
    note: str = ""


@dataclass(frozen=True)
class CylinderFit:
    basis: np.ndarray
    center: np.ndarray
    anchor: np.ndarray
    row_depth: float
    height: CylinderMeasurement | None
    diameters: tuple[CylinderMeasurement | None, ...]
    angles: np.ndarray
    directions: np.ndarray


_OUTLINE_ANGLES = np.arange(48) * (2 * np.pi / 48)
_OUTLINE_DIRECTIONS = np.column_stack((np.cos(_OUTLINE_ANGLES), np.sin(_OUTLINE_ANGLES)))


def fit_cylinder(points, faces, *, cancel=None):
    """Fit a cylinder to one welded mesh component in the given coordinate frame."""
    check_cancel(cancel)
    if len(faces) < 16:
        return None
    vertex_ids, indices = np.unique(faces, return_inverse=True)
    vertices = points[vertex_ids].astype(np.float64)
    origin = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    vertices -= origin
    sample = vertices[np.linspace(0, len(vertices) - 1, min(len(vertices), 12_000), dtype=int)]
    candidates = candidate_frames(sample, cancel)
    faces = indices.reshape(-1, 3)
    for _, basis in candidates:
        check_cancel(cancel)
        fit, cap_axis = fit_envelope(vertices, faces, origin, basis, cancel)
        if fit is not None:
            if cap_axis is not None:
                refined, _ = fit_envelope(vertices, faces, origin, axial_frame(cap_axis), cancel)
                if refined is not None and refined.height is not None and not refined.height.note:
                    return refined
            return fit
    return None


def candidate_frames(sample, cancel):
    """Derive candidate axial directions from planar patches on a small 3D hull."""
    try:
        hull = ConvexHull(sample)
    except QhullError:
        return []
    triangles = sample[hull.simplices]
    edge_a, edge_b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    areas = np.linalg.norm(np.cross(edge_a, edge_b), axis=1) / 2
    normals = hull.equations[:, :3].copy()
    dominant = np.argmax(np.abs(normals), axis=1)
    normals *= np.sign(normals[np.arange(len(normals)), dominant])[:, None]
    patches = np.round(normals * 12).astype(int)
    _, groups = np.unique(patches, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    grouped_area = np.bincount(groups, weights=areas)
    strongest = np.argsort(grouped_area)[-6:][::-1]
    weighted_normals = normals * areas[:, None]
    plane_axes = [weighted_normals[groups == index].sum(axis=0) for index in strongest]
    _, normal_axes = np.linalg.eigh(weighted_normals.T @ normals)
    axial_candidates = [np.array([0., 0., 1.]), *plane_axes, *normal_axes.T]
    seen = []
    frames = []
    centroids = triangles.mean(axis=1)
    for axis in axial_candidates:
        check_cancel(cancel)
        axis = axis / np.linalg.norm(axis)
        sign_index = 2 if abs(axis[2]) > 1e-8 else np.argmax(np.abs(axis))
        axis *= np.sign(axis[sign_index])
        if any(abs(axis @ previous) > 1 - 1e-9 for previous in seen):
            continue
        seen.append(axis)
        basis = axial_frame(axis)
        local = sample @ basis
        outline = circular_outline(local[:, :2])
        if outline is None:
            continue
        _, _, radius, spread = outline
        if spread > .18:
            continue
        lower, upper = local[:, 2].min(), local[:, 2].max()
        if upper - lower < 1e-6:
            continue
        z = centroids @ axis
        near_ends = np.minimum(z - lower, upper - z) < .05 * (upper - lower)
        axial_faces = np.abs(normals @ axis) > .999
        cap_area = areas[near_ends & axial_faces].sum() / (2 * np.pi * radius**2)
        frames.append((float(spread - .10 * min(cap_area, 1)), basis))
    return sorted(frames, key=lambda item: item[0])


def axial_frame(axis):
    x = np.array([1., 0., 0.]) if abs(axis[0]) < .95 else np.array([0., 1., 0.])
    y = np.cross(axis, x)
    y /= np.linalg.norm(y)
    return np.column_stack((np.cross(y, axis), y, axis))


def circular_outline(xy):
    try:
        hull = ConvexHull(xy)
    except QhullError:
        return None
    rim = xy[hull.vertices]
    following = np.roll(rim, -1, axis=0)
    double_area = rim[:, 0] * following[:, 1] - rim[:, 1] * following[:, 0]
    area_sum = double_area.sum()
    if area_sum <= 0:
        return None
    center = ((rim + following) * double_area[:, None]).sum(axis=0) / (3 * area_sum)
    centered = rim - center
    radii = []
    for direction in _OUTLINE_DIRECTIONS[::2]:
        hits, _ = chord_hits(centered, direction)
        if len(hits) != 2:
            return None
        radii.extend(np.abs(hits))
    lower, radius, upper = np.quantile(radii, (.1, .5, .9))
    if radius < 5e-7:
        return None
    return center, centered, radius, (upper - lower) / radius


def chord_hits(rim, direction):
    """Intersect the centerline with the projected convex polygon's edges."""
    perpendicular = np.array([-direction[1], direction[0]])
    side = rim @ perpendicular
    end_side = np.roll(side, -1)
    edges = np.flatnonzero((side < 0) != (end_side < 0))
    end = (edges + 1) % len(rim)
    fraction = side[edges] / (side[edges] - side[end])
    points = rim[edges] + fraction[:, None] * (rim[end] - rim[edges])
    hits = points @ direction
    order = np.argsort(hits)
    return hits[order], edges[order]


def angular_bins(xy, count):
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    return np.floor(angle * count / (2 * np.pi)).astype(int) % count


def fit_envelope(vertices, faces, origin, basis, cancel):
    local = vertices @ basis
    lower, upper = local[:, 2].min(), local[:, 2].max()
    extent = upper - lower
    outline = circular_outline(local[:, :2])
    if outline is None:
        return None, None
    center_xy, rim, radius, spread = outline
    if spread > .14 or extent < 1e-6:
        return None, None
    xy = local[:, :2] - center_xy
    radial = np.linalg.norm(xy, axis=1)
    if not supports_cylinder_wall(xy, local[:, 2], faces, radial, radius, lower, upper):
        return None, None
    outline = circular_outline(local[radial <= 1.12 * radius, :2])
    if outline is None:
        return None, None
    center_xy, rim, radius, spread = outline
    if spread > .14:
        return None, None
    check_cancel(cancel)
    end_planes = []
    point_z = local[:, 2]
    face_z = point_z[faces]
    for sign, end in ((-1, lower), (1, upper)):
        check_cancel(cancel)
        near_end = sign * face_z >= sign * end - .12 * extent
        candidate_faces = faces[np.count_nonzero(near_end, axis=1) >= 2]
        end_planes.append(find_end_plane(local, candidate_faces, center_xy, radius, end, extent, sign))
    (bottom, bottom_estimated, bottom_normal), (top, top_estimated, top_normal) = end_planes
    center_z = ((lower if bottom is None else bottom) + (upper if top is None else top)) / 2
    center = origin + basis @ np.r_[center_xy, center_z]
    anchor = origin + basis @ np.r_[center_xy, upper if top is None else top]
    axis = basis[:, 2]
    height = None
    if bottom is not None and top is not None and top > bottom:
        note = "끝단 경계 추정" if bottom_estimated or top_estimated else ""
        height = CylinderMeasurement(float(top - bottom), center + (bottom - center_z) * axis,
                                     center + (top - center_z) * axis, note)
    # Randomize the directions across the plane and repeat the same draws when reopened.
    rng = np.random.default_rng([len(vertices), len(faces), 0x564C4434])
    phase = rng.uniform(0, np.pi)
    offsets = np.arange(3) * (np.pi / 3) + rng.uniform(-np.pi / 18, np.pi / 18, size=3)
    angles = np.sort((phase + offsets) % np.pi)
    in_plane = np.column_stack((np.cos(angles), np.sin(angles)))
    directions = in_plane @ basis[:, :2].T
    diameters = tuple(measure_diameter(rim, radius, direction, center, world_direction)
                      for direction, world_direction in zip(in_plane, directions))
    if height is None and all(diameter is None for diameter in diameters):
        return None, None
    fit = CylinderFit(basis, center, anchor, float(np.ptp(vertices[:, 1])), height, diameters, angles, directions)
    cap_axis = matching_cap_axis(basis, bottom_normal, top_normal)
    return fit, cap_axis


def supports_cylinder_wall(xy, z, faces, radial, radius, lower, upper):
    """Require consistent exterior radii at both ends and through the middle."""
    near_wall = (radial >= .85 * radius) & (radial <= 1.12 * radius)
    sectors = angular_bins(xy[near_wall], 12)
    wall_radii = radial[near_wall]
    wall_z = z[near_wall]
    silhouette = np.zeros(12)
    np.maximum.at(silhouette, sectors, wall_radii)
    end_depth = .25 * (upper - lower)
    for end in (wall_z <= lower + end_depth, wall_z >= upper - end_depth):
        if not covers_silhouette(sectors[end], wall_radii[end], silhouette):
            return False
    mid = (lower + upper) / 2
    middle = np.abs(wall_z - mid) <= .15 * (upper - lower)
    if covers_silhouette(sectors[middle], wall_radii[middle], silhouette):
        return True
    # A sparsely tessellated wall can cross midheight without having a vertex there.
    crossed = z[faces] < mid
    crossed_faces = faces[crossed.any(axis=1) & ~crossed.all(axis=1)]
    edges = crossed_faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    crosses_plane = (z[edges[:, 0]] < mid) != (z[edges[:, 1]] < mid)
    start, end = edges[crosses_plane].T
    fraction = (mid - z[start]) / (z[end] - z[start])
    section = xy[start] + fraction[:, None] * (xy[end] - xy[start])
    section_radii = np.linalg.norm(section, axis=1)
    supported = (section_radii >= .85 * radius) & (section_radii <= 1.12 * radius)
    return covers_silhouette(angular_bins(section[supported], 12), section_radii[supported], silhouette)


def covers_silhouette(sectors, radii, silhouette):
    maxima = np.zeros(12)
    np.maximum.at(maxima, sectors, radii)
    supported = (maxima > 0) & (maxima >= .95 * silhouette)
    four_missing = np.logical_and.reduce([~np.roll(supported, offset) for offset in range(4)])
    return np.count_nonzero(supported) >= 8 and not np.any(four_missing)


def find_end_plane(local, faces, center, radius, end, height, sign):
    triangles = local[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    projected = np.abs(normals[:, 2]) / 2
    flat = (projected > 0) & (projected >= .495 * np.linalg.norm(normals, axis=1))
    tolerance = .0075 * height
    offsets = np.maximum(0, sign * (end - triangles[flat, :, 2].mean(axis=1)))
    if len(offsets):
        bins = np.floor(offsets / tolerance).astype(int)
        weights = projected[flat]
        areas = np.bincount(bins, weights=weights)
        peak = (np.argmax(areas) + .5) * tolerance
        inliers = np.abs(offsets - peak) <= tolerance
        patch_weights = weights[inliers]
        patch_area = patch_weights.sum()
        if patch_area >= .075 * np.pi * radius**2:
            patch = triangles[flat][inliers, :, :2].reshape(-1, 2)
            if np.ptp(patch, axis=0).min() >= radius:
                offset = weighted_median(offsets[inliers], patch_weights)
                plane = end - sign * offset
                if offset > tolerance:
                    rim = estimate_rim_plane(local, faces, center, radius, end, height, sign)
                    if rim is not None and sign * (rim - plane) > tolerance / 2:
                        return rim, True, None
                patch_normals = normals[flat][inliers]
                slopes = patch_normals[:, :2] / patch_normals[:, 2, None]
                slope = np.array([weighted_median(values, patch_weights) for values in slopes.T])
                coherent = np.linalg.norm(slopes - slope, axis=1) < .002
                normal = np.r_[slope, 1.] if patch_weights[coherent].sum() >= .6 * patch_area else None
                return plane, False, normal
    return estimate_rim_plane(local, faces, center, radius, end, height, sign), True, None


def weighted_median(values, weights):
    order = np.argsort(values)
    accumulated = np.cumsum(weights[order])
    middle = np.searchsorted(accumulated, accumulated[-1] / 2)
    return values[order[middle]]


def matching_cap_axis(basis, bottom, top):
    """Refine the hull axis only when the observed end planes are parallel."""
    if bottom is None or top is None or np.linalg.norm(bottom - top) > .002:
        return None
    normal = (bottom + top) / 2
    if not 1e-6 < np.linalg.norm(normal[:2]) < .02:
        return None
    return basis @ (normal / np.linalg.norm(normal))


def estimate_rim_plane(local, faces, center, radius, end, height, sign):
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    near = (sign * (end - local[edges, 2]) <= .12 * height).all(axis=1)
    edges, counts = np.unique(np.sort(edges[near], axis=1), axis=0, return_counts=True)
    boundary = local[edges[counts == 1]]
    xy = boundary[:, :, :2] - center
    radius_at_edge = np.linalg.norm(xy, axis=2)
    outer = ((radius_at_edge >= .85 * radius) & (radius_at_edge <= 1.15 * radius)).all(axis=1)
    if not np.any(outer):
        return None
    rim = boundary[outer]
    z = np.median(rim[:, :, 2])
    inliers = (np.abs(rim[:, :, 2] - z) <= .015 * height).all(axis=1)
    rim = rim[inliers]
    if not len(rim):
        return None
    coverage = angular_bins(rim[:, :, :2].reshape(-1, 2) - center, 12)
    if len(np.unique(coverage)) < 8:
        return None
    edges = np.linalg.norm(rim[:, 1, :2] - rim[:, 0, :2], axis=1)
    if edges.sum() < np.pi * radius:
        return None
    return float(np.average(rim[:, :, 2].mean(axis=1), weights=edges))


def measure_diameter(rim, radius, direction, center, world_direction):
    hits, edges = chord_hits(rim, direction)
    if len(hits) != 2 or hits[0] >= 0 or hits[1] <= 0 or np.min(np.abs(hits)) < .85 * radius:
        return None
    start, end = rim[edges], rim[(edges + 1) % len(rim)]
    cos_gap = np.einsum("ij,ij->i", start, end) / (np.linalg.norm(start, axis=1) * np.linalg.norm(end, axis=1))
    if np.any(cos_gap < .5):  # An unsupported arc over 60 degrees cannot define an endpoint.
        return None
    return CylinderMeasurement(float(hits[1] - hits[0]), center + hits[0] * world_direction,
                               center + hits[1] * world_direction)
