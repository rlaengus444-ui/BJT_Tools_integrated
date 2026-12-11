"""Cylinder fits on faceted outer walls, porous ends, and unsuitable geometry."""

from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bjt_vld4.cylinder import fit_cylinder


SIDES = 96
ANGLES = np.arange(SIDES) * (2 * np.pi / SIDES)
CIRCLE = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def bridge(first, second):
    """Triangulate between two indexed rings."""
    next_first, next_second = np.roll(first, -1), np.roll(second, -1)
    return np.column_stack((first, next_first, second, second, next_first, next_second)).reshape(-1, 3)


def tube(radius=10, inner_radius=7, height=14, *, open_bottom=False):
    rings = ((radius, 0), (radius, height), (inner_radius, 0), (inner_radius, height))
    vertices = np.vstack([np.column_stack((r * CIRCLE, np.full(SIDES, z))) for r, z in rings])
    bottom, top, inner_bottom, inner_top = np.arange(len(vertices)).reshape(4, SIDES)
    surfaces = [bridge(bottom, top), bridge(inner_top, inner_bottom), bridge(top, inner_top)]
    if not open_bottom:
        surfaces.append(bridge(inner_bottom, bottom))
    return vertices, np.vstack(surfaces)


def ring_stack(radii, heights, *, cap_rings=()):
    rings = [np.column_stack((radius * CIRCLE, np.full(SIDES, height)))
             for radius, height in zip(radii, heights)]
    indices = np.arange(len(rings) * SIDES).reshape(-1, SIDES)
    walls = [bridge(start, end) for start, end in zip(indices[:-1], indices[1:])]
    caps = []
    for ring in cap_rings:
        center = np.full(SIDES, len(rings) * SIDES + len(caps))
        caps.append(np.column_stack((indices[ring], np.roll(indices[ring], -1), center)))
    centers = [[0, 0, heights[ring]] for ring in cap_rings]
    return np.vstack([*rings, centers]), np.vstack([*walls, *caps])


@pytest.mark.parametrize('angles', [(0.8, 0.49), (np.pi / 2, 0), (.02, .01)])
def test_tilted_hollow_cylinder_uses_exterior_dimensions_and_repeatable_directions(angles):
    vertices, faces = tube()
    c, s = np.cos(angles[0]), np.sin(angles[0])
    twist = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = np.cos(angles[1]), np.sin(angles[1])
    basis = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ twist
    origin = np.array([12., -3., 20.])
    vertices = vertices @ basis.T + origin
    fit = fit_cylinder(vertices, faces)
    assert fit is not None
    assert fit.height is not None and not fit.height.note
    assert fit.height.length == pytest.approx(14, abs=1e-9)
    np.testing.assert_allclose(fit.height.start, origin, atol=1e-9)
    np.testing.assert_allclose(fit.height.end, origin + 14 * basis[:, 2], atol=1e-9)
    np.testing.assert_allclose(fit.directions @ basis[:, 2], 0, atol=1e-9)
    np.testing.assert_array_equal(fit.directions, fit_cylinder(vertices, faces).directions)
    for direction, measurement in zip(fit.directions, fit.diameters):
        assert measurement is not None
        assert measurement.length == pytest.approx(20, abs=.012)
        np.testing.assert_allclose(measurement.end - measurement.start, direction * measurement.length)
        np.testing.assert_allclose((measurement.start + measurement.end) / 2, fit.center, atol=1e-9)


def test_open_bottom_height_comes_from_visible_rim():
    vertices, faces = tube(open_bottom=True)
    fit = fit_cylinder(vertices, faces)
    assert fit is not None and fit.height is not None
    assert fit.height.length == pytest.approx(14)
    assert fit.height.note == '끝단 경계 추정'


def test_recessed_flat_surface_does_not_shorten_height_when_outer_rim_exists():
    vertices, faces = ring_stack([25, 25, 25], [0, 31, 34], cap_rings=(0, 1))
    fit = fit_cylinder(vertices, faces)
    assert fit is not None and fit.height is not None
    assert fit.height.length == pytest.approx(34)
    assert fit.height.note == '끝단 경계 추정'


def test_missing_end_plane_leaves_height_unavailable():
    vertices, faces = tube(open_bottom=True)
    for first in (0, 2 * SIDES):
        vertices[first:first + SIDES, 2] += 1.1 * np.sin(ANGLES)
    fit = fit_cylinder(vertices, faces)
    assert fit is not None and fit.height is None
    assert all(measurement is not None for measurement in fit.diameters)


@pytest.mark.parametrize('shape', ['cube', 'cone', 'sphere', 'frustum', 'hourglass', 'one-sided'])
def test_non_cylindrical_component_is_rejected(shape):
    if shape == 'cube':
        vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        faces = ConvexHull(vertices).simplices
        # Subdivide each face so the shape passes the triangle-count prefilter.
        original = len(vertices)
        vertices = np.vstack((vertices, vertices[faces].mean(axis=1)))
        center = np.arange(original, len(vertices))
        faces = np.vstack([np.column_stack((faces[:, i], faces[:, (i + 1) % 3], center)) for i in range(3)])
    elif shape == 'cone':
        bottom = np.column_stack((CIRCLE, np.zeros(SIDES)))
        vertices = np.vstack((bottom, [0, 0, 2]))
        faces = ConvexHull(vertices).simplices
    elif shape == 'sphere':
        latitudes = np.arange(1, 24) * np.pi / 24
        vertices = np.vstack([np.column_stack((np.sin(a) * CIRCLE, np.full(SIDES, np.cos(a))))
                              for a in latitudes] + [[[0, 0, -1], [0, 0, 1]]])
        faces = ConvexHull(vertices).simplices
    elif shape == 'frustum':
        vertices, faces = ring_stack([25, 22], [0, 34], cap_rings=(0, 1))
    elif shape == 'hourglass':
        vertices, faces = ring_stack([25, 15, 25], [0, 17, 34], cap_rings=(0, 2))
    else:
        angles = np.linspace(-np.pi / 2, np.pi / 2, SIDES)
        arc = 25 * np.column_stack((np.cos(angles), np.sin(angles)))
        vertices = np.vstack([np.column_stack((arc, np.full(SIDES, z))) for z in (0, 34)])
        faces = bridge(np.arange(SIDES), np.arange(SIDES, 2 * SIDES))[:-2]
    assert fit_cylinder(vertices, faces) is None
