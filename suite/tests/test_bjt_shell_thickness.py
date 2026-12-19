"""Test the production layer stack against a 3D reference built on cell corners."""
import itertools
from pathlib import Path
import sys
import threading

import numpy as np
from PIL import Image
import pytest
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from suite_loader import ToolLoader


@pytest.fixture(scope='module')
def core():
    return ToolLoader().load('bjt').lattice_core


def clearance(solid, pitch):
    # The closest points of grid-aligned boxes can always be chosen at corners.
    outside = np.zeros(tuple(n + 1 for n in solid.shape), dtype=bool)
    corners = [tuple(slice(k, k + n) for k, n in zip(offset, solid.shape))
               for offset in itertools.product((0, 1), repeat=3)]
    for corner in corners:
        outside[corner] |= ~solid
    for axis in range(3):
        np.swapaxes(outside, 0, axis)[[0, -1]] = True
    distance = distance_transform_edt(~outside, sampling=pitch)
    return np.minimum.reduce([distance[corner] for corner in corners])


def production(core, directory, solid, pitch, wall, workers, cached, cancel=None):
    dz, dy, dx = pitch
    files, seen = [], {}
    for i, mask in enumerate(solid):
        key = mask.tobytes()
        if key not in seen:
            path = directory / f'{i:04d}.png'
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
            seen[key] = path
        files.append(seen[key])
    params = core.Params(input_dir=directory, output_dir=directory / 'out',
                         dpi_x=25.4/dx, dpi_y=25.4/dy, shell_mm=wall, lattice_width_mm=.5,
                         spacing_mm=4, layer_thickness_mm=dz, threshold=127, print_is_white=True,
                         output_mode='L', background_value=0, material_value=255,
                         lattice_type='없음(쉘만)', pattern='사각', axes='xy',
                         preserve_filenames=True, overwrite=True, save_preview_every=0,
                         shell_method='고속 정밀 EDT (정밀도 고정)', workers=workers)
    z, xy, raw, (h, w) = core.compute_z_shell_masks_cached(
        files, params, cancel_event=cancel, cache_dir=directory / 'cache' if cached else None)
    try:
        def unpack(store):
            return np.stack([core.unpack_bool_mask(store[i], w) for i in range(len(files))])
        np.testing.assert_array_equal(unpack(raw), solid)
        return solid & (unpack(z) | unpack(xy))
    finally:
        for store in (raw, xy, z):
            core._close_memmap_store(store)


def notch(axes):
    solid = np.ones((29, 29, 29), bool)
    solid[tuple(slice(14) if a in axes else slice(None) for a in 'zyx')] = False
    return solid


@pytest.mark.parametrize('cached, workers', [(False, 1), (False, 2), (True, 1), (True, 3)])
@pytest.mark.parametrize('axes', ['xy', 'xz', 'xyz'])
def test_two_mm_corner(core, tmp_path, cached, workers, axes):
    solid = notch(axes)
    pitch = (.5, .5, .5)
    gap = clearance(solid, pitch)
    shell = production(core, tmp_path, solid, pitch, 2, workers, cached)
    np.testing.assert_array_equal(shell, solid & (gap < 2))
    assert gap[solid & ~shell].min() == 2
    assert shell[15, 15, -5:].tolist() == [False, True, True, True, True]


@pytest.mark.parametrize('wall', [0, .01, .3, .57, 1, 1.25])
def test_hole_and_step(core, tmp_path, wall):
    solid = np.ones((24, 25, 63), bool)
    solid[:12, 10:16, 34:39] = False
    solid[:, 8:11, 5:7] = False
    solid[12:, 14:, 55:] = False
    solid[-1] = False
    pitch = (.25, .15, .2)
    gap = clearance(solid, pitch)
    shell = production(core, tmp_path, solid, pitch, wall, 2, True)
    np.testing.assert_array_equal(shell, solid & (gap < wall - 1.e-12))


def test_cancel(core, tmp_path):
    event = threading.Event()
    event.set()
    with pytest.raises(core.CancelledError):
        production(core, tmp_path, notch('xy'), (.5, .5, .5), 2, 2, True, event)
