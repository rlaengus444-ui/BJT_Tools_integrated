"""Measure voxel-cell shell clearance and manage packed layer masks."""

from __future__ import annotations

import gc
import math
import os
import shutil
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace as _bjt_replace
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple

import numpy as np
from numba import njit
from PIL import Image
from scipy import ndimage

from layer_pixels import estimate_decode, grayscale, layer_memory, open_layer

from .common import Logger, _bjt_memory_available, _bjt_workers

if TYPE_CHECKING:
    from .lattice import Params


class CancelledError(Exception):
    pass


def check_cancel(cancel_event: threading.Event | None):
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError("작업이 사용자에 의해 중단되었습니다.")


def clamp_int(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def dpi_to_um_per_px(dpi: float) -> float:
    """
    DPI = dots per inch.
    1 inch = 25.4 mm = 25,400 um.
    um/px = 25,400 / DPI
    """
    dpi = float(dpi)
    if dpi <= 0:
        raise ValueError("DPI는 0보다 커야 합니다.")
    return 25400.0 / dpi


def dpi_to_mm_per_px(dpi: float) -> float:
    return dpi_to_um_per_px(dpi) / 1000.0


def pixel_pitch_xy(dpi_x: float, dpi_y: float) -> Tuple[float, float]:
    """
    이미지 좌표계 기준 실제 픽셀 피치.
    반환: (x_mm_per_px, y_mm_per_px)
    """
    return dpi_to_mm_per_px(dpi_x), dpi_to_mm_per_px(dpi_y)


def xy_dpi_is_equal(dpi_x: float, dpi_y: float) -> bool:
    """X/Y DPI가 실질적으로 같은지 판정한다."""
    return math.isclose(float(dpi_x), float(dpi_y), rel_tol=1e-9, abs_tol=1e-9)


def load_image_gray(path: Path, print_is_white: bool = True,
                    cancel_event: threading.Event | None = None) -> Tuple[Image.Image, np.ndarray]:
    with open_layer(path) as image:
        estimate = estimate_decode(image) + image.width * image.height
        with layer_memory(estimate, lambda: check_cancel(cancel_event)):
            gray = grayscale(image, background=0 if print_is_white else 255)
            return gray, np.asarray(gray, dtype=np.uint8)


def make_print_mask(gray_arr: np.ndarray, threshold: int, print_is_white: bool) -> np.ndarray:
    """
    프린팅 영역 mask 생성.
    print_is_white=True: threshold 이상을 프린팅 영역으로 판단.
    print_is_white=False: threshold 이하를 프린팅 영역으로 판단.
    """
    t = clamp_int(threshold, 0, 255)
    if print_is_white:
        return gray_arr >= t
    return gray_arr <= t


def pack_bool_mask(mask: np.ndarray) -> np.ndarray:
    """bool mask를 행 방향 bit-pack하여 메모리를 약 1/8로 줄인다."""
    if mask.dtype != np.bool_:
        mask = mask.astype(bool, copy=False)
    return np.packbits(mask, axis=1)


def unpack_bool_mask(packed: np.ndarray, width: int) -> np.ndarray:
    """pack_bool_mask() 결과를 원래 폭의 bool mask로 복원한다."""
    return np.unpackbits(packed, axis=1, count=int(width)).astype(bool, copy=False)


@njit(cache=True, nogil=True)
def _edt_1d_squared_into(
    f: np.ndarray,
    n: int,
    d: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
) -> None:
    """Felzenszwalb-Huttenlocher 1D squared EDT into reusable buffers."""
    k = 0
    v[0] = 0
    z[0] = -1.0e300
    z[1] = 1.0e300
    for q in range(1, n):
        vk = v[k]
        sep = ((f[q] + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk))
        while k > 0 and sep <= z[k]:
            k -= 1
            vk = v[k]
            sep = ((f[q] + q * q) - (f[vk] + vk * vk)) / (2.0 * (q - vk))
        k += 1
        v[k] = q
        z[k] = sep
        z[k + 1] = 1.0e300
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        delta = q - v[k]
        d[q] = delta * delta + f[v[k]]


@njit(cache=True, nogil=True)
def _edt_2d_squared_isotropic_into(
    seeds: np.ndarray,
    tmp: np.ndarray,
    out2: np.ndarray,
    f: np.ndarray,
    d: np.ndarray,
    v: np.ndarray,
    z: np.ndarray,
) -> None:
    """할당 없는 exact 2D squared EDT. tmp/out2 top-left 영역에 기록."""
    h, w = seeds.shape
    inf = 1.0e20
    for y in range(h):
        has_seed = False
        for x in range(w):
            if seeds[y, x]:
                f[x] = 0.0
                has_seed = True
            else:
                f[x] = inf
        if has_seed:
            _edt_1d_squared_into(f, w, d, v, z)
            for x in range(w):
                tmp[y, x] = d[x]
        else:
            for x in range(w):
                tmp[y, x] = inf
    for x in range(w):
        for y in range(h):
            f[y] = tmp[y, x]
        _edt_1d_squared_into(f, h, d, v, z)
        for y in range(h):
            out2[y, x] = d[y]


_EDT_THREAD_LOCAL = threading.local()


def _get_thread_edt_workspace(h: int, w: int):
    """스레드별 exact EDT workspace를 재사용한다.

    각 수평 표면의 거리변환은 서로 독립이므로 workspace까지 thread-local로 두면
    전역 lock 없이 안전하게 병렬 계산할 수 있다. 계산식과 float32 변환 순서는
    기존 정밀 경로와 동일하다.
    """
    ws = getattr(_EDT_THREAD_LOCAL, "workspace", None)
    need_h = int(h)
    need_w = int(w)
    need_n = max(need_h, need_w)
    if ws is None or ws[0].shape[0] < need_h or ws[0].shape[1] < need_w or ws[3].shape[0] < need_n:
        old_h = 0 if ws is None else ws[0].shape[0]
        old_w = 0 if ws is None else ws[0].shape[1]
        old_n = 0 if ws is None else ws[3].shape[0]
        new_h = max(need_h, old_h)
        new_w = max(need_w, old_w)
        new_n = max(need_n, old_n)
        ws = (
            np.empty((new_h, new_w), dtype=np.float64),  # tmp
            np.empty((new_h, new_w), dtype=np.float64),  # out2
            np.empty((new_h, new_w), dtype=np.float32),  # dist32
            np.empty(new_n, dtype=np.float64),           # f
            np.empty(new_n, dtype=np.float64),           # d
            np.empty(new_n, dtype=np.int64),             # v
            np.empty(new_n + 1, dtype=np.float64),       # z
        )
        _EDT_THREAD_LOCAL.workspace = ws
    return ws


def _surface_distance_crop(
    surface: np.ndarray,
    max_radius_mm: float,
    dpi_x: float,
    dpi_y: float,
) -> Tuple[np.ndarray | None, Tuple[int, int, int, int]]:
    """
    수평 표면 footprint까지의 XY 물리 거리(mm)를 필요한 bbox 안에서만 계산한다.

    전체 5512x5512 캔버스에 EDT를 매번 수행하면 매우 느리고 메모리 사용량도 크므로,
    표면 bbox를 shell 반경만큼 확장한 crop에 대해서만 계산한다.

    반환 bbox는 (y0, y1, x0, x1), y1/x1은 exclusive이다.
    """
    if not np.any(surface):
        return None, (0, 0, 0, 0)

    h, w = surface.shape
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    pad_x = int(math.ceil(float(max_radius_mm) / x_mm_per_px)) + 2
    pad_y = int(math.ceil(float(max_radius_mm) / y_mm_per_px)) + 2

    rows = np.flatnonzero(np.any(surface, axis=1))
    cols = np.flatnonzero(np.any(surface, axis=0))
    y0 = max(0, int(rows[0]) - pad_y)
    y1 = min(h, int(rows[-1]) + 1 + pad_y)
    x0 = max(0, int(cols[0]) - pad_x)
    x1 = min(w, int(cols[-1]) + 1 + pad_x)

    # packed mask에 직접 OR할 수 있도록 X 범위를 byte 경계에 맞춘다.
    # 이렇게 하면 매 기여층마다 5512px 전체 행을 unpack/repack하지 않아도 된다.
    x0 = (x0 // 8) * 8
    x1 = min(w, ((x1 + 7) // 8) * 8)

    crop = surface[y0:y1, x0:x1]
    # surface=True 위치가 거리 0인 exact EDT. 반복 OpenCV 호출 deadlock을 피하는 안정 경로.
    dist_xy_mm = _distance_to_surface_mm_stable(crop, dpi_x, dpi_y)
    return dist_xy_mm, (y0, y1, x0, x1)


def _or_crop_into_packed_mask(
    packed: np.ndarray,
    width: int,
    crop_mask: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> np.ndarray:
    """
    packed full-size mask에 bool crop을 byte 단위로 직접 OR한다.

    bbox의 x0는 _surface_distance_crop()에서 8픽셀 경계에 맞춰진다.
    따라서 전체 행을 unpack/repack하지 않고 crop만 packbits한 뒤 대상 byte에
    바로 OR할 수 있다. 대형 캔버스와 20-layer 전파에서 가장 큰 병목을 제거한다.
    """
    if crop_mask is None or not np.any(crop_mask):
        return packed

    y0, y1, x0, x1 = bbox
    if not (0 <= y0 <= y1 <= packed.shape[0] and 0 <= x0 <= x1 <= int(width)):
        raise ValueError("packed shell crop bbox가 유효하지 않습니다.")
    if x0 % 8 != 0:
        raise ValueError("packed shell crop x0는 8픽셀 경계여야 합니다.")

    byte0 = x0 // 8
    byte1 = (x1 + 7) // 8
    crop_packed = np.packbits(np.asarray(crop_mask, dtype=bool), axis=1)
    expected = byte1 - byte0
    if crop_packed.shape[1] != expected:
        # x1이 이미지 끝에서 byte 경계가 아닐 때 packbits의 zero padding을 이용한다.
        if crop_packed.shape[1] < expected:
            crop_packed = np.pad(
                crop_packed,
                ((0, 0), (0, expected - crop_packed.shape[1])),
                mode="constant",
            )
        else:
            crop_packed = crop_packed[:, :expected]

    packed[y0:y1, byte0:byte1] |= crop_packed
    return packed


def _load_mask_and_xy_shell_worker(
    index: int,
    src: Path,
    params: Params,
    cancel_event: threading.Event | None = None,
) -> Tuple[int, Tuple[int, int], np.ndarray, np.ndarray]:
    """한 레이어를 한 번만 디코딩해 material/XY shell을 함께 bit-pack한다.

    계산식은 기존 순차 경로와 완전히 동일하다. 차이는 독립 레이어를 병렬 처리하고,
    이후 수평 shell 및 최종 격자 단계에서 같은 material mask를 재사용한다는 점뿐이다.
    """
    _, arr = load_image_gray(src, params.print_is_white, cancel_event)
    mask = make_print_mask(arr, params.threshold, params.print_is_white)
    shell_xy, _ = make_shell_and_interior(
        mask,
        params.shell_mm,
        params.dpi_x,
        params.dpi_y,
        params.shell_method,
    )
    return index, mask.shape, pack_bool_mask(mask), pack_bool_mask(shell_xy)


def _apply_surface_contributions(
    z_shells_packed,
    contributions: List[Tuple[int, int, int, int, np.ndarray]],
) -> None:
    """worker가 계산한 packed crop을 main thread에서만 OR한다."""
    for target, y0, y1, byte0, packed_crop in contributions:
        byte1 = byte0 + packed_crop.shape[1]
        z_shells_packed[target][y0:y1, byte0:byte1] |= packed_crop


def _compute_horizontal_shell_parallel(
    raw_packed,
    z_shells_packed,
    params: Params,
    width: int,
    n_layers: int,
    log: Logger | None,
    cancel_event: threading.Event | None,
) -> None:
    """수평 표면 EDT를 bounded 병렬 처리한다.

    각 surface의 거리장/기여 mask는 독립적으로 계산하고, 최종 packed stack OR만
    main thread에서 수행한다. OR은 결합/교환법칙을 만족하므로 기존 순차 계산과
    bit 단위로 동일하다. pending 수를 제한해 RAM 사용량도 제한한다.
    """
    workers = max(1, min(int(params.workers), 4, int(n_layers)))
    if workers <= 1:
        prev_mask = unpack_bool_mask(raw_packed[0], width)
        _propagate_horizontal_surface_shell(
            z_shells_packed, prev_mask, 0, +1, params, width, cancel_event,
        )
        for upper_idx in range(1, n_layers):
            check_cancel(cancel_event)
            curr_mask = unpack_bool_mask(raw_packed[upper_idx], width)
            lower_idx = upper_idx - 1
            _propagate_horizontal_surface_shell(
                z_shells_packed, prev_mask & ~curr_mask,
                lower_idx, -1, params, width, cancel_event,
            )
            _propagate_horizontal_surface_shell(
                z_shells_packed, curr_mask & ~prev_mask,
                upper_idx, +1, params, width, cancel_event,
            )
            prev_mask = curr_mask
            if log is not None and (upper_idx % 25 == 0 or upper_idx == n_layers - 1):
                log.write(f"수평 전이 shell 계산: {upper_idx:,}/{n_layers-1:,}")
        _propagate_horizontal_surface_shell(
            z_shells_packed, prev_mask, n_layers - 1, -1, params, width, cancel_event,
        )
        return

    max_pending = max(workers * 2, workers)
    pending = set()
    submitted_surfaces = 0
    completed_surfaces = 0

    def submit_surface(executor, surface, start_layer, direction):
        nonlocal submitted_surfaces
        if surface is None or not np.any(surface):
            return
        # prev/curr 임시 배열과 분리하여 worker가 안전하게 소유한다.
        owned = np.ascontiguousarray(surface, dtype=bool)
        fut = executor.submit(
            _surface_shell_contributions_packed,
            owned, start_layer, direction, params, width, n_layers, cancel_event,
        )
        pending.add(fut)
        submitted_surfaces += 1

    def collect_done(block: bool):
        nonlocal completed_surfaces
        if not pending:
            return
        done, _ = wait(
            pending,
            return_when=FIRST_COMPLETED if block else FIRST_COMPLETED,
            timeout=None if block else 0.0,
        )
        for fut in done:
            pending.remove(fut)
            _apply_surface_contributions(z_shells_packed, fut.result())
            completed_surfaces += 1

    with ThreadPoolExecutor(max_workers=workers) as ex:
        prev_mask = unpack_bool_mask(raw_packed[0], width)
        submit_surface(ex, prev_mask, 0, +1)
        for upper_idx in range(1, n_layers):
            check_cancel(cancel_event)
            curr_mask = unpack_bool_mask(raw_packed[upper_idx], width)
            submit_surface(ex, prev_mask & ~curr_mask, upper_idx - 1, -1)
            submit_surface(ex, curr_mask & ~prev_mask, upper_idx, +1)
            prev_mask = curr_mask

            while len(pending) >= max_pending:
                check_cancel(cancel_event)
                collect_done(True)
            collect_done(False)
            if log is not None and (upper_idx % 25 == 0 or upper_idx == n_layers - 1):
                log.write(
                    f"수평 전이 shell 계산: {upper_idx:,}/{n_layers-1:,} "
                    f"(병렬 EDT {workers}개)"
                )

        submit_surface(ex, prev_mask, n_layers - 1, -1)
        while pending:
            check_cancel(cancel_event)
            collect_done(True)

    if log is not None:
        log.write(f"수평 surface 완료: {completed_surfaces:,}/{submitted_surfaces:,}")


def _close_memmap(store) -> None:
    """Windows에서도 backing file을 즉시 삭제할 수 있도록 memmap handle을 닫는다."""
    if not isinstance(store, np.memmap):
        return
    try:
        store.flush()
    except Exception:
        pass
    mmap_handle = getattr(store, "_mmap", None)
    if mmap_handle is not None:
        try:
            if not getattr(mmap_handle, "closed", False):
                mmap_handle.close()
        except Exception:
            pass


class _AliasPackedStore:
    def __init__(self, data, layer_to_unique):
        self.data = data
        self.layer_to_unique = np.asarray(layer_to_unique, dtype=np.int32)
    def __len__(self):
        return int(len(self.layer_to_unique))
    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.data[int(self.layer_to_unique[int(idx)])]
        inds = np.asarray(self.layer_to_unique[idx], dtype=np.int64)
        return self.data[inds]
    def flush(self):
        try: self.data.flush()
        except Exception: pass
    def close(self):
        try: self.data.flush()
        except Exception: pass
        mm = getattr(self.data, '_mmap', None)
        if mm is not None:
            try:
                if not getattr(mm, 'closed', False): mm.close()
            except Exception: pass


def _close_memmap_store(store):
    if isinstance(store, _AliasPackedStore):
        store.close(); return
    return _close_memmap(store)


def _file_identity(path):
    st=os.stat(path,follow_symlinks=True)
    if not st.st_ino:return ('path',str(Path(path).resolve()),st.st_size)
    return (int(st.st_dev),int(st.st_ino),int(st.st_size),int(st.st_mtime_ns))


def _allocate_z_shell(shape, cache_dir):
    size=math.prod(shape)
    if cache_dir is not None and size>min(512*1024**2,int(_bjt_memory_available()*0.12)):
        folder=Path(cache_dir);folder.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(folder).free<size+256*1024**2:
            raise OSError('Z shell 캐시를 저장할 디스크 공간이 부족합니다.')
        return np.memmap(folder/'z_shell.pack',dtype=np.uint8,mode='w+',shape=shape)
    return np.zeros(shape,dtype=np.uint8)


# The shell is measured between whole voxel cells, not their centres.
# Along one axis the empty gap between cells i and j is
# max(abs(i-j)-1, 0) * pitch. A one-cell expansion before the Euclidean
# distance transform implements this independently for both in-plane axes.


def _distance_to_surface_mm_stable(seeds, dpi_x, dpi_y):
    dx, dy = pixel_pitch_xy(dpi_x, dpi_y)
    if dx != dy:
        return ndimage.distance_transform_edt(~seeds, sampling=(dy, dx))
    h, w = seeds.shape
    tmp, squared, _, f, d, v, z = _get_thread_edt_workspace(h, w)
    _edt_2d_squared_isotropic_into(seeds, tmp, squared, f, d, v, z)
    # Use float64 through the final comparison so a whole-pitch wall
    # does not acquire another layer through float32 rounding.
    distance = np.sqrt(squared[:h, :w])
    distance *= dx
    return distance


def make_shell_and_interior(mask, shell_mm, dpi_x, dpi_y, shell_method="고속 정밀 EDT (정밀도 고정)"):
    if shell_mm <= 0:
        return np.zeros_like(mask, dtype=bool), mask.copy()
    # Empty space includes the area beyond a tightly cropped image.
    seeds = ndimage.maximum_filter(~mask, size=3, mode="constant", cval=1)
    gap = _distance_to_surface_mm_stable(seeds, dpi_x, dpi_y)
    wall = float(shell_mm)
    shell = mask & (gap < wall - 8 * math.ulp(wall))
    return shell, mask & ~shell


def _surface_shell_contributions_packed(surface, start_layer_zero_based, direction, params,
                           width, n_layers, cancel_event=None):
    wall = float(params.shell_mm)
    dz = float(params.layer_thickness_mm)
    if wall <= 0 or dz <= 0 or not surface.any():
        return []
    check_cancel(cancel_event)
    # Across a step the surface lies on the layer face. The first cell
    # touches it, so its Z gap is zero. Retain a spherical offset at notches.
    seeds = ndimage.maximum_filter(surface, size=3, mode="constant", cval=0)
    gap, (y0, y1, x0, _) = _surface_distance_crop(
        seeds, wall, params.dpi_x, params.dpi_y)
    limit = wall - 8 * math.ulp(wall)
    contributions = []
    for step in range(min(n_layers, math.ceil(wall / dz))):
        check_cancel(cancel_event)
        target = start_layer_zero_based + direction * step
        height = step * dz
        if not 0 <= target < n_layers or height >= limit:
            break
        radius = math.sqrt((limit - height) * (limit + height))
        packed = np.packbits(gap < radius, axis=1)
        contributions.append((target, y0, y1, x0 // 8, packed))
    return contributions


def _propagate_horizontal_surface_shell(z_shells_packed, surface, start_layer_zero_based, direction,
                       params, width, cancel_event=None):
    contributions = _surface_shell_contributions_packed(
        surface, start_layer_zero_based, direction, params, width, len(z_shells_packed), cancel_event)
    _apply_surface_contributions(z_shells_packed, contributions)


def precise_edt_backend_name(dpi_x, dpi_y):
    return "Numba cell EDT" if dpi_x == dpi_y else "SciPy anisotropic cell EDT"


def _compute_z_shell_masks_base(
    images: List[Path],
    params: Params,
    log: Logger | None = None,
    cancel_event: threading.Event | None = None,
    cache_dir: Path | None = None,
) -> Tuple[Sequence[np.ndarray], Sequence[np.ndarray], Sequence[np.ndarray], Tuple[int, int]]:
    """정밀 3D shell과 원본 material mask를 한 번의 이미지 디코딩으로 계산한다.

    반환
    ----
    (z_shells_packed, xy_shells_packed, material_masks_packed, (height, width))

    정밀도
    ------
    기존 compute_z_shell_masks와 같은 EDT, 같은 임계값, 같은 Z 전파식을 사용한다.
    이미지 읽기 횟수와 작업 배치만 최적화하므로 출력 bit mask는 동일하다.
    """
    if not images:
        return [], [], [], (0, 0)

    with open_layer(images[0]) as im:
        first_w, first_h = im.size

    empty_packed = pack_bool_mask(np.zeros((first_h, first_w), dtype=bool))
    if params.shell_mm <= 0 or params.layer_thickness_mm <= 0:
        n = len(images)
        shape = (n, first_h, (first_w + 7)//8)
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True,exist_ok=True)
            material = np.memmap(Path(cache_dir)/'material.pack',dtype=np.uint8,mode='w+',shape=shape)
        else:
            material = np.empty(shape,dtype=np.uint8)
        try:
            for i, src in enumerate(images):
                check_cancel(cancel_event)
                _, arr = load_image_gray(src, params.print_is_white, cancel_event)
                mask = make_print_mask(arr, params.threshold, params.print_is_white)
                if mask.shape != (first_h,first_w):
                    raise ValueError('모든 layer의 캔버스 크기가 같아야 합니다.')
                material[i] = pack_bool_mask(mask)
            zeros = np.broadcast_to(empty_packed, shape)
            return zeros, zeros, material, (first_h,first_w)
        except BaseException:
            _close_memmap_store(material)
            raise

    if log is not None:
        log.write(
            f"3D 표면 shell 계산: shell {params.shell_mm:g} mm, "
            f"layer {params.layer_thickness_mm:g} mm"
        )
        log.write("수평 전이 shell: sqrt(d_xy^2 + d_z^2) <= shell 기준 (반 픽셀 보정 없음)")
        log.write("shell mask/material mask 저장: bit-pack 사용")
        log.write("고속 경로: 각 이미지를 1회만 디코딩하고 XY shell을 병렬 계산")
        if xy_dpi_is_equal(params.dpi_x, params.dpi_y):
            log.write("수평 shell EDT: Numba exact linear EDT (OpenCV PRECISE 동일 거리, 반복 호출 안정화)")

    n = len(images)
    bytes_per_row = (first_w + 7) // 8
    use_memmap = cache_dir is not None
    if use_memmap:
        assert cache_dir is not None
        cache_dir.mkdir(parents=True, exist_ok=True)
        material_masks_packed = np.memmap(
            cache_dir / "material.pack", dtype=np.uint8, mode="w+",
            shape=(n, first_h, bytes_per_row),
        )
        xy_shells_packed = np.memmap(
            cache_dir / "xy_shell.pack", dtype=np.uint8, mode="w+",
            shape=(n, first_h, bytes_per_row),
        )
        material_masks_packed[:] = 0
        xy_shells_packed[:] = 0
        if log is not None:
            each = n * first_h * bytes_per_row
            log.write(f"대형 stack 저메모리 캐시: material/XY/Z 각 {each/1024/1024:.1f} MB (디스크 memmap)")
    else:
        xy_shells_packed = [None] * n
        material_masks_packed = [None] * n
    shape_hw: Tuple[int, int] | None = None

    # OpenCV precise EDT 자체도 내부 병렬화를 사용하므로 과도한 중첩을 피한다.
    shell_workers = max(1, min(int(params.workers), 4, n))
    max_pending = max(shell_workers * 2, shell_workers)
    next_submit = 0
    next_collect = 0
    pending: Dict[int, object] = {}

    if shell_workers == 1:
        for idx, src in enumerate(images):
            check_cancel(cancel_event)
            _, shape, packed_mask, packed_shell = _load_mask_and_xy_shell_worker(idx, src, params, cancel_event)
            if shape_hw is None:
                shape_hw = shape
            elif shape != shape_hw:
                raise ValueError("3D shell 계산 중 layer 이미지 크기가 서로 다릅니다.")
            material_masks_packed[idx] = packed_mask
            xy_shells_packed[idx] = packed_shell
            if log is not None and ((idx + 1) % 25 == 0 or idx + 1 == n):
                log.write(f"XY shell 계산: {idx + 1:,}/{n:,}")
    else:
        with ThreadPoolExecutor(max_workers=shell_workers) as ex:
            while next_collect < n:
                check_cancel(cancel_event)
                while next_submit < n and len(pending) < max_pending:
                    idx = next_submit
                    pending[idx] = ex.submit(_load_mask_and_xy_shell_worker, idx, images[idx], params, cancel_event)
                    next_submit += 1
                fut = pending.pop(next_collect)
                idx, shape, packed_mask, packed_shell = fut.result()
                if shape_hw is None:
                    shape_hw = shape
                elif shape != shape_hw:
                    raise ValueError("3D shell 계산 중 layer 이미지 크기가 서로 다릅니다.")
                material_masks_packed[idx] = packed_mask
                xy_shells_packed[idx] = packed_shell
                next_collect += 1
                if log is not None and (next_collect % 25 == 0 or next_collect == n):
                    log.write(f"XY shell 계산: {next_collect:,}/{n:,}")

    assert shape_hw is not None
    h, w = shape_hw
    if use_memmap:
        material_masks_packed.flush()
        xy_shells_packed.flush()
        raw_packed = material_masks_packed
        xy_packed = xy_shells_packed
        # Z shell은 전이마다 여러 layer에 무작위 OR 쓰기가 발생한다.
        # 디스크 memmap은 page-fault로 급격히 느려지므로 1/8 bit-pack 배열만 RAM에 둔다.
        # raw/XY 두 stack은 디스크에 있으므로 전체 메모리는 낮게 유지된다.
        z_shells_packed = _allocate_z_shell((n,h,bytes_per_row), cache_dir)
    else:
        raw_packed = [x for x in material_masks_packed if x is not None]
        xy_packed = [x for x in xy_shells_packed if x is not None]
        if len(raw_packed) != n or len(xy_packed) != n:
            raise RuntimeError("shell/material mask 사전 계산 결과가 누락되었습니다.")
        z_shells_packed = [empty_packed.copy() for _ in images]

    _compute_horizontal_shell_parallel(
        raw_packed, z_shells_packed, params, w, n, log, cancel_event,
    )

    if isinstance(z_shells_packed, np.memmap):
        z_shells_packed.flush()
    return z_shells_packed, xy_packed, raw_packed, shape_hw


def compute_z_shell_masks_cached(images,params,log=None,cancel_event=None,cache_dir=None):
    """Bound unique-mask jobs for the cell-distance shell and horizontal caps."""
    if not images:return [],[],[],(0,0)
    with open_layer(images[0]) as im:w,h=im.size
    workers=_bjt_workers(min(4,params.workers),w*h,64)
    params=_bjt_replace(params,workers=workers)
    if params.shell_mm<=0:
        return _compute_z_shell_masks_base(images,params,log,cancel_event,cache_dir)
    if cache_dir is None:
        return _compute_z_shell_masks_base(images,params,log,cancel_event,cache_dir)
    if log is not None:
        log.write(f"쉘 {params.shell_mm:g} mm · 복셀 경계 간 최단거리 기준, 모서리와 단차 포함")
    ids=[_file_identity(p) for p in images]
    lookup={};representatives=[];mapping=[]
    for i,key in enumerate(ids):
        if key not in lookup:lookup[key]=len(representatives);representatives.append(i)
        mapping.append(lookup[key])
    # Use the same bounded path for both aliased and non-aliased stacks.
    n=len(images);u=len(representatives);bpr=(w+7)//8
    folder=Path(cache_dir);folder.mkdir(parents=True,exist_ok=True)
    needed=2*u*h*bpr+n*h*bpr
    if shutil.disk_usage(folder).free<needed+256*1024**2:raise OSError('material/XY/Z 캐시 디스크 공간이 부족합니다.')
    mat=xy=z=None
    try:
        mat=np.memmap(folder/'material_unique.pack',np.uint8,'w+',shape=(u,h,bpr))
        xy=np.memmap(folder/'xy_shell_unique.pack',np.uint8,'w+',shape=(u,h,bpr))
        def job(ui):
            check_cancel(cancel_event)
            index = representatives[ui]
            return ui, _load_mask_and_xy_shell_worker(index, images[index], params, cancel_event)
        next_i=0;pending={}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done in range(u):
                check_cancel(cancel_event)
                while next_i<u and len(pending)<workers:
                    pending[next_i]=pool.submit(job,next_i);next_i+=1
                ui,(_,shape,pm,ps)=pending.pop(done).result()
                if shape!=(h,w):raise ValueError('모든 레이어의 이미지 크기는 같아야 합니다.')
                mat[ui]=pm;xy[ui]=ps
                if log is not None and (done%25==0 or done+1==u):log.progress(20.*(done+1)/u,f'XY shell {done+1:,}/{u:,} · workers={workers}')
        mat.flush();xy.flush()
        raw_alias=_AliasPackedStore(mat,mapping);xy_alias=_AliasPackedStore(xy,mapping)
        z=_allocate_z_shell((n,h,bpr),folder)
        _compute_cached_horizontal_shell(raw_alias,z,params,w,n,log,cancel_event)
        return z,xy_alias,raw_alias,(h,w)
    except BaseException:
        for store in (mat,xy,z):_close_memmap_store(store)
        raise


def _compute_cached_horizontal_shell(raw,z,params,width,n,log,cancel):
    # A bounded queue retains at most one contribution list per worker.
    workers=_bjt_workers(min(4,params.workers),raw[0].shape[0]*width,
                         56+max(1,int(params.shell_mm/params.layer_thickness_mm))/8)
    from concurrent.futures import wait,FIRST_COMPLETED
    pending=set();prev_pack=np.asarray(raw[0]);prev=unpack_bool_mask(prev_pack,width)
    def collect(block):
        if not pending:return
        done,_=wait(pending,timeout=None if block else 0,return_when=FIRST_COMPLETED)
        for f in done:
            pending.remove(f);_apply_surface_contributions(z,f.result())
    def submit(pool,surface,start,direction):
        if not np.any(surface):return
        while len(pending)>=workers:
            check_cancel(cancel);collect(True)
        pending.add(pool.submit(_surface_shell_contributions_packed,surface,start,direction,params,width,n,cancel))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        submit(pool,prev,0,1)
        for i in range(1,n):
            check_cancel(cancel)
            curr_pack=np.asarray(raw[i])
            if np.array_equal(prev_pack,curr_pack):continue
            curr=unpack_bool_mask(curr_pack,width)
            submit(pool,prev & ~curr,i-1,-1);submit(pool,curr & ~prev,i,1)
            prev=curr;prev_pack=curr_pack;collect(False)
            if log is not None and i%25==0:log.progress(20.+20.*i/n,f'Z shell {i:,}/{n:,}')
        submit(pool,prev,n-1,-1)
        while pending:check_cancel(cancel);collect(True)


def compute_z_shell_masks(
    images: List[Path],
    params: Params,
    log: Logger | None = None,
    cancel_event: threading.Event | None = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], Tuple[int, int]]:
    """기존 호출 호환 wrapper."""
    z, xy, _raw, shape = compute_z_shell_masks_cached(images, params, log, cancel_event)
    return z, xy, shape


def _cleanup_mask_cache_temp(temp_dir, log: Logger | None = None) -> None:
    """Windows file-lock/백신 지연을 고려해 임시 캐시 폴더를 재시도 정리한다."""
    if temp_dir is None:
        return
    last_error = None
    for attempt in range(8):
        try:
            gc.collect()
            temp_dir.cleanup()
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.05 * (attempt + 1))
        except FileNotFoundError:
            return
    if log is not None and last_error is not None:
        log.write(
            "WARNING: Windows가 임시 캐시 파일을 잠시 점유해 즉시 삭제하지 못했습니다. "
            "변환 결과에는 영향이 없으며 프로그램 종료 시 정리됩니다. "
            f"({last_error})"
        )
