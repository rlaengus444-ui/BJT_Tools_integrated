"""Generate the configured lattice pattern and apply it within the voxel shell."""

from __future__ import annotations

import math
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numba import njit
from PIL import Image

from layer_pixels import open_layer

from .common import Logger, _bjt_memory_available, _bjt_workers, find_images, format_bytes
from .layer_stack import LayerStack
from .shell import (
    CancelledError as CancelledError,
    _cleanup_mask_cache_temp, _close_memmap_store, check_cancel, clamp_int,
    compute_z_shell_masks_cached, load_image_gray, make_print_mask, make_shell_and_interior,
    pixel_pitch_xy, precise_edt_backend_name, unpack_bool_mask, xy_dpi_is_equal,
)
from .slicing import write_1bit_bmp

try:
    import cv2
except ImportError:
    cv2 = None


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def physical_px_counts(mm: float, dpi_x: float, dpi_y: float) -> Tuple[float, float]:
    """
    mm 길이가 X/Y 방향에서 각각 몇 px인지 반환한다.
    계산/로그/경고 모두 X/Y DPI를 따로 반영하기 위한 기준 함수.
    """
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    return float(mm) / x_mm_per_px, float(mm) / y_mm_per_px


def periodic_distance_1d(value: float, spacing: float) -> float:
    if spacing <= 0:
        return float("inf")
    r = value % spacing
    return min(r, spacing - r)


def is_z_plane_layer(layer_index: int, layer_thickness_mm: float, spacing_mm: float, width_mm: float) -> bool:
    """
    2D slice 이미지에서 Z방향 격자간격을 흉내내기 위한 판정.

    layer_index는 1부터 시작.
    layer 중심 z 위치를 기준으로 spacing_mm 주기마다 width_mm 두께 안에 들어오면
    이 layer를 XY 평면 tie-layer로 출력한다.
    """
    if layer_thickness_mm <= 0 or spacing_mm <= 0 or width_mm <= 0:
        return False
    z_center = (layer_index - 0.5) * layer_thickness_mm
    return periodic_distance_1d(z_center, spacing_mm) <= (width_mm / 2.0)


def format_seconds(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 60:
        return f"{sec:.0f}s"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


@dataclass(frozen=True)
class Params:
    input_dir: Path
    output_dir: Path
    dpi_x: float
    dpi_y: float
    shell_mm: float
    lattice_width_mm: float
    spacing_mm: float
    layer_thickness_mm: float
    threshold: int
    print_is_white: bool
    output_mode: str
    background_value: int
    material_value: int
    lattice_type: str
    pattern: str
    axes: str
    preserve_filenames: bool
    overwrite: bool
    save_preview_every: int
    shell_method: str
    workers: int
    internal_1bit_output: bool = field(default=False, kw_only=True)


@dataclass
class Stats:
    layer_count: int = 0
    input_material_px: int = 0
    output_material_px: int = 0
    shell_px: int = 0
    interior_px: int = 0
    lattice_px: int = 0
    xy_plane_px: int = 0
    z_shell_px: int = 0
    removed_px: int = 0

    def add(self, input_mat, output_mat, shell, interior, lattice, xy_plane=0, z_shell=0):
        self.layer_count += 1
        self.input_material_px += int(input_mat)
        self.output_material_px += int(output_mat)
        self.shell_px += int(shell)
        self.interior_px += int(interior)
        self.lattice_px += int(lattice)
        self.xy_plane_px += int(xy_plane)
        self.z_shell_px += int(z_shell)
        self.removed_px += max(0, int(input_mat) - int(output_mat))

    def ratios(self) -> Dict[str, float]:
        src = max(1, self.input_material_px)
        interior = max(1, self.interior_px)
        return {
            "output_material_ratio_to_input": self.output_material_px / src,
            "removed_void_ratio_to_input": self.removed_px / src,
            "shell_ratio_to_input": self.shell_px / src,
            "lattice_ratio_to_input": self.lattice_px / src,
            "lattice_ratio_to_interior": self.lattice_px / interior,
            "z_shell_ratio_to_input": self.z_shell_px / src,
            "xy_plane_ratio_to_input": self.xy_plane_px / src,
            "xy_plane_ratio_to_interior": self.xy_plane_px / interior,
        }


def draw_square_lattice(
    size: Tuple[int, int],
    spacing_mm: float,
    width_mm: float,
    dpi_x: float,
    dpi_y: float,
    axes: str,
    offset_x_mm: float,
    offset_y_mm: float,
) -> np.ndarray:
    """
    사각 고정 격자.

    X/Y DPI가 다를 수 있으므로 pixel 간격 하나를 공통으로 쓰지 않는다.
    - vertical strip 간격: spacing_mm / x_mm_per_px
    - horizontal strip 간격: spacing_mm / y_mm_per_px
    - vertical strip 선폭: width_mm / x_mm_per_px
    - horizontal strip 선폭: width_mm / y_mm_per_px
    """
    w, h = size
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    axes = axes.lower().strip() or "xy"

    xs_mm = (np.arange(w, dtype=np.float64) + 0.5) * x_mm_per_px
    ys_mm = (np.arange(h, dtype=np.float64) + 0.5) * y_mm_per_px

    mask = np.zeros((h, w), dtype=bool)
    half_w = float(width_mm) / 2.0
    spacing_mm = max(float(spacing_mm), min(x_mm_per_px, y_mm_per_px))

    if "y" in axes:
        # vertical strips: x 위치가 spacing_mm 주기선에 가까운 픽셀
        dx = np.mod(xs_mm - float(offset_x_mm), spacing_mm)
        dx = np.minimum(dx, spacing_mm - dx)
        cols = dx <= half_w
        if np.any(cols):
            mask[:, cols] = True

    if "x" in axes:
        # horizontal strips: y 위치가 spacing_mm 주기선에 가까운 픽셀
        dy = np.mod(ys_mm - float(offset_y_mm), spacing_mm)
        dy = np.minimum(dy, spacing_mm - dy)
        rows = dy <= half_w
        if np.any(rows):
            mask[rows, :] = True

    return mask


def _draw_square_vertex_python(
    size: Tuple[int, int],
    spacing_mm: float,
    width_mm: float,
    dpi_x: float,
    dpi_y: float,
    offset_x_mm: float,
    offset_y_mm: float,
) -> np.ndarray:
    """
    3D 사각 선격자용 Z방향 연결점 마스크.

    각 사각 격자 교차점 위치에 width_mm 지름의 vertical strut 단면을 만든다.
    이 마스크를 모든 layer에 적용하고, Z 주기 layer에서만 XY square edge를 추가하면
    사각 xyz가 '벽 격자'가 아니라 '선격자'에 가까운 구조가 된다.
    """
    w, h = size
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    w_mm = w * x_mm_per_px
    h_mm = h * y_mm_per_px

    mask = np.zeros((h, w), dtype=bool)
    spacing_mm = max(float(spacing_mm), min(x_mm_per_px, y_mm_per_px) * 2.0)
    width_mm = max(float(width_mm), min(x_mm_per_px, y_mm_per_px))

    margin_mm = spacing_mm + width_mm + max(x_mm_per_px, y_mm_per_px)
    col_min = int(math.floor((-margin_mm - offset_x_mm) / spacing_mm)) - 1
    col_max = int(math.ceil((w_mm + margin_mm - offset_x_mm) / spacing_mm)) + 1
    row_min = int(math.floor((-margin_mm - offset_y_mm) / spacing_mm)) - 1
    row_max = int(math.ceil((h_mm + margin_mm - offset_y_mm) / spacing_mm)) + 1

    for row in range(row_min, row_max + 1):
        y = offset_y_mm + row * spacing_mm
        for col in range(col_min, col_max + 1):
            x = offset_x_mm + col * spacing_mm
            _add_physical_disk(mask, (x, y), width_mm, dpi_x, dpi_y)

    return mask


def hex_centers_for_canvas_mm(
    w_mm: float,
    h_mm: float,
    spacing_mm: float,
    offset_x_mm: float,
    offset_y_mm: float,
    margin_mm: float,
):
    """
    flat-top에 가까운 honeycomb edge를 만들기 위한 hex center 생성.
    모든 계산을 mm 좌표계에서 수행한 뒤 pixel 좌표로 변환한다.
    """
    side = float(spacing_mm) / math.sqrt(3.0)
    dx = float(spacing_mm)
    dy = 1.5 * side

    col_min = int(math.floor((-margin_mm - offset_x_mm) / dx)) - 2
    col_max = int(math.ceil((w_mm + margin_mm - offset_x_mm) / dx)) + 2
    row_min = int(math.floor((-margin_mm - offset_y_mm) / dy)) - 2
    row_max = int(math.ceil((h_mm + margin_mm - offset_y_mm) / dy)) + 2

    for row in range(row_min, row_max + 1):
        cy = offset_y_mm + row * dy
        xoff = dx / 2.0 if row % 2 else 0.0
        for col in range(col_min, col_max + 1):
            cx = offset_x_mm + col * dx + xoff
            yield cx, cy, side


def _add_physical_segment(mask: np.ndarray, p1, p2, width_mm: float, dpi_x: float, dpi_y: float):
    """
    mm 좌표계의 선분을 실제 width_mm 두께로 rasterize한다.
    X/Y pixel pitch가 달라도 선분까지의 거리는 mm 단위로 계산한다.
    """
    h, w = mask.shape
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    x1, y1 = map(float, p1)
    x2, y2 = map(float, p2)
    r = max(float(width_mm) / 2.0, min(x_mm_per_px, y_mm_per_px) / 2.0)

    x_min = max(0, int(math.floor((min(x1, x2) - r) / x_mm_per_px - 0.5)))
    x_max = min(w - 1, int(math.ceil((max(x1, x2) + r) / x_mm_per_px - 0.5)))
    y_min = max(0, int(math.floor((min(y1, y2) - r) / y_mm_per_px - 0.5)))
    y_max = min(h - 1, int(math.ceil((max(y1, y2) + r) / y_mm_per_px - 0.5)))
    if x_min > x_max or y_min > y_max:
        return

    xs = (np.arange(x_min, x_max + 1, dtype=np.float64) + 0.5) * x_mm_per_px
    ys = (np.arange(y_min, y_max + 1, dtype=np.float64) + 0.5) * y_mm_per_px
    X, Y = np.meshgrid(xs, ys)

    vx = x2 - x1
    vy = y2 - y1
    denom = vx * vx + vy * vy
    if denom <= 0:
        dist2 = (X - x1) ** 2 + (Y - y1) ** 2
    else:
        t = ((X - x1) * vx + (Y - y1) * vy) / denom
        t = np.clip(t, 0.0, 1.0)
        proj_x = x1 + t * vx
        proj_y = y1 + t * vy
        dist2 = (X - proj_x) ** 2 + (Y - proj_y) ** 2

    mask[y_min:y_max + 1, x_min:x_max + 1] |= dist2 <= r * r


def _add_physical_disk(mask: np.ndarray, center, diameter_mm: float, dpi_x: float, dpi_y: float):
    """
    mm 좌표계의 원형 node를 실제 diameter_mm 크기로 rasterize한다.
    """
    h, w = mask.shape
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    cx, cy = map(float, center)
    r = max(float(diameter_mm) / 2.0, min(x_mm_per_px, y_mm_per_px) / 2.0)

    x_min = max(0, int(math.floor((cx - r) / x_mm_per_px - 0.5)))
    x_max = min(w - 1, int(math.ceil((cx + r) / x_mm_per_px - 0.5)))
    y_min = max(0, int(math.floor((cy - r) / y_mm_per_px - 0.5)))
    y_max = min(h - 1, int(math.ceil((cy + r) / y_mm_per_px - 0.5)))
    if x_min > x_max or y_min > y_max:
        return

    xs = (np.arange(x_min, x_max + 1, dtype=np.float64) + 0.5) * x_mm_per_px
    ys = (np.arange(y_min, y_max + 1, dtype=np.float64) + 0.5) * y_mm_per_px
    X, Y = np.meshgrid(xs, ys)
    dist2 = (X - cx) ** 2 + (Y - cy) ** 2
    mask[y_min:y_max + 1, x_min:x_max + 1] |= dist2 <= r * r


def _draw_hex_edge_python(
    size: Tuple[int, int],
    spacing_mm: float,
    width_mm: float,
    dpi_x: float,
    dpi_y: float,
    offset_x_mm: float,
    offset_y_mm: float,
) -> np.ndarray:
    """
    헥사고날 고정 격자.
    모든 center/edge 계산은 mm 좌표계에서 수행한다.
    """
    w, h = size
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    w_mm = w * x_mm_per_px
    h_mm = h * y_mm_per_px

    mask = np.zeros((h, w), dtype=bool)
    spacing_mm = max(float(spacing_mm), min(x_mm_per_px, y_mm_per_px) * 2.0)
    width_mm = max(float(width_mm), min(x_mm_per_px, y_mm_per_px))

    margin_mm = spacing_mm * 2.0 + width_mm + max(x_mm_per_px, y_mm_per_px)
    angles = [30, 90, 150, 210, 270, 330]
    seen = set()

    def qpt(x, y):
        return (round(float(x), 5), round(float(y), 5))

    for cx, cy, side in hex_centers_for_canvas_mm(w_mm, h_mm, spacing_mm, offset_x_mm, offset_y_mm, margin_mm):
        pts = []
        for a in angles:
            rad = math.radians(a)
            pts.append((cx + math.cos(rad) * side, cy + math.sin(rad) * side))

        for i in range(6):
            p1 = pts[i]
            p2 = pts[(i + 1) % 6]
            key = tuple(sorted([qpt(*p1), qpt(*p2)]))
            if key in seen:
                continue
            seen.add(key)
            _add_physical_segment(mask, p1, p2, width_mm, dpi_x, dpi_y)

    return mask


def _draw_hex_vertex_python(
    size: Tuple[int, int],
    spacing_mm: float,
    width_mm: float,
    dpi_x: float,
    dpi_y: float,
    offset_x_mm: float,
    offset_y_mm: float,
) -> np.ndarray:
    """
    3D 헥사고날 선격자용 Z방향 연결점 마스크.
    각 vertex node를 실제 width_mm 지름의 원형 단면으로 만든다.
    """
    w, h = size
    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(dpi_x, dpi_y)
    w_mm = w * x_mm_per_px
    h_mm = h * y_mm_per_px

    mask = np.zeros((h, w), dtype=bool)
    spacing_mm = max(float(spacing_mm), min(x_mm_per_px, y_mm_per_px) * 2.0)
    width_mm = max(float(width_mm), min(x_mm_per_px, y_mm_per_px))

    margin_mm = spacing_mm * 2.0 + width_mm + max(x_mm_per_px, y_mm_per_px)
    angles = [30, 90, 150, 210, 270, 330]
    seen = set()

    def qpt(x, y):
        return (round(float(x), 5), round(float(y), 5))

    for cx, cy, side in hex_centers_for_canvas_mm(w_mm, h_mm, spacing_mm, offset_x_mm, offset_y_mm, margin_mm):
        for a in angles:
            rad = math.radians(a)
            x = cx + math.cos(rad) * side
            y = cy + math.sin(rad) * side
            key = qpt(x, y)
            if key in seen:
                continue
            seen.add(key)
            _add_physical_disk(mask, (x, y), width_mm, dpi_x, dpi_y)

    return mask


# Validate each accelerated pattern against its reference pixels before using it for production.


_AIO_LATTICE_ACCEL_DISABLED = False
_AIO_LATTICE_ACCEL_READY = False
_AIO_LATTICE_VALIDATED_KEYS = set()
_AIO_LATTICE_LOCK = threading.RLock()
_AIO_LATTICE_FALLBACK_REASON = ""


@njit(cache=True, nogil=True)
def _aio_jit_rasterize_disks(
    h: int,
    w: int,
    centers: np.ndarray,
    diameter_mm: float,
    x_pitch: float,
    y_pitch: float,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.bool_)
    r = max(diameter_mm / 2.0, min(x_pitch, y_pitch) / 2.0)
    rr = r * r
    for i in range(centers.shape[0]):
        cx = centers[i, 0]
        cy = centers[i, 1]
        x_min = max(0, int(math.floor((cx - r) / x_pitch - 0.5)))
        x_max = min(w - 1, int(math.ceil((cx + r) / x_pitch - 0.5)))
        y_min = max(0, int(math.floor((cy - r) / y_pitch - 0.5)))
        y_max = min(h - 1, int(math.ceil((cy + r) / y_pitch - 0.5)))
        if x_min > x_max or y_min > y_max:
            continue
        for y in range(y_min, y_max + 1):
            py = (float(y) + 0.5) * y_pitch
            for x in range(x_min, x_max + 1):
                px = (float(x) + 0.5) * x_pitch
                dx = px - cx
                dy = py - cy
                if dx * dx + dy * dy <= rr:
                    mask[y, x] = True
    return mask


@njit(cache=True, nogil=True)
def _aio_jit_rasterize_segments(
    h: int,
    w: int,
    segments: np.ndarray,
    width_mm: float,
    x_pitch: float,
    y_pitch: float,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.bool_)
    r = max(width_mm / 2.0, min(x_pitch, y_pitch) / 2.0)
    rr = r * r
    for i in range(segments.shape[0]):
        x1 = segments[i, 0]
        y1 = segments[i, 1]
        x2 = segments[i, 2]
        y2 = segments[i, 3]
        x_min = max(0, int(math.floor((min(x1, x2) - r) / x_pitch - 0.5)))
        x_max = min(w - 1, int(math.ceil((max(x1, x2) + r) / x_pitch - 0.5)))
        y_min = max(0, int(math.floor((min(y1, y2) - r) / y_pitch - 0.5)))
        y_max = min(h - 1, int(math.ceil((max(y1, y2) + r) / y_pitch - 0.5)))
        if x_min > x_max or y_min > y_max:
            continue
        vx = x2 - x1
        vy = y2 - y1
        denom = vx * vx + vy * vy
        for y in range(y_min, y_max + 1):
            py = (float(y) + 0.5) * y_pitch
            for x in range(x_min, x_max + 1):
                px = (float(x) + 0.5) * x_pitch
                if denom <= 0.0:
                    dx = px - x1
                    dy = py - y1
                    dist2 = dx * dx + dy * dy
                else:
                    t = ((px - x1) * vx + (py - y1) * vy) / denom
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    proj_x = x1 + t * vx
                    proj_y = y1 + t * vy
                    dx = px - proj_x
                    dy = py - proj_y
                    dist2 = dx * dx + dy * dy
                if dist2 <= rr:
                    mask[y, x] = True
    return mask


def _aio_square_centers(
    w: int, h: int, spacing_mm: float, width_mm: float,
    dpi_x: float, dpi_y: float, offset_x_mm: float, offset_y_mm: float,
) -> np.ndarray:
    x_pitch = 25.4 / float(dpi_x)
    y_pitch = 25.4 / float(dpi_y)
    w_mm = w * x_pitch
    h_mm = h * y_pitch
    spacing_mm = max(float(spacing_mm), min(x_pitch, y_pitch) * 2.0)
    width_mm = max(float(width_mm), min(x_pitch, y_pitch))
    margin_mm = spacing_mm + width_mm + max(x_pitch, y_pitch)
    col_min = int(math.floor((-margin_mm - offset_x_mm) / spacing_mm)) - 1
    col_max = int(math.ceil((w_mm + margin_mm - offset_x_mm) / spacing_mm)) + 1
    row_min = int(math.floor((-margin_mm - offset_y_mm) / spacing_mm)) - 1
    row_max = int(math.ceil((h_mm + margin_mm - offset_y_mm) / spacing_mm)) + 1
    centers = []
    for row in range(row_min, row_max + 1):
        y = offset_y_mm + row * spacing_mm
        for col in range(col_min, col_max + 1):
            x = offset_x_mm + col * spacing_mm
            centers.append((x, y))
    return np.asarray(centers, dtype=np.float64).reshape((-1, 2))


def _aio_hex_centers_for_canvas_mm(
    w_mm: float, h_mm: float, spacing_mm: float,
    offset_x_mm: float, offset_y_mm: float, margin_mm: float,
):
    side = float(spacing_mm) / math.sqrt(3.0)
    dx = float(spacing_mm)
    dy = 1.5 * side
    col_min = int(math.floor((-margin_mm - offset_x_mm) / dx)) - 2
    col_max = int(math.ceil((w_mm + margin_mm - offset_x_mm) / dx)) + 2
    row_min = int(math.floor((-margin_mm - offset_y_mm) / dy)) - 2
    row_max = int(math.ceil((h_mm + margin_mm - offset_y_mm) / dy)) + 2
    for row in range(row_min, row_max + 1):
        cy = offset_y_mm + row * dy
        xoff = dx / 2.0 if row % 2 else 0.0
        for col in range(col_min, col_max + 1):
            cx = offset_x_mm + col * dx + xoff
            yield cx, cy, side


def _aio_hex_vertices(
    w: int, h: int, spacing_mm: float, width_mm: float,
    dpi_x: float, dpi_y: float, offset_x_mm: float, offset_y_mm: float,
) -> np.ndarray:
    x_pitch = 25.4 / float(dpi_x)
    y_pitch = 25.4 / float(dpi_y)
    w_mm = w * x_pitch
    h_mm = h * y_pitch
    spacing_mm = max(float(spacing_mm), min(x_pitch, y_pitch) * 2.0)
    width_mm = max(float(width_mm), min(x_pitch, y_pitch))
    margin_mm = spacing_mm * 2.0 + width_mm + max(x_pitch, y_pitch)
    angles = (30, 90, 150, 210, 270, 330)
    seen = set()
    vertices = []
    for cx, cy, side in _aio_hex_centers_for_canvas_mm(
        w_mm, h_mm, spacing_mm, offset_x_mm, offset_y_mm, margin_mm
    ):
        for angle in angles:
            rad = math.radians(angle)
            x = cx + math.cos(rad) * side
            y = cy + math.sin(rad) * side
            key = (round(float(x), 5), round(float(y), 5))
            if key in seen:
                continue
            seen.add(key)
            vertices.append((x, y))
    return np.asarray(vertices, dtype=np.float64).reshape((-1, 2))


def _aio_hex_segments(
    w: int, h: int, spacing_mm: float, width_mm: float,
    dpi_x: float, dpi_y: float, offset_x_mm: float, offset_y_mm: float,
) -> np.ndarray:
    x_pitch = 25.4 / float(dpi_x)
    y_pitch = 25.4 / float(dpi_y)
    w_mm = w * x_pitch
    h_mm = h * y_pitch
    spacing_mm = max(float(spacing_mm), min(x_pitch, y_pitch) * 2.0)
    width_mm = max(float(width_mm), min(x_pitch, y_pitch))
    margin_mm = spacing_mm * 2.0 + width_mm + max(x_pitch, y_pitch)
    angles = (30, 90, 150, 210, 270, 330)
    seen = set()
    segments = []
    for cx, cy, side in _aio_hex_centers_for_canvas_mm(
        w_mm, h_mm, spacing_mm, offset_x_mm, offset_y_mm, margin_mm
    ):
        points = []
        for angle in angles:
            rad = math.radians(angle)
            points.append((cx + math.cos(rad) * side, cy + math.sin(rad) * side))
        for index in range(6):
            p1 = points[index]
            p2 = points[(index + 1) % 6]
            q1 = (round(float(p1[0]), 5), round(float(p1[1]), 5))
            q2 = (round(float(p2[0]), 5), round(float(p2[1]), 5))
            key = tuple(sorted((q1, q2)))
            if key in seen:
                continue
            seen.add(key)
            segments.append((p1[0], p1[1], p2[0], p2[1]))
    return np.asarray(segments, dtype=np.float64).reshape((-1, 4))


def _aio_draw_square_vertex_numba(
    size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm,
):
    w, h = int(size[0]), int(size[1])
    x_pitch = 25.4 / float(dpi_x)
    y_pitch = 25.4 / float(dpi_y)
    width_mm = max(float(width_mm), min(x_pitch, y_pitch))
    centers = _aio_square_centers(
        w, h, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
    )
    return _aio_jit_rasterize_disks(h, w, centers, width_mm, x_pitch, y_pitch)


def _aio_draw_hex_vertex_numba(
    size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm,
):
    w, h = int(size[0]), int(size[1])
    x_pitch = 25.4 / float(dpi_x)
    y_pitch = 25.4 / float(dpi_y)
    width_mm = max(float(width_mm), min(x_pitch, y_pitch))
    centers = _aio_hex_vertices(
        w, h, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
    )
    return _aio_jit_rasterize_disks(h, w, centers, width_mm, x_pitch, y_pitch)


def _aio_draw_hex_edge_numba(
    size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm,
):
    w, h = int(size[0]), int(size[1])
    x_pitch = 25.4 / float(dpi_x)
    y_pitch = 25.4 / float(dpi_y)
    width_mm = max(float(width_mm), min(x_pitch, y_pitch))
    segments = _aio_hex_segments(
        w, h, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
    )
    return _aio_jit_rasterize_segments(h, w, segments, width_mm, x_pitch, y_pitch)


def _aio_lattice_validation_key(spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm):
    return (
        round(float(spacing_mm), 9), round(float(width_mm), 9),
        round(float(dpi_x), 9), round(float(dpi_y), 9),
        round(float(offset_x_mm), 9), round(float(offset_y_mm), 9),
    )


def _aio_disable_lattice_acceleration(reason: str) -> None:
    global _AIO_LATTICE_ACCEL_DISABLED, _AIO_LATTICE_FALLBACK_REASON
    with _AIO_LATTICE_LOCK:
        _AIO_LATTICE_ACCEL_DISABLED = True
        _AIO_LATTICE_FALLBACK_REASON = str(reason)


def _aio_validate_lattice_acceleration(spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm) -> bool:
    if _AIO_LATTICE_ACCEL_DISABLED:
        return False
    key = _aio_lattice_validation_key(spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm)
    with _AIO_LATTICE_LOCK:
        if key in _AIO_LATTICE_VALIDATED_KEYS:
            return True
        try:
            test_size = (193, 181)
            py_edge = _draw_hex_edge_python(
                test_size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            )
            nb_edge = _aio_draw_hex_edge_numba(
                test_size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            )
            py_hex_vertex = _draw_hex_vertex_python(
                test_size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            )
            nb_hex_vertex = _aio_draw_hex_vertex_numba(
                test_size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            )
            py_square_vertex = _draw_square_vertex_python(
                test_size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            )
            nb_square_vertex = _aio_draw_square_vertex_numba(
                test_size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            )
            if not (
                np.array_equal(py_edge, nb_edge)
                and np.array_equal(py_hex_vertex, nb_hex_vertex)
                and np.array_equal(py_square_vertex, nb_square_vertex)
            ):
                _aio_disable_lattice_acceleration(
                    "Numba lattice self-check mismatch; exact Python fallback"
                )
                return False
            _AIO_LATTICE_VALIDATED_KEYS.add(key)
            return True
        except Exception as exc:
            _aio_disable_lattice_acceleration(f"Numba lattice validation error: {exc}")
            return False


def draw_square_vertex_lattice(
    size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm,
):
    if _aio_validate_lattice_acceleration(spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm):
        try:
            return np.asarray(_aio_draw_square_vertex_numba(
                size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            ), dtype=bool)
        except Exception as exc:
            _aio_disable_lattice_acceleration(f"square vertex JIT error: {exc}")
    return _draw_square_vertex_python(
        size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
    )


def draw_hex_lattice(
    size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm,
):
    if _aio_validate_lattice_acceleration(spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm):
        try:
            return np.asarray(_aio_draw_hex_edge_numba(
                size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            ), dtype=bool)
        except Exception as exc:
            _aio_disable_lattice_acceleration(f"hex edge JIT error: {exc}")
    return _draw_hex_edge_python(
        size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
    )


def draw_hex_vertex_lattice(
    size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm,
):
    if _aio_validate_lattice_acceleration(spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm):
        try:
            return np.asarray(_aio_draw_hex_vertex_numba(
                size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
            ), dtype=bool)
        except Exception as exc:
            _aio_disable_lattice_acceleration(f"hex vertex JIT error: {exc}")
    return _draw_hex_vertex_python(
        size, spacing_mm, width_mm, dpi_x, dpi_y, offset_x_mm, offset_y_mm
    )


def _aio_prepare_lattice_acceleration() -> None:
    global _AIO_LATTICE_ACCEL_READY
    try:
        # 작은 입력으로 JIT compile을 끝내 실제 대형 캔버스에서 compile 시간을 숨긴다.
        _aio_draw_square_vertex_numba((16, 16), 2.0, 0.4, 400.0, 400.0, 0.0, 0.0)
        _aio_draw_hex_vertex_numba((16, 16), 2.0, 0.4, 400.0, 400.0, 0.0, 0.0)
        _aio_draw_hex_edge_numba((16, 16), 2.0, 0.4, 400.0, 400.0, 0.0, 0.0)
        _AIO_LATTICE_ACCEL_READY = True
    except Exception as exc:
        _aio_disable_lattice_acceleration(f"Numba warm-up error: {exc}")


def prepare_acceleration():
    _aio_prepare_lattice_acceleration()


def acceleration_fallback_reason():
    return (_AIO_LATTICE_FALLBACK_REASON or "Numba unavailable") if _AIO_LATTICE_ACCEL_DISABLED else None


def _make_3d_square_line_lattice_mask(
    cache: Dict[Tuple, np.ndarray],
    shape_hw: Tuple[int, int],
    params: Params,
    layer_index: int,
) -> Tuple[np.ndarray, int]:
    """
    실제 3D 사각 '선격자' 근사 마스크.

    구성:
    1) 모든 layer: 사각 격자 교차점 위치의 vertical strut 단면
    2) spacing_mm 주기 Z 위치: XY 평면상의 사각 edge strut

    axes='xy'는 기존처럼 모든 layer에 사각 grid wall을 만든다.
    axes='xyz'일 때만 이 함수가 사용되어 사각 선격자에 가까운 구조를 만든다.
    """
    h, w = shape_hw
    offset_x_mm = 0.0
    offset_y_mm = 0.0

    base_key = (
        "3d_square_vertex_mm",
        w, h,
        round(params.dpi_x, 6),
        round(params.dpi_y, 6),
        round(params.spacing_mm, 6),
        round(params.lattice_width_mm, 6),
        round(offset_x_mm, 6),
        round(offset_y_mm, 6),
    )
    if base_key not in cache:
        cache[base_key] = draw_square_vertex_lattice(
            size=(w, h),
            spacing_mm=params.spacing_mm,
            width_mm=params.lattice_width_mm,
            dpi_x=params.dpi_x,
            dpi_y=params.dpi_y,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
        )
    vertical_nodes = cache[base_key]

    lattice = vertical_nodes
    xy_edges_out = cache.setdefault(("empty3d", h, w), np.zeros((h, w), dtype=bool))

    if is_z_plane_layer(layer_index, params.layer_thickness_mm, params.spacing_mm, params.lattice_width_mm):
        edge_key = (
            "3d_square_xy_edges_mm",
            w, h,
            round(params.dpi_x, 6),
            round(params.dpi_y, 6),
            round(params.spacing_mm, 6),
            round(params.lattice_width_mm, 6),
            round(offset_x_mm, 6),
            round(offset_y_mm, 6),
        )
        if edge_key not in cache:
            cache[edge_key] = draw_square_lattice(
                size=(w, h),
                spacing_mm=params.spacing_mm,
                width_mm=params.lattice_width_mm,
                dpi_x=params.dpi_x,
                dpi_y=params.dpi_y,
                axes="xy",
                offset_x_mm=offset_x_mm,
                offset_y_mm=offset_y_mm,
            )
        xy_edges = cache[edge_key]
        union_key = ("union3d", base_key, edge_key)
        if union_key not in cache:
            cache[union_key] = vertical_nodes | xy_edges
        lattice = cache[union_key]
        xy_edges_out = xy_edges

    return lattice, xy_edges_out


def _make_3d_hex_line_lattice_mask(
    cache: Dict[Tuple, np.ndarray],
    shape_hw: Tuple[int, int],
    params: Params,
    layer_index: int,
) -> Tuple[np.ndarray, int]:
    """
    실제 3D 헥사고날 '선격자' 근사 마스크.

    구성:
    1) 모든 layer: 헥사곤 꼭짓점 위치의 vertical strut 단면
    2) spacing_mm 주기 Z 위치: XY 평면상의 헥사고날 edge strut

    모든 XY 간격/선폭 계산은 mm 좌표계에서 수행하고, X/Y DPI를 따로 반영한다.
    """
    h, w = shape_hw
    offset_x_mm = 0.0
    offset_y_mm = 0.0

    base_key = (
        "3d_hex_vertex_mm",
        w, h,
        round(params.dpi_x, 6),
        round(params.dpi_y, 6),
        round(params.spacing_mm, 6),
        round(params.lattice_width_mm, 6),
        round(offset_x_mm, 6),
        round(offset_y_mm, 6),
    )
    if base_key not in cache:
        cache[base_key] = draw_hex_vertex_lattice(
            size=(w, h),
            spacing_mm=params.spacing_mm,
            width_mm=params.lattice_width_mm,
            dpi_x=params.dpi_x,
            dpi_y=params.dpi_y,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
        )
    vertical_nodes = cache[base_key]

    lattice = vertical_nodes
    xy_edges_out = cache.setdefault(("empty3d", h, w), np.zeros((h, w), dtype=bool))

    # Z 주기 위치에서는 horizontal XY hex edge strut만 추가한다.
    # interior 전체 채움 금지.
    if is_z_plane_layer(layer_index, params.layer_thickness_mm, params.spacing_mm, params.lattice_width_mm):
        edge_key = (
            "3d_hex_xy_edges_mm",
            w, h,
            round(params.dpi_x, 6),
            round(params.dpi_y, 6),
            round(params.spacing_mm, 6),
            round(params.lattice_width_mm, 6),
            round(offset_x_mm, 6),
            round(offset_y_mm, 6),
        )
        if edge_key not in cache:
            cache[edge_key] = draw_hex_lattice(
                size=(w, h),
                spacing_mm=params.spacing_mm,
                width_mm=params.lattice_width_mm,
                dpi_x=params.dpi_x,
                dpi_y=params.dpi_y,
                offset_x_mm=offset_x_mm,
                offset_y_mm=offset_y_mm,
            )
        xy_edges = cache[edge_key]
        union_key = ("union3d", base_key, edge_key)
        if union_key not in cache:
            cache[union_key] = vertical_nodes | xy_edges
        lattice = cache[union_key]
        xy_edges_out = xy_edges

    return lattice, xy_edges_out


_BJT_PATTERN_LOCK=threading.RLock()


def _cached_3d_pattern(cache, shape, params, layer_index, fn, tag):
    phase=bool(is_z_plane_layer(layer_index,params.layer_thickness_mm,params.spacing_mm,params.lattice_width_mm))
    key=('bjt54phase',tag,tuple(shape),params.dpi_x,params.dpi_y,params.spacing_mm,params.lattice_width_mm,phase)
    with _BJT_PATTERN_LOCK:
        if key not in cache:
            result=fn(cache,shape,params,layer_index)
            for value in result:
                if isinstance(value,np.ndarray):value.flags.writeable=False
            cache[key]=result
        return cache[key]


def make_3d_square_line_lattice_mask_cached(cache, shape, params, layer_index):
    return _cached_3d_pattern(cache, shape, params, layer_index, _make_3d_square_line_lattice_mask, 'square')


def make_3d_hex_line_lattice_mask_cached(cache, shape, params, layer_index):
    return _cached_3d_pattern(cache, shape, params, layer_index, _make_3d_hex_line_lattice_mask, 'hex')


def make_lattice_mask_cached(
    cache: Dict[Tuple, np.ndarray],
    shape_hw: Tuple[int, int],
    params: Params,
) -> np.ndarray:
    """
    같은 이미지 크기와 같은 설정이면 lattice mask를 재사용한다.
    격자 간격/선폭은 pixel 공통값이 아니라 mm 좌표계에서 생성한다.
    """
    h, w = shape_hw

    # 격자 원점은 항상 build 이미지 좌상단 0,0 mm에 고정.
    offset_x_mm = 0.0
    offset_y_mm = 0.0

    key = (
        "lattice_mm",
        w, h,
        round(params.dpi_x, 6),
        round(params.dpi_y, 6),
        round(params.spacing_mm, 6),
        round(params.lattice_width_mm, 6),
        params.pattern,
        params.axes,
        round(offset_x_mm, 6),
        round(offset_y_mm, 6),
        params.lattice_type,
    )
    if key in cache:
        return cache[key]

    pattern = params.pattern.strip().lower()

    if params.lattice_type.strip().lower() in ["없음", "없음(쉘만)", "none", "shell only", "shell-only"]:
        mask = np.zeros((h, w), dtype=bool)

    elif pattern in ["사각", "square"]:
        mask = draw_square_lattice(
            size=(w, h),
            spacing_mm=params.spacing_mm,
            width_mm=params.lattice_width_mm,
            dpi_x=params.dpi_x,
            dpi_y=params.dpi_y,
            axes=params.axes,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
        )

    elif pattern in ["헥사고날", "육각", "hex", "hexagonal", "honeycomb"]:
        # 2D 슬라이스 이미지에서는 선격자/면격자의 출력 마스크가 거의 동일하다.
        # 차이는 물리적 해석: 반복 적층되면 vertical wall/strut network가 됨.
        mask = draw_hex_lattice(
            size=(w, h),
            spacing_mm=params.spacing_mm,
            width_mm=params.lattice_width_mm,
            dpi_x=params.dpi_x,
            dpi_y=params.dpi_y,
            offset_x_mm=offset_x_mm,
            offset_y_mm=offset_y_mm,
        )

    else:
        raise ValueError(f"알 수 없는 격자 패턴: {params.pattern}")

    cache[key] = mask
    return mask


def compose_output_image(
    original_gray: np.ndarray,
    final_mask: np.ndarray,
    params: Params,
) -> Image.Image:
    """
    출력 이미지 생성.
    - grayscale 유지: final_mask 영역만 원본 밝기 유지, 나머지는 background_value
    - binary: final_mask 영역 material_value, 나머지 background_value
    """
    if params.internal_1bit_output and str(params.output_mode).strip().lower() in ("binary", "이진", "binary 출력"):
        if int(params.background_value) == 0 and int(params.material_value) == 255:
            return Image.fromarray(np.asarray(final_mask, dtype=bool))

    bg = clamp_int(params.background_value, 0, 255)
    mat = clamp_int(params.material_value, 0, 255)
    mode = params.output_mode.strip().lower()

    if mode in ["grayscale 유지", "grayscale", "gray", "원본밝기 유지"]:
        out = np.full_like(original_gray, bg, dtype=np.uint8)
        out[final_mask] = original_gray[final_mask]
        return Image.fromarray(out, mode="L")

    out = np.full_like(original_gray, bg, dtype=np.uint8)
    out[final_mask] = mat
    return Image.fromarray(out, mode="L")


def output_filename(src: Path, index: int, params: Params) -> str:
    if params.preserve_filenames:
        return src.name
    return f"layer_{index:05d}{src.suffix.lower()}"


def process_one_image(
    src: Path,
    dst: Path,
    params: Params,
    cache: Dict[Tuple, np.ndarray],
    cancel_event: threading.Event | None = None,
    layer_index: int = 1,
    z_shell_mask: np.ndarray | None = None,
    xy_shell_mask: np.ndarray | None = None,
    material_mask: np.ndarray | None = None,
) -> Tuple[Dict[str, int], Image.Image | None]:
    check_cancel(cancel_event)
    output_mode_key = params.output_mode.strip().lower()
    needs_gray = output_mode_key in ["grayscale 유지", "grayscale", "gray", "원본밝기 유지"]
    if material_mask is None or needs_gray:
        _gray_img, arr = load_image_gray(src, params.print_is_white, cancel_event)
        check_cancel(cancel_event)
        loaded_mask = make_print_mask(arr, params.threshold, params.print_is_white)
        if material_mask is None:
            mask = loaded_mask
        else:
            mask = np.ascontiguousarray(material_mask, dtype=bool)
            if mask.shape != loaded_mask.shape:
                raise ValueError(f"사전 material mask 크기 불일치: {src.name}")
    else:
        mask = np.ascontiguousarray(material_mask, dtype=bool)
        # binary 출력에서는 원본 gray 값이 사용되지 않는다. 불필요한 이미지 재디코딩을 피한다.
        arr = np.zeros(mask.shape, dtype=np.uint8)
    check_cancel(cancel_event)

    x_mm_per_px, y_mm_per_px = pixel_pitch_xy(params.dpi_x, params.dpi_y)

    shell_x_px, shell_y_px = physical_px_counts(params.shell_mm, params.dpi_x, params.dpi_y)
    width_x_px, width_y_px = physical_px_counts(params.lattice_width_mm, params.dpi_x, params.dpi_y)
    spacing_x_px, spacing_y_px = physical_px_counts(params.spacing_mm, params.dpi_x, params.dpi_y)

    # 사전 계산한 XY shell을 재사용하여 erosion/EDT 중복 계산을 피한다.
    if xy_shell_mask is None:
        shell, interior = make_shell_and_interior(
            mask, params.shell_mm, params.dpi_x, params.dpi_y, params.shell_method
        )
    else:
        if xy_shell_mask.shape != mask.shape:
            raise ValueError(f"XY shell mask 크기 불일치: {src.name}")
        shell = xy_shell_mask & mask
        interior = mask & ~shell

    if z_shell_mask is None:
        z_shell_mask = np.zeros_like(mask, dtype=bool)
    else:
        if z_shell_mask.shape != mask.shape:
            raise ValueError(f"Z shell mask 크기 불일치: {src.name}")
        z_shell_mask = z_shell_mask & mask
    # Z shell/cap으로 보존되는 영역에는 lattice를 덮어쓰지 않는다.
    lattice_region = interior & ~z_shell_mask
    check_cancel(cancel_event)
    lattice_pattern = make_lattice_mask_cached(cache, mask.shape, params)
    check_cancel(cancel_event)

    lt = params.lattice_type.strip().lower()
    axes_key = params.axes.strip().lower()

    # Z방향 격자 옵션:
    # 기존 버전은 axes에 z가 포함되면 spacing_mm 주기마다 interior 전체를 채우는
    # XY solid plate를 넣었다. 이는 3D 선격자가 아니라 주기적인 막/판 구조가 된다.
    # 수정 버전에서는 헥사고날/사각+xyz 조건에서:
    #   - 모든 layer에 vertex/intersection 위치의 vertical strut 단면을 넣고,
    #   - Z 주기 layer에는 XY edge 선만 추가한다.
    # 따라서 interior 전체 채움 layer가 생기지 않는다.
    z_plane_material = np.zeros_like(mask, dtype=bool)

    if lt in ["없음", "없음(쉘만)", "none", "shell only", "shell-only"]:
        lattice_material = np.zeros_like(mask, dtype=bool)
        final_mask = shell | z_shell_mask
    else:
        pattern_key = params.pattern.strip().lower()
        if "z" in axes_key and pattern_key in ["헥사고날", "육각", "hex", "hexagonal", "honeycomb"]:
            lattice_pattern_3d, xy_edges_pattern = make_3d_hex_line_lattice_mask_cached(
                cache, mask.shape, params, layer_index
            )
            lattice_material = lattice_region & lattice_pattern_3d
            # 로그/통계용: Z 주기 layer에서 추가되는 XY hex edge만 별도 집계
            z_plane_material = lattice_region & xy_edges_pattern
        elif "z" in axes_key and pattern_key in ["사각", "square"]:
            lattice_pattern_3d, xy_edges_pattern = make_3d_square_line_lattice_mask_cached(
                cache, mask.shape, params, layer_index
            )
            lattice_material = lattice_region & lattice_pattern_3d
            # 로그/통계용: Z 주기 layer에서 추가되는 XY square edge만 별도 집계
            z_plane_material = lattice_region & xy_edges_pattern
        else:
            lattice_material = lattice_region & lattice_pattern

        final_mask = shell | z_shell_mask | lattice_material

    check_cancel(cancel_event)
    out_img = compose_output_image(arr, final_mask, params)
    check_cancel(cancel_event)

    ensure_dir(dst.parent)
    if dst.exists() and not params.overwrite:
        raise FileExistsError(f"출력 파일이 이미 존재합니다: {dst}")
    check_cancel(cancel_event)
    _save_output_image(out_img, dst)
    check_cancel(cancel_event)

    stat = {
        "input_material_px": int(mask.sum()),
        "output_material_px": int(final_mask.sum()),
        "shell_px": int(shell.sum()),
        "interior_px": int(interior.sum()),
        "lattice_px": int(lattice_material.sum()),
        "xy_plane_px": int(z_plane_material.sum()),
        "z_shell_px": int(z_shell_mask.sum()),
        "removed_px": max(0, int(mask.sum()) - int(final_mask.sum())),
        "shell_width_x_px": int(round(shell_x_px)),
        "shell_width_y_px": int(round(shell_y_px)),
        "lattice_width_x_px": max(1, int(round(width_x_px))),
        "lattice_width_y_px": max(1, int(round(width_y_px))),
        "spacing_x_px": max(1, int(round(spacing_x_px))),
        "spacing_y_px": max(1, int(round(spacing_y_px))),
    }
    return stat, out_img


def find_input_images(input_dir: Path) -> List[Path]:
    return find_images(input_dir)


def validate_params(params: Params):
    if params.dpi_x <= 0 or params.dpi_y <= 0:
        raise ValueError("X/Y DPI는 0보다 커야 합니다.")
    if params.shell_mm < 0:
        raise ValueError("shell 두께는 0 이상이어야 합니다.")
    if params.lattice_width_mm <= 0:
        raise ValueError("격자 선폭/벽두께는 0보다 커야 합니다.")
    if params.spacing_mm <= 0:
        raise ValueError("격자 간격은 0보다 커야 합니다.")
    if params.layer_thickness_mm <= 0:
        raise ValueError("layer 두께는 0보다 커야 합니다.")
    if params.lattice_width_mm >= params.spacing_mm:
        raise ValueError("격자 선폭/벽두께는 격자 간격보다 작아야 합니다.")
    if not (0 <= params.threshold <= 255):
        raise ValueError("threshold는 0~255 범위여야 합니다.")

    shell_x_px, shell_y_px = physical_px_counts(params.shell_mm, params.dpi_x, params.dpi_y)
    width_x_px, width_y_px = physical_px_counts(params.lattice_width_mm, params.dpi_x, params.dpi_y)
    spacing_x_px, spacing_y_px = physical_px_counts(params.spacing_mm, params.dpi_x, params.dpi_y)

    shell_min_px = min(shell_x_px, shell_y_px) if params.shell_mm > 0 else 0
    width_min_px = min(width_x_px, width_y_px)
    spacing_min_px = min(spacing_x_px, spacing_y_px)

    warnings = []
    if params.shell_mm > 0 and shell_min_px < 2:
        warnings.append(
            f"shell 두께가 X={shell_x_px:.2f}px, Y={shell_y_px:.2f}px입니다. "
            "최소 2~3px 이상 권장."
        )
    if width_min_px < 2:
        warnings.append(
            f"격자 선폭이 X={width_x_px:.2f}px, Y={width_y_px:.2f}px입니다. "
            "최소 2~3px 이상 권장."
        )
    if spacing_min_px < 4:
        warnings.append(
            f"격자 간격이 X={spacing_x_px:.2f}px, Y={spacing_y_px:.2f}px입니다. "
            "패턴이 뭉개질 수 있습니다."
        )
    if params.lattice_width_mm > params.spacing_mm / 2:
        warnings.append("격자 선폭이 간격의 절반보다 큽니다. 내부 빈 공간이 거의 없어질 수 있습니다.")
    if str(params.shell_method).strip().lower().startswith("빠름"):
        warnings.append(
            "빠름 erosion은 XY 대각선/곡면에서 유클리드 2 mm 쉘과 다를 수 있습니다. "
            "원본 3D 표면 기준 변환은 '고속 정밀 EDT (권장)'를 사용하세요."
        )
    if "z" in params.axes.strip().lower():
        z_period_layers = params.spacing_mm / params.layer_thickness_mm
        z_width_layers = params.lattice_width_mm / params.layer_thickness_mm
        if z_period_layers < 2:
            warnings.append("Z방향 격자 간격이 layer 두께의 2배 미만입니다. 거의 모든 layer가 XY plane처럼 채워질 수 있습니다.")
        if z_width_layers < 1:
            warnings.append("Z방향 격자 두께가 layer 한 층보다 얇습니다. 일부 tie-layer가 누락될 수 있습니다. 격자 선폭/벽두께를 layer 두께 이상으로 권장.")
    return warnings


def _save_output_image(image,path):
    if image.mode=='1' and Path(path).suffix.lower()=='.bmp':
        w,h=image.size
        packed=np.frombuffer(image.tobytes(),np.uint8).reshape(h,(w+7)//8)
        write_1bit_bmp(packed,w,h,path)
    elif Path(path).suffix.lower()=='.png':
        image.save(path,compress_level=1,optimize=False)
    elif Path(path).suffix.lower()=='.webp':
        image.save(path,lossless=True)
    else:
        image.save(path)


def run_conversion(params: Params, log: Logger, cancel_event: threading.Event | None = None,
                   *, layer_stack: LayerStack | None = None):
    warnings = validate_params(params)
    images = layer_stack.paths if layer_stack is not None else find_input_images(params.input_dir)
    if not images:
        raise FileNotFoundError("입력 폴더에서 이미지 파일을 찾지 못했습니다. PNG, BMP, TIFF, JPEG, WebP를 확인하세요.")
    if layer_stack is None:
        with open_layer(images[0]) as im:
            width, height = im.size
    else:
        width, height = layer_stack.size
    requested = params.workers
    actual = _bjt_workers(requested, width * height, 64)
    params = replace(params, workers=actual)
    log.write(f"가용 RAM {format_bytes(_bjt_memory_available())} · 격자 workers {requested} -> {actual}")

    ensure_dir(params.output_dir)
    outputs = tuple(params.output_dir / output_filename(src, i, params)
                    for i, src in enumerate(images, start=1))
    if layer_stack is not None:
        # Keep the source stem and export binary masks losslessly for reconstruction.
        outputs = tuple(path.with_suffix(".png") if path.suffix.lower() in {".jpg", ".jpeg", ".jpe", ".webp"}
                        else path for path in outputs)

    log.write("========== 2D Slice Fixed-Z Lattice Converter ==========")
    log.write(f"입력 폴더: {params.input_dir}")
    log.write(f"출력 폴더: {params.output_dir}")
    log.write(f"이미지 수: {len(images):,}")
    log.write(f"DPI: X={params.dpi_x:g}, Y={params.dpi_y:g}")
    if xy_dpi_is_equal(params.dpi_x, params.dpi_y):
        log.write("DPI mode: isotropic (X/Y DPI 동일)")
    else:
        log.write("DPI mode: anisotropic (X/Y DPI 다름, 물리 pixel pitch 개별 반영)")
    if not str(params.shell_method).strip().lower().startswith("빠름"):
        log.write(f"정밀 EDT backend: {precise_edt_backend_name(params.dpi_x, params.dpi_y)}")
        if xy_dpi_is_equal(params.dpi_x, params.dpi_y) and cv2 is None:
            log.write("WARNING: OpenCV가 없어 SciPy로 대체합니다. 속도 향상은 'pip install opencv-python' 후 적용됩니다.")
    log.write(f"shell: {params.shell_mm:g} mm (XY 외곽 + Z 상/하부 cap)")
    log.write(f"lattice width: {params.lattice_width_mm:g} mm")
    log.write(f"spacing: {params.spacing_mm:g} mm")
    log.write(f"layer thickness: {params.layer_thickness_mm:g} mm")
    log.write(f"lattice type: {params.lattice_type}")
    log.write(f"pattern: {params.pattern}")
    log.write(f"shell method: {params.shell_method}")
    log.write(f"workers: {params.workers}")
    log.write(f"axes: {params.axes}  (xy=수직 격벽, xyz=3D 선격자: Z-strut + Z주기 XY edge)")
    log.write("격자 원점 offset: X=0, Y=0 고정")
    log.write("Z축 연결성: 모든 layer에 동일 XY origin/spacing 적용")
    log.write("========================================================")

    for w in warnings:
        log.write(f"WARNING: {w}")

    stats = Stats()
    cache: Dict[Tuple, np.ndarray] = {}
    start = time.time()

    # 이미지 크기 목록을 먼저 읽고, unique shape별 lattice mask를 미리 생성한다.
    # 이렇게 하면 병렬 처리 중 cache 생성 충돌이 없고, lattice 생성 비용도 1회로 줄어든다.
    unique_shapes = {(height, width)}
    if layer_stack is None:
        for src in images[1:]:
            with open_layer(src) as im:
                unique_shapes.add((im.height, im.width))
        if len(unique_shapes) > 1:
            log.write("WARNING: layer 이미지 크기가 서로 다릅니다.")
            log.write("         Z축 고정 격자는 각 이미지의 좌상단을 원점으로 적용됩니다.")
            log.write("         진짜 build 좌표 고정을 원하면 모든 layer가 같은 캔버스 크기여야 합니다.")

    for shape_hw in sorted(unique_shapes):
        _ = make_lattice_mask_cached(cache, shape_hw, params)
        if 'z' in params.axes.lower():
            # Warm every phase before worker threads can read the shared cache.
            fn = make_3d_hex_line_lattice_mask_cached if params.pattern.lower() in ['헥사고날','육각','hex','hexagonal','honeycomb'] else make_3d_square_line_lattice_mask_cached
            fn(cache, shape_hw, params, 1)
            phase = (params.spacing_mm / params.layer_thickness_mm)
            for index in {1, max(1,int(round(phase))), max(1,int(round(phase))+1)}:
                fn(cache, shape_hw, params, index)


    log.write(f"unique image size 수: {len(unique_shapes)}")
    log.write(f"lattice mask precompute 완료")

    # 3D stack 기준 Z방향 상/하부 shell/cap mask를 미리 계산한다.
    # 이 mask가 있어야 XY 외벽뿐 아니라 모델의 위/아래 방향 shell도 보존된다.
    mask_cache_temp = tempfile.TemporaryDirectory(prefix="bjt_lattice_masks_", ignore_cleanup_errors=True)
    z_shell_masks_packed = xy_shell_masks_packed = material_masks_packed = None
    try:
        z_shell_masks_packed, xy_shell_masks_packed, material_masks_packed, shell_shape_hw = compute_z_shell_masks_cached(
            images, params, log, cancel_event, Path(mask_cache_temp.name)
        )
        if params.shell_method.strip().lower().startswith("빠름"):
            log.write("속도 모드: 빠름 erosion shell 사용 - 대각선/곡면 오차가 큰 근사 모드")
        else:
            log.write(f"속도 모드: 고속 정밀 EDT - {precise_edt_backend_name(params.dpi_x, params.dpi_y)}")

        def process_indexed(item):
            i, src = item
            dst = outputs[i - 1]
            check_cancel(cancel_event)
            shell_h, shell_w = shell_shape_hw
            z_shell_mask = unpack_bool_mask(z_shell_masks_packed[i - 1], shell_w)
            xy_shell_mask = unpack_bool_mask(xy_shell_masks_packed[i - 1], shell_w)
            material_mask = unpack_bool_mask(material_masks_packed[i - 1], shell_w)
            if (z_shell_mask.shape != (shell_h, shell_w) or
                    xy_shell_mask.shape != (shell_h, shell_w) or
                    material_mask.shape != (shell_h, shell_w)):
                raise ValueError(f"사전 계산 mask 크기 불일치: {src.name}")
            stat, _ = process_one_image(
                src,
                dst,
                params,
                cache,
                cancel_event,
                layer_index=i,
                z_shell_mask=z_shell_mask,
                xy_shell_mask=xy_shell_mask,
                material_mask=material_mask,
            )
            return i, src, stat

        workers = max(1, int(params.workers))
        completed = 0

        if workers <= 1:
            for i, src in enumerate(images, start=1):
                check_cancel(cancel_event)
                i, src, stat = process_indexed((i, src))
                check_cancel(cancel_event)

                completed += 1
                stats.add(
                    stat["input_material_px"],
                    stat["output_material_px"],
                    stat["shell_px"],
                    stat["interior_px"],
                    stat["lattice_px"],
                    stat.get("xy_plane_px", 0),
                    stat.get("z_shell_px", 0),
                )

                elapsed = time.time() - start
                per = elapsed / max(1, completed)
                remain = per * (len(images) - completed)
                pct = completed / len(images) * 100.0
                log.progress(pct, f"{completed:,}/{len(images):,} ETA {format_seconds(remain)}")

                if completed == 1:
                    log.write("--- 첫 layer 변환 기준 ---")
                    log.write(f"shell width 참고값: X={stat['shell_width_x_px']} px, Y={stat['shell_width_y_px']} px")
                    log.write(f"lattice width: X={stat['lattice_width_x_px']} px, Y={stat['lattice_width_y_px']} px")
                    log.write(f"spacing: X={stat['spacing_x_px']} px, Y={stat['spacing_y_px']} px")
                    log.write("-------------------------")

                if completed % 20 == 0 or completed == len(images):
                    r = stats.ratios()
                    log.write(
                        f"progress {completed:,}/{len(images):,} | "
                        f"material ratio={r['output_material_ratio_to_input']:.3f}, "
                        f"empty/removed={r['removed_void_ratio_to_input']*100:.2f}%"
                    )
        else:
            # 중요:
            # 이전 버전은 모든 layer 작업을 한 번에 executor에 제출했다.
            # 그래서 중단 버튼을 눌러도 이미 큐에 들어간 작업들이 계속 실행되어 중단이 늦었다.
            # 여기서는 최대 workers*2개 정도만 pending 상태로 유지하고,
            # 취소 이벤트가 켜지면 pending future를 cancel()하고 더 이상 제출하지 않는다.
            max_pending = max(workers * 2, workers)
            image_iter = iter(enumerate(images, start=1))
            futures = {}

            def submit_more(ex):
                while len(futures) < max_pending:
                    check_cancel(cancel_event)
                    try:
                        item = next(image_iter)
                    except StopIteration:
                        return
                    fut = ex.submit(process_indexed, item)
                    futures[fut] = item

            with ThreadPoolExecutor(max_workers=workers) as ex:
                try:
                    submit_more(ex)

                    while futures:
                        check_cancel(cancel_event)

                        # 짧은 timeout으로 반복 확인해야 중단 버튼 반응이 빨라진다.
                        done = []
                        for fut in list(futures):
                            if fut.done():
                                done.append(fut)

                        if not done:
                            time.sleep(0.05)
                            continue

                        for fut in done:
                            item = futures.pop(fut)
                            check_cancel(cancel_event)
                            i, src, stat = fut.result()
                            check_cancel(cancel_event)

                            completed += 1
                            stats.add(
                                stat["input_material_px"],
                                stat["output_material_px"],
                                stat["shell_px"],
                                stat["interior_px"],
                                stat["lattice_px"],
                                stat.get("xy_plane_px", 0),
                                stat.get("z_shell_px", 0),
                            )

                            elapsed = time.time() - start
                            per = elapsed / max(1, completed)
                            remain = per * (len(images) - completed)
                            pct = completed / len(images) * 100.0
                            log.progress(pct, f"{completed:,}/{len(images):,} ETA {format_seconds(remain)}")

                            if completed == 1:
                                log.write("--- 첫 완료 layer 변환 기준 ---")
                                log.write(f"shell width 참고값: X={stat['shell_width_x_px']} px, Y={stat['shell_width_y_px']} px")
                                log.write(f"lattice width: X={stat['lattice_width_x_px']} px, Y={stat['lattice_width_y_px']} px")
                                log.write(f"spacing: X={stat['spacing_x_px']} px, Y={stat['spacing_y_px']} px")
                                log.write("-------------------------")

                            if completed % 20 == 0 or completed == len(images):
                                r = stats.ratios()
                                log.write(
                                    f"progress {completed:,}/{len(images):,} | "
                                    f"material ratio={r['output_material_ratio_to_input']:.3f}, "
                                    f"empty/removed={r['removed_void_ratio_to_input']*100:.2f}%"
                                )

                        submit_more(ex)

                except CancelledError:
                    for fut in futures:
                        fut.cancel()
                    # Python 3.9+ 에서 대기 중 future 취소
                    try:
                        ex.shutdown(wait=False, cancel_futures=True)
                    except TypeError:
                        ex.shutdown(wait=False)
                    log.write(f"중단 처리: 완료 {completed:,}/{len(images):,}, 대기 작업 취소 요청")
                    raise

        total_elapsed = time.time() - start
        r = stats.ratios()

        log.write("")
        log.write("================ 최종 변환 요약 ================")
        log.write(f"처리 layer 수: {stats.layer_count:,}")
        log.write(f"원본 프린팅 픽셀 수: {stats.input_material_px:,}")
        log.write(f"변환 후 프린팅 픽셀 수: {stats.output_material_px:,}")
        log.write(f"제거/빈 공간 픽셀 수: {stats.removed_px:,}")
        log.write(f"shell 픽셀 수(XY 외곽): {stats.shell_px:,}")
        log.write(f"Z shell/cap 픽셀 수: {stats.z_shell_px:,}")
        log.write(f"interior 픽셀 수: {stats.interior_px:,}")
        log.write(f"lattice 픽셀 수: {stats.lattice_px:,}")
        log.write(f"Z주기 XY hex-edge layer 픽셀 수: {stats.xy_plane_px:,}")
        log.write(f"최종 재료 / 원본 프린팅 영역 비율: {r['output_material_ratio_to_input']:.4f}")
        log.write(f"원본 대비 비어있는 공간 비율: {r['removed_void_ratio_to_input']*100:.2f}%")
        log.write(f"XY shell / 원본 비율: {r['shell_ratio_to_input']*100:.2f}%")
        log.write(f"Z shell/cap / 원본 비율: {r['z_shell_ratio_to_input']*100:.2f}%")
        log.write(f"lattice / 원본 비율: {r['lattice_ratio_to_input']*100:.2f}%")
        log.write(f"lattice / interior 비율: {r['lattice_ratio_to_interior']*100:.2f}%")
        log.write(f"XY hex-edge / 원본 비율: {r['xy_plane_ratio_to_input']*100:.2f}%")
        log.write(f"XY hex-edge / interior 비율: {r['xy_plane_ratio_to_interior']*100:.2f}%")
        log.write(f"소요 시간: {format_seconds(total_elapsed)}")
        log.write("최종 판정 참고: 동일 캔버스 크기와 동일 XY origin을 유지했다면 Z축 연결 격자가 구현됩니다.")
        log.write("================================================")
        log.progress(100, "complete")


    finally:
        for store in (z_shell_masks_packed, xy_shell_masks_packed, material_masks_packed):
            _close_memmap_store(store)
        _cleanup_mask_cache_temp(mask_cache_temp, log)
    if layer_stack is not None:
        return layer_stack.with_images(outputs)
