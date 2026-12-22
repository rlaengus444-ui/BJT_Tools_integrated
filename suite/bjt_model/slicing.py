"""Sample model sections at layer and pixel centers and write binary slices."""

from __future__ import annotations

import math
import os
import shutil
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import trimesh
from numba import njit
from PIL import Image
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from layer_pixels import validate_size
from slice_file_safety import input_stamps, reserve_folders

from .common import (
    MODEL_EXTS, Logger, PipelineParams, _bjt_workers, check_cancel, clear_generated_images,
    dpi_to_mm, format_seconds,
)


@dataclass(frozen=True)
class SliceGrid:
    x_origin_mm: float
    y_origin_mm: float
    width_px: int
    height_px: int
    x_pitch_mm: float
    y_pitch_mm: float
    layer_count: int
    layer_thickness_mm: float
    model_height_mm: float

    @property
    def physical_width_mm(self) -> float:
        return self.width_px * self.x_pitch_mm

    @property
    def physical_height_mm(self) -> float:
        return self.height_px * self.y_pitch_mm


UNIT_SCALE = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "inch": 25.4,
}


@dataclass(frozen=True)
class ModelFileSnapshot:
    parent: Path
    parent_id: tuple[int, int]
    stamp: tuple

    @classmethod
    def capture(cls, path: Path):
        parent = path.parent.resolve(strict=True)
        info = parent.stat()
        return cls(parent, (info.st_dev, info.st_ino), input_stamps([path])[path])


def load_mesh_mm(path: Path, input_unit: str, log: Logger, *,
                 expected: ModelFileSnapshot | None = None) -> trimesh.Trimesh:
    if not path.exists():
        raise FileNotFoundError(f"입력 모델 파일이 없습니다: {path}")
    if path.suffix.lower() not in MODEL_EXTS:
        raise ValueError("지원 모델 형식: STL, OBJ, PLY, OFF, 3MF, GLB, GLTF")

    with reserve_folders("3D 모델 읽기", read=[path.parent]) as refresh:
        snapshot = ModelFileSnapshot.capture(path)
        if expected is not None and snapshot != expected:
            raise RuntimeError(f"불러오기 전에 3D 모델 파일이 바뀌었습니다. {path}")
        loaded = trimesh.load(path, process=False)
        refresh()
        if ModelFileSnapshot.capture(path) != snapshot:
            raise RuntimeError(f"불러오는 동안 3D 모델 파일이 바뀌었습니다. {path}")
    if isinstance(loaded, trimesh.Scene):
        meshes = []
        for node in loaded.graph.nodes_geometry:
            try:
                transform, name = loaded.graph[node]
                geometry = loaded.geometry[name]
                if not isinstance(geometry, trimesh.Trimesh):
                    continue
                matrix = np.asarray(transform, dtype=np.float64)
                if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
                        or not np.array_equal(matrix[3], (0, 0, 0, 1))):
                    raise ValueError("유한한 4×4 아핀 변환이 필요합니다.")
                instance = geometry.copy()
                instance.apply_transform(matrix)
                if not np.isfinite(instance.vertices).all():
                    raise ValueError("변환한 정점에 유한하지 않은 좌표가 있습니다.")
                meshes.append(instance)
            except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
                raise ValueError(f"모델 배치 변환을 적용할 수 없습니다. {node} · {exc}") from exc
        if not meshes:
            raise ValueError("모델 파일에서 삼각형 메시를 찾지 못했습니다.")
        mesh = trimesh.util.concatenate(meshes)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise ValueError(f"지원하지 않는 모델 객체입니다: {type(loaded).__name__}")

    mesh = mesh.copy()
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("모델 메시가 비어 있습니다.")

    scale = UNIT_SCALE.get(input_unit)
    if scale is None:
        raise ValueError(f"알 수 없는 입력 단위: {input_unit}")
    if scale != 1.0:
        mesh.apply_scale(scale)

    mesh.merge_vertices()
    mesh.remove_unreferenced_vertices()
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    extents = bounds[1] - bounds[0]
    if np.any(~np.isfinite(extents)) or np.any(extents <= 0):
        raise ValueError(f"유효하지 않은 모델 크기입니다: {extents}")

    log.write("")
    log.write("================ 모델 정보 ================")
    log.write(f"입력 모델: {path}")
    log.write(f"입력 단위: {input_unit} → 내부 mm 변환 배율 {scale:g}")
    log.write(f"정점: {len(mesh.vertices):,} | 면: {len(mesh.faces):,}")
    log.write(f"크기: X={extents[0]:.6f}, Y={extents[1]:.6f}, Z={extents[2]:.6f} mm")
    log.write(f"watertight: {'예' if mesh.is_watertight else '아니오'}")
    if not mesh.is_watertight:
        log.write("WARNING: 메시가 닫힌 형상이 아닙니다. 일부 레이어가 열리거나 비어 보일 수 있습니다.")
    log.write("===========================================")
    return mesh


def build_slice_grid(
    mesh: trimesh.Trimesh,
    dpi_x: float,
    dpi_y: float,
    layer_thickness_mm: float,
    margin_px: int,
) -> Tuple[trimesh.Trimesh, SliceGrid]:
    x_pitch = dpi_to_mm(dpi_x)
    y_pitch = dpi_to_mm(dpi_y)
    t = float(layer_thickness_mm)
    if t <= 0:
        raise ValueError("레이어 두께는 0보다 커야 합니다.")

    mesh = mesh.copy()
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    # 슬라이싱 및 최종 재구성에서 바닥이 정확히 Z=0이 되도록 평행이동.
    mesh.apply_translation((0.0, 0.0, -float(bounds[0, 2])))
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    height = float(bounds[1, 2] - bounds[0, 2])
    layer_count = max(1, int(math.ceil(height / t - 1e-12)))

    margin = max(0, int(margin_px))
    # 모델 최소 경계를 pixel edge로 직접 사용한다. 세계좌표 0에 억지로 snap하면
    # 경계가 pixel center와 겹치는 경우 한 축이 1 px 커지거나 작아질 수 있다.
    # 최소 경계부터 원본 피치로 양자화하면 입력 형상의 정보 손실과 비대칭을 최소화한다.
    core_width = max(1, int(math.ceil((float(bounds[1, 0]) - float(bounds[0, 0])) / x_pitch - 1e-12)))
    core_height = max(1, int(math.ceil((float(bounds[1, 1]) - float(bounds[0, 1])) / y_pitch - 1e-12)))
    x0 = float(bounds[0, 0]) - margin * x_pitch
    y0 = float(bounds[0, 1]) - margin * y_pitch
    width = core_width + 2 * margin
    height_px = core_height + 2 * margin

    grid = SliceGrid(
        x_origin_mm=x0,
        y_origin_mm=y0,
        width_px=width,
        height_px=height_px,
        x_pitch_mm=x_pitch,
        y_pitch_mm=y_pitch,
        layer_count=layer_count,
        layer_thickness_mm=t,
        model_height_mm=height,
    )
    return mesh, grid


def _world_polygon(poly: Polygon, transform: np.ndarray) -> Polygon:
    def tx(coords: Iterable[Sequence[float]]) -> np.ndarray:
        arr = np.asarray(coords, dtype=np.float64)
        hom = np.column_stack((arr[:, :2], np.zeros(len(arr)), np.ones(len(arr))))
        return (transform @ hom.T).T[:, :2]

    exterior = tx(poly.exterior.coords)
    holes = [tx(ring.coords) for ring in poly.interiors]
    return Polygon(exterior, holes)


def _polygon_parts(geom) -> Iterable[Polygon]:
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        for g in geom.geoms:
            yield from _polygon_parts(g)
    elif isinstance(geom, GeometryCollection):
        for g in geom.geoms:
            yield from _polygon_parts(g)


def _has_near_duplicate_outer_contours(path2d, grid: SliceGrid) -> Tuple[bool, str]:
    """section_multiplane의 드문 중복 contour 오류를 감지한다.

    비수밀 또는 복잡한 STL에서 trimesh.section_multiplane이 특정 Z 한 층에
    거의 같은 외곽 contour를 두 번 반환하는 경우가 있다. 현재 래스터화는
    even-odd(XOR) 규칙을 사용하므로 이런 중복 외곽은 서로 지워져 한 층이
    거의 검게 되는 문제가 생긴다.

    정상적인 외곽/내부-hole 쌍은 경계 bounds가 같을 수 없으므로,
    큰 contour 두 개의 bounds가 픽셀의 1/4 이내로 같고 실제 면적도
    거의 완전히 겹칠 때만 중복으로 판정한다.
    """
    if path2d is None:
        return False, ""

    try:
        loops = list(path2d.polygons_closed)
    except Exception:
        repaired = path2d.copy()
        repaired.process()
        loops = list(repaired.polygons_closed)

    min_area = max(
        float(grid.x_pitch_mm * grid.y_pitch_mm) * 4.0,
        1e-10,
    )
    polygons: List[Polygon] = []
    for loop in loops:
        try:
            poly = make_valid(Polygon(np.asarray(loop.exterior.coords, dtype=np.float64)[:, :2]))
        except Exception:
            continue
        for part in _polygon_parts(poly):
            if not part.is_empty and float(part.area) >= min_area:
                polygons.append(part)

    if len(polygons) < 2:
        return False, ""

    bounds_tol = max(float(grid.x_pitch_mm), float(grid.y_pitch_mm)) * 0.25
    for i in range(len(polygons) - 1):
        a = polygons[i]
        area_a = float(a.area)
        for j in range(i + 1, len(polygons)):
            b = polygons[j]
            area_b = float(b.area)
            ratio = min(area_a, area_b) / max(area_a, area_b)
            if ratio < 0.98:
                continue

            if max(abs(float(x) - float(y)) for x, y in zip(a.bounds, b.bounds)) > bounds_tol:
                continue

            try:
                overlap = float(a.intersection(b).area) / max(min(area_a, area_b), 1e-15)
            except Exception:
                continue
            if overlap >= 0.995:
                detail = (
                    f"거의 동일한 contour 2개 감지 "
                    f"(area={area_a:.6f}/{area_b:.6f} mm², overlap={overlap*100:.3f}%)"
                )
                return True, detail

    return False, ""


def _single_plane_section_2d(mesh: trimesh.Trimesh, z_mm: float):
    """배치 단면이 의심스러울 때 해당 Z만 독립적으로 다시 계산한다."""
    path3d = mesh.section(
        plane_origin=(0.0, 0.0, float(z_mm)),
        plane_normal=(0.0, 0.0, 1.0),
    )
    if path3d is None:
        return None
    if hasattr(path3d, "to_2D"):
        path2d, _ = path3d.to_2D()
    else:
        path2d, _ = path3d.to_planar()
    return path2d


@njit(cache=True, nogil=True)
def _scanline_rasterize_rings(
    ring_x: np.ndarray,
    ring_y: np.ndarray,
    offsets: np.ndarray,
    x_origin: float,
    y_origin: float,
    x_pitch: float,
    y_pitch: float,
    width: int,
    height: int,
) -> np.ndarray:
    """정수 pixel-center에 대한 exact even-odd scanline rasterizer.

    경계점은 내부로 포함하지 않으며, 기존 Shapely contains_xy와 같은 픽셀 중심
    판정 규칙을 사용한다. Numba nopython/nogil로 실행되어 형상 정밀도는 그대로이고
    Python 객체 및 전체 meshgrid 생성 비용만 제거한다.
    """
    out = np.zeros((height, width), dtype=np.uint8)
    total_edges = 0
    min_v = 1.0e300
    max_v = -1.0e300
    for r in range(offsets.shape[0] - 1):
        a = offsets[r]
        b = offsets[r + 1]
        n = b - a
        if n < 3:
            continue
        closed = ring_x[b - 1] == ring_x[a] and ring_y[b - 1] == ring_y[a]
        total_edges += n - 1 if closed else n
        for k in range(a, b):
            v = (ring_y[k] - y_origin) / y_pitch - 0.5
            if v < min_v:
                min_v = v
            if v > max_v:
                max_v = v
    if total_edges <= 0:
        return out

    row0 = max(0, int(math.ceil(min_v)))
    row1 = min(height, int(math.ceil(max_v)))
    intersections = np.empty(total_edges, dtype=np.float64)

    for row in range(row0, row1):
        y = y_origin + (row + 0.5) * y_pitch
        count = 0
        for r in range(offsets.shape[0] - 1):
            a = offsets[r]
            b = offsets[r + 1]
            n = b - a
            if n < 3:
                continue
            closed = ring_x[b - 1] == ring_x[a] and ring_y[b - 1] == ring_y[a]
            edge_count = n - 1 if closed else n
            for e in range(edge_count):
                i = a + e
                j = a if e == edge_count - 1 else i + 1
                ya = ring_y[i]
                yb = ring_y[j]
                # half-open vertex rule: horizontal edge 제외, shared vertex 중복 방지
                if (ya > y) != (yb > y):
                    xa = ring_x[i]
                    xb = ring_x[j]
                    intersections[count] = xa + (y - ya) * (xb - xa) / (yb - ya)
                    count += 1
        if count < 2:
            continue
        xs = np.sort(intersections[:count])
        for q in range(count // 2):
            left = xs[2 * q]
            right = xs[2 * q + 1]
            if right < left:
                tmp = left
                left = right
                right = tmp
            # pixel center가 left보다 엄격히 크고 right보다 엄격히 작은 index 범위
            u_left = (left - x_origin) / x_pitch - 0.5
            u_right = (right - x_origin) / x_pitch - 0.5
            x0 = int(math.floor(u_left)) + 1
            x1 = int(math.ceil(u_right))
            if x0 < 0:
                x0 = 0
            if x1 > width:
                x1 = width
            if x0 < x1:
                out[row, x0:x1] = 1
    return out


# Strict boundary semantics: contains excludes horizontal edges as well as sloped edges.
# Original scanline filled some pixels exactly on horizontal exterior/hole boundaries.


@njit(cache=True,nogil=True)
def _bjt_clear_horizontal_boundary(out,rx,ry,offsets,x0,y0,dx,dy):
    h,w=out.shape
    for ring in range(len(offsets)-1):
        begin=offsets[ring];end=offsets[ring+1]
        if end-begin<3:continue
        for i in range(begin,end):
            j=begin if i+1==end else i+1
            if ry[i]!=ry[j]:continue
            row=int(round((ry[i]-y0)/dy-.5))
            if row<0 or row>=h or y0+(row+.5)*dy!=ry[i]:continue
            lo=min(rx[i],rx[j]);hi=max(rx[i],rx[j])
            left=max(0,int(math.floor((lo-x0)/dx-.5))-1)
            right=min(w,int(math.ceil((hi-x0)/dx-.5))+2)
            for col in range(left,right):
                x=x0+(col+.5)*dx
                if lo<=x<=hi:out[row,col]=0
    return out


def _scanline_rasterize_rings_exact(rx,ry,offsets,x0,y0,dx,dy,width,height):
    out=_scanline_rasterize_rings(rx,ry,offsets,x0,y0,dx,dy,width,height)
    return _bjt_clear_horizontal_boundary(out,rx,ry,offsets,x0,y0,dx,dy)


def _rasterize_polygon_scanline(poly: Polygon, grid: SliceGrid) -> np.ndarray:
    rings = [poly.exterior, *poly.interiors]
    total = sum(len(r.coords) for r in rings)
    ring_x = np.empty(total, dtype=np.float64)
    ring_y = np.empty(total, dtype=np.float64)
    offsets = np.empty(len(rings) + 1, dtype=np.int64)
    offsets[0] = 0
    cursor = 0
    for i, ring in enumerate(rings):
        coords = np.asarray(ring.coords, dtype=np.float64)
        n = len(coords)
        ring_x[cursor:cursor + n] = coords[:, 0]
        ring_y[cursor:cursor + n] = coords[:, 1]
        cursor += n
        offsets[i + 1] = cursor
    return _scanline_rasterize_rings_exact(
        ring_x, ring_y, offsets,
        grid.x_origin_mm, grid.y_origin_mm,
        grid.x_pitch_mm, grid.y_pitch_mm,
        grid.width_px, grid.height_px,
    ).astype(bool, copy=False)


def _warmup_exact_rasterizer() -> float:
    """첫 실제 레이어에서 JIT 지연이 멈춤처럼 보이지 않도록 미리 컴파일."""
    started = time.time()
    x = np.asarray([0.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    y = np.asarray([0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
    offsets = np.asarray([0, 5], dtype=np.int64)
    _scanline_rasterize_rings_exact(x, y, offsets, 0.0, 0.0, 0.1, 0.1, 2, 2)
    return time.time() - started


def rasterize_path_center_sample(path2d, grid: SliceGrid, cancel_event: threading.Event) -> np.ndarray:
    """단면 polygon을 기존과 동일한 픽셀 중심 규칙으로 고속 이진화."""
    mask = np.zeros((grid.height_px, grid.width_px), dtype=bool)
    if path2d is None:
        return mask

    transform = np.asarray(path2d.metadata.get("to_3D", np.eye(4)), dtype=np.float64)
    try:
        planar_loops = list(path2d.polygons_closed)
    except Exception:
        path2d = path2d.copy()
        path2d.process()
        planar_loops = list(path2d.polygons_closed)

    for planar in planar_loops:
        check_cancel(cancel_event)
        loop = Polygon(np.asarray(planar.exterior.coords, dtype=np.float64)[:, :2])
        world = make_valid(_world_polygon(loop, transform))
        for poly in _polygon_parts(world):
            if poly.is_empty or poly.area <= 0:
                continue
            mask ^= _rasterize_polygon_scanline(poly, grid)
    return mask


def write_1bit_bmp(packed: np.ndarray, width: int, height: int, path: Path) -> None:
    """Write an uncompressed top-down 1-bit BMP directly from np.packbits rows.

    Pixels are identical to PIL mode-1 BMP, but this avoids per-image Pillow encoder overhead.
    """
    p=np.ascontiguousarray(packed,dtype=np.uint8)
    bpr=(int(width)+7)//8
    if p.shape != (int(height), bpr):
        raise ValueError(f'packed BMP shape mismatch {p.shape} != {(int(height),bpr)}')
    stride=(bpr+3)&~3
    off=62
    image_bytes=stride*int(height)
    file_bytes=off+image_bytes
    with open(path,'wb',buffering=1024*1024) as f:
        f.write(struct.pack('<2sIHHI',b'BM',file_bytes,0,0,off))
        f.write(struct.pack('<IiiHHIIiiII',40,int(width),-int(height),1,1,0,image_bytes,2835,2835,2,2))
        f.write(bytes((0,0,0,0,255,255,255,0)))
        if stride == bpr:
            f.write(p.tobytes(order='C'))
        else:
            rows=np.zeros((int(height),stride),dtype=np.uint8)
            rows[:,:bpr]=p
            f.write(rows.tobytes(order='C'))


def _save_packed_slice(packed: np.ndarray, width: int, height: int, path: Path, image_format: str, one_bit: bool) -> None:
    p=np.ascontiguousarray(packed,dtype=np.uint8)
    fmt=str(image_format).upper()
    if one_bit:
        if fmt == 'BMP':
            write_1bit_bmp(p,int(width),int(height),path); return
        im=Image.frombytes('1',(int(width),int(height)),p.tobytes(order='C'))
        im.save(path,format='PNG',compress_level=1,optimize=False); return
    # User-requested preserved intermediates retain the legacy 8-bit 0/255 representation.
    mask=np.unpackbits(p,axis=1,count=int(width)).astype(np.uint8,copy=False)*np.uint8(255)
    im=Image.fromarray(mask,mode='L')
    if fmt == 'PNG': im.save(path,format='PNG',compress_level=1,optimize=False)
    else: im.save(path,format='BMP')


def _link_or_copy_slice(src,dst,*,allow_link=True):
    src=Path(src);dst=Path(dst)
    if src.resolve()==dst.resolve():return True
    if allow_link:
        try:
            os.link(src,dst)
            return True
        except FileExistsError:
            raise
        except OSError:
            pass
    created = False
    try:
        with src.open("rb") as source, dst.open("xb") as target:
            created = True
            shutil.copyfileobj(source, target)
        return False
    except FileExistsError:
        raise
    except OSError:
        if created:
            dst.unlink(missing_ok=True)
        return False


def slice_model_to_images(
    model_path: Path,
    output_dir: Path,
    params: PipelineParams,
    log: Logger,
    cancel_event: threading.Event,
    progress_start: float = 0.0,
    progress_end: float = 24.0,
    *,
    expected_input: ModelFileSnapshot | None = None,
) -> SliceGrid:
    mesh = load_mesh_mm(model_path, params.input_unit, log, expected=expected_input)
    mesh, grid = build_slice_grid(
        mesh, params.dpi_x, params.dpi_y, params.layer_thickness_mm, params.slice_margin_px
    )
    validate_size((grid.width_px, grid.height_px))
    clear_generated_images(output_dir)

    ext = '.png' if params.intermediate_format == 'PNG' else '.bmp'
    internal_1bit = not bool(params.save_raw_slices)
    log.write('')
    log.write('=============== 슬라이싱 조건 ===============')
    log.write(f'DPI: X={params.dpi_x:g}, Y={params.dpi_y:g}')
    log.write(f'픽셀 피치: X={grid.x_pitch_mm:.9f}, Y={grid.y_pitch_mm:.9f} mm')
    log.write(f'레이어 두께: {grid.layer_thickness_mm:g} mm')
    log.write(f'캔버스: {grid.width_px:,} × {grid.height_px:,} px')
    log.write(f'캔버스 실제 크기: X={grid.physical_width_mm:.3f}, Y={grid.physical_height_mm:.3f} mm')
    log.write(f'레이어 수: {grid.layer_count:,} | 양자화 Z={grid.layer_count*grid.layer_thickness_mm:.3f} mm')
    logical_px=int(grid.width_px)*int(grid.height_px)*int(grid.layer_count)
    log.write(f'전체 raster workload: {logical_px/1e9:.2f} Gpixel · 8-bit stack={logical_px/1024**3:.1f} GiB · 1-bit={logical_px/8/1024**3:.1f} GiB')
    log.write('샘플링: 각 레이어 중심 단면 + 픽셀 중심 포함 판정')
    if internal_1bit:
        log.write('임시 raw slice: 인접 mask bit 동일 시 hardlink 재사용')
        log.write('임시 raw slice: 1-bit 저장 (재로딩 0/255 pixel은 8-bit와 bitwise 동일)')
    log.write('============================================')

    jit_time = _warmup_exact_rasterizer()
    log.write(f'정밀 scanline JIT 준비: {format_seconds(jit_time)} (첫 실행만 발생 가능)')
    log.write('래스터 엔진: Numba exact scanline (기존 픽셀 중심 결과와 동일)')

    started = time.time()
    batch = max(1, min(int(params.batch_layers), 2*_bjt_workers(params.workers, grid.width_px*grid.height_px, 12)))
    epsilon = max(1e-9, grid.layer_thickness_mm * 1e-7)
    raster_workers = _bjt_workers(min(int(params.workers),8), grid.width_px*grid.height_px, 12)
    completed = 0
    physical_writes = 0
    repeated_layers = 0
    hardlinks = 0
    prev_mask = None
    prev_path = None

    def raster_job(index: int, path2d):
        check_cancel(cancel_event)
        mask=rasterize_path_center_sample(path2d, grid, cancel_event)
        return index, np.packbits(mask,axis=1)

    with ThreadPoolExecutor(max_workers=raster_workers) as raster_pool:
        for batch_start in range(0, grid.layer_count, batch):
            check_cancel(cancel_event)
            batch_end = min(grid.layer_count, batch_start + batch)
            centers = (np.arange(batch_start, batch_end, dtype=np.float64) + 0.5) * grid.layer_thickness_mm
            centers = np.minimum(centers, max(epsilon, grid.model_height_mm - epsilon))
            sections = mesh.section_multiplane(
                plane_origin=(0.0, 0.0, 0.0), plane_normal=(0.0, 0.0, 1.0), heights=centers,
            )
            prepared = []
            for local, path2d in enumerate(sections):
                check_cancel(cancel_event)
                index = batch_start + local
                z_center = float(centers[local])
                suspicious, reason = _has_near_duplicate_outer_contours(path2d, grid)
                if suspicious:
                    log.write(f'WARNING: {index+1:,}층(Z={z_center:.6f} mm) 배치 단면 이상 감지: {reason}')
                    log.write('         해당 층을 독립 단면 계산으로 자동 재처리합니다.')
                    path2d = _single_plane_section_2d(mesh, z_center)
                prepared.append((index, path2d))

            futs = [raster_pool.submit(raster_job, i, p) for i, p in prepared]
            results = {}
            while futs:
                fut=futs.pop(0)
                check_cancel(cancel_event)
                i, mask=fut.result()
                results[int(i)]=mask

            # Exact equality must be checked in layer order. No hash/tolerance is used.
            for index in range(batch_start, batch_end):
                check_cancel(cancel_event)
                packed = results.pop(index)
                dst = output_dir / f'{index+1:06d}{ext}'
                same = prev_mask is not None and packed.shape == prev_mask.shape and bool(np.array_equal(packed, prev_mask))
                if same and prev_path is not None and prev_path.exists():
                    repeated_layers += 1
                    if _link_or_copy_slice(prev_path, dst, allow_link=internal_1bit):
                        hardlinks += 1
                    else:
                        if not dst.exists():
                            _save_packed_slice(packed,grid.width_px,grid.height_px,dst,params.intermediate_format,internal_1bit)
                        physical_writes += 1
                else:
                    _save_packed_slice(packed,grid.width_px,grid.height_px,dst,params.intermediate_format,internal_1bit)
                    physical_writes += 1
                prev_mask = packed
                prev_path = dst
                completed += 1
                if completed == 1 or completed % 25 == 0 or completed == grid.layer_count:
                    elapsed = time.time() - started
                    remain = elapsed / max(1, completed) * (grid.layer_count - completed)
                    pct = progress_start + (progress_end-progress_start)*completed/grid.layer_count
                    log.progress(pct, f'1/3 모델 슬라이싱 {completed:,}/{grid.layer_count:,} | ETA {format_seconds(remain)}')

    log.write(f'v4.1 exact repeated layer: {repeated_layers:,}/{grid.layer_count:,} · physical image writes={physical_writes:,} · hardlinks={hardlinks:,}')
    return grid
