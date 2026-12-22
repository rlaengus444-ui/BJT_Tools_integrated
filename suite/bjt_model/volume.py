"""Read reconstruction stacks and map mask indices to physical coordinates."""

from __future__ import annotations

import math
import shutil
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from layer_numbers import ambiguous, number as extract_last_number
from layer_pixels import estimate_decode, grayscale, layer_memory, open_layer

from .common import IMAGE_EXTS as SUPPORTED_EXTS, Logger, _bjt_workers, check_cancel, find_images, natural_key


def dpi_to_mm_per_px(dpi: float) -> float:
    if dpi <= 0:
        raise ValueError("DPI는 0보다 커야 합니다.")
    return 25.4 / float(dpi)


def otsu_threshold_from_hist(hist: np.ndarray) -> int:
    hist = np.asarray(hist, dtype=np.float64)
    total = hist.sum()
    if total <= 0:
        return 128
    bins = np.arange(256, dtype=np.float64)
    sum_total = float(np.dot(hist, bins))
    weight_bg = 0.0
    sum_bg = 0.0
    max_variance = -1.0
    best = 128
    for threshold in range(256):
        weight_bg += hist[threshold]
        if weight_bg <= 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg <= 0:
            break
        sum_bg += threshold * hist[threshold]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best = threshold
    return int(best)


def safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            candidate = (target_dir / member.filename).resolve()
            if target_resolved != candidate and target_resolved not in candidate.parents:
                raise ValueError(f"안전하지 않은 ZIP 경로가 포함되어 있습니다: {member.filename}")
        zf.extractall(target_dir)


class PreparedInput:
    """폴더/ZIP 입력을 동일한 이미지 목록으로 준비."""

    def __init__(self, input_path: Path, recursive: bool):
        self.input_path = Path(input_path)
        self.recursive = recursive
        self._temp: Optional[tempfile.TemporaryDirectory] = None
        self.root: Optional[Path] = None
        self.images: List[Path] = []

    def __enter__(self) -> "PreparedInput":
        p = self.input_path
        if not p.exists():
            raise FileNotFoundError(f"입력 경로가 없습니다: {p}")

        if p.is_file() and p.suffix.lower() == ".zip":
            self._temp = tempfile.TemporaryDirectory(prefix="slice_to_stl_")
            self.root = Path(self._temp.name)
            safe_extract_zip(p, self.root)
            self.images = find_images(self.root, recursive=True)
        elif p.is_dir():
            self.root = p
            self.images = find_images(p, recursive=self.recursive)
        elif p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            self.root = p.parent
            self.images = find_images(p.parent, recursive=False)
        else:
            raise ValueError("입력은 이미지 폴더, 이미지 파일 또는 ZIP 파일이어야 합니다.")

        if not self.images:
            raise FileNotFoundError("입력에서 지원 이미지 파일을 찾지 못했습니다.")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None


@dataclass(frozen=True)
class LayerItem:
    path: Optional[Path]
    number: Optional[int]


@dataclass(frozen=True)
class ResolvedBinary:
    threshold: int
    print_is_white: bool


@dataclass(frozen=True)
class Params:
    input_path: Path
    output_stl: Path
    dpi_x: float
    dpi_y: float
    layer_thickness_mm: float
    auto_threshold: bool
    threshold: int
    polarity: str                 # 자동 / 흰색 / 검정색
    recursive: bool
    respect_number_gaps: bool
    crop_xy: bool
    crop_empty_z: bool
    crop_margin_px: int
    center_xy: bool
    surface_mode: str             # 원본 충실형 / 표면 보간형 / 약한 스무딩형
    mesh_mode: str                # 원본 충실형의 고속 병합 / 호환성 우선
    workers: int
    max_triangles: Optional[int]


@dataclass(frozen=True)
class BBox:
    xmin: int
    xmax: int
    ymin: int
    ymax: int
    zmin: int
    zmax: int
    full_w: int
    full_h: int

    @property
    def width(self) -> int:
        return self.xmax - self.xmin

    @property
    def height(self) -> int:
        return self.ymax - self.ymin

    @property
    def layers(self) -> int:
        return self.zmax - self.zmin + 1


@dataclass
class PackedMaskStore:
    """입력 이미지를 한 번만 디코딩해 보관하는 디스크 bit-pack 캐시."""
    path: Path
    array: np.memmap
    layer_count: int
    full_h: int
    full_w: int
    bytes_per_row: int

    def flush(self) -> None:
        self.array.flush()


@dataclass(frozen=True)
class ModelingGrid:
    width: int
    height: int
    x_pitch_mm: float
    y_pitch_mm: float
    source_x_pitch_mm: float
    source_y_pitch_mm: float
    physical_width_mm: float
    physical_height_mm: float
    x_offset_mm: float
    y_offset_mm: float
    subdivision_x: int
    subdivision_y: int
    x_indices: Optional[np.ndarray]
    y_indices: Optional[np.ndarray]

    @property
    def is_refined(self) -> bool:
        return self.x_indices is not None or self.y_indices is not None


def build_modeling_grid(bbox: BBox, params: Params) -> ModelingGrid:
    """원본 픽셀 격자를 한 점도 바꾸지 않는 native modeling grid.

    STL은 실수 좌표를 저장할 수 있으므로 0.05 mm 같은 별도 격자로
    업샘플링할 필요가 없습니다. 각 픽셀 경계 x=n*(25.4/DPI)를 그대로
    기록하는 것이 원본 정보 보존과 처리 속도 모두에 가장 정확합니다.
    """
    source_x = dpi_to_mm_per_px(params.dpi_x)
    source_y = dpi_to_mm_per_px(params.dpi_y)
    physical_w = bbox.width * source_x
    physical_h = bbox.height * source_y

    # 크롭 후에도 위치가 바뀌지 않도록 원본 전체 캔버스 기준 오프셋 사용.
    x_offset = bbox.xmin * source_x
    y_offset = bbox.ymin * source_y
    if params.center_xy:
        x_offset -= bbox.full_w * source_x / 2.0
        y_offset -= bbox.full_h * source_y / 2.0

    return ModelingGrid(
        width=bbox.width, height=bbox.height,
        x_pitch_mm=source_x, y_pitch_mm=source_y,
        source_x_pitch_mm=source_x, source_y_pitch_mm=source_y,
        physical_width_mm=physical_w, physical_height_mm=physical_h,
        x_offset_mm=x_offset, y_offset_mm=y_offset,
        subdivision_x=1, subdivision_y=1,
        x_indices=None, y_indices=None,
    )


class CoordinateMap:
    def __init__(self, grid: ModelingGrid, zsp: float):
        self.xsp = grid.x_pitch_mm
        self.ysp = grid.y_pitch_mm
        self.zsp = zsp
        self.xoff = grid.x_offset_mm
        self.yoff = grid.y_offset_mm

    def xyz(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        return (
            self.xoff + x * self.xsp,
            self.yoff + y * self.ysp,
            z * self.zsp,
        )


def build_layer_items(images: List[Path], respect_gaps: bool, log: Optional[Logger] = None) -> List[LayerItem]:
    images = sorted(images, key=natural_key)
    items: List[LayerItem]

    if respect_gaps:
        numbered = [(extract_last_number(p), p) for p in images]
        if any(number is None or ambiguous(path) for number, path in numbered):
            if log:
                log.write("WARNING: 층 번호가 없거나 모호한 파일명이 있어 번호 누락층 반영을 사용하지 않습니다.")
            items = [LayerItem(p, extract_last_number(p)) for p in images]
        else:
            number_map: Dict[int, Path] = {}
            duplicate = False
            for number, path in numbered:
                assert number is not None
                if number in number_map:
                    duplicate = True
                    break
                number_map[number] = path
            if duplicate:
                if log:
                    log.write("WARNING: 동일한 레이어 번호가 중복되어 번호 누락층 반영을 사용하지 않습니다.")
                items = [LayerItem(p, extract_last_number(p)) for p in images]
            else:
                nmin = min(number_map)
                nmax = max(number_map)
                total = nmax - nmin + 1
                if total > max(200_000, len(images) * 50):
                    raise ValueError(
                        f"파일명 번호 범위가 지나치게 큽니다: {nmin}~{nmax} ({total:,}개 레이어)\n"
                        "번호 누락층 반영을 끄거나 파일명을 확인하세요."
                    )
                items = [LayerItem(number_map.get(number), number) for number in range(nmin, nmax + 1)]
                missing = total - len(images)
                if log and missing:
                    log.write(f"파일명 번호 누락을 빈 레이어로 반영: {missing:,}개")
    else:
        items = [LayerItem(p, extract_last_number(p)) for p in images]

    return items


def sample_histogram_and_border(items: Sequence[LayerItem], max_samples: int = 20,
                                *, background: int = 0) -> Tuple[np.ndarray, List[float]]:
    actual = [item.path for item in items if item.path is not None]
    if not actual:
        return np.zeros(256, dtype=np.int64), []
    if len(actual) <= max_samples:
        selected = actual
    else:
        indices = np.linspace(0, len(actual) - 1, max_samples, dtype=int)
        selected = [actual[int(i)] for i in indices]

    hist = np.zeros(256, dtype=np.int64)
    border_means: List[float] = []
    for path in selected:
        assert path is not None
        with open_layer(path) as image:
            estimate = estimate_decode(image) + image.width * image.height
            with layer_memory(estimate):
                arr = np.asarray(grayscale(image, background), dtype=np.uint8)
                stride = max(1, int(math.sqrt(max(1, arr.size // 2_000_000))))
                hist += np.bincount(arr[::stride, ::stride].ravel(), minlength=256)
                if arr.shape[0] >= 2 and arr.shape[1] >= 2:
                    border = np.concatenate((arr[0], arr[-1], arr[1:-1, 0], arr[1:-1, -1]))
                    border_means.append(float(np.median(border)))
                del arr
    return hist, border_means


def resolve_binary_settings(params: Params, items: Sequence[LayerItem], log: Logger) -> ResolvedBinary:
    if not params.auto_threshold and params.polarity in ("흰색", "검정색"):
        return ResolvedBinary(max(0, min(255, int(params.threshold))), params.polarity == "흰색")
    hist, border_values = sample_histogram_and_border(
        items, background=255 if params.polarity == "검정색" else 0,
    )
    threshold = otsu_threshold_from_hist(hist) if params.auto_threshold else int(params.threshold)
    threshold = max(0, min(255, threshold))

    if params.polarity == "흰색":
        print_is_white = True
    elif params.polarity == "검정색":
        print_is_white = False
    else:
        # 이미지 테두리를 배경으로 보고, 배경 반대쪽을 재료로 판단.
        border = float(np.median(border_values)) if border_values else 0.0
        print_is_white = border < threshold
        log.write(f"자동 전경 판별: 테두리 중간값={border:.1f} → {'흰색' if print_is_white else '검정색'} 영역을 재료로 사용")

    if params.auto_threshold:
        log.write(f"자동 Otsu 임계값: {threshold}")
    return ResolvedBinary(threshold=threshold, print_is_white=print_is_white)


def load_mask_full(path: Path, threshold: int, print_is_white: bool, expected_size: Tuple[int, int],
                   cancel_event=None) -> np.ndarray:
    with open_layer(path) as image:
        if image.size != expected_size:
            raise ValueError(
                f"모든 레이어 이미지 크기가 같아야 합니다.\n"
                f"기준 크기: {expected_size}, 다른 이미지: {path.name} {image.size}"
            )
        estimate = estimate_decode(image) + 2 * image.width * image.height
        with layer_memory(estimate, lambda: check_cancel(cancel_event)):
            gray = grayscale(image, background=0 if print_is_white else 255)
            arr = np.asarray(gray, dtype=np.uint8)
            return arr >= threshold if print_is_white else arr <= threshold


def bbox_worker_cached(
    index: int,
    item: LayerItem,
    threshold: int,
    print_is_white: bool,
    expected_size: Tuple[int, int],
    cancel_event=None,
) -> Tuple[int, bool, int, int, int, int, Optional[np.ndarray]]:
    if item.path is None:
        return index, False, 0, 0, 0, 0, None
    mask = load_mask_full(item.path, threshold, print_is_white, expected_size, cancel_event)
    packed = np.packbits(mask, axis=1)
    if not np.any(mask):
        return index, False, 0, 0, 0, 0, packed
    rows = np.flatnonzero(np.any(mask, axis=1))
    cols = np.flatnonzero(np.any(mask, axis=0))
    return index, True, int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1, packed


def load_cached_model_mask(
    store: PackedMaskStore,
    absolute_index: int,
    bbox: BBox,
    grid: ModelingGrid,
) -> np.ndarray:
    byte0 = bbox.xmin // 8
    byte1 = (bbox.xmax + 7) // 8
    packed = np.asarray(store.array[absolute_index, bbox.ymin:bbox.ymax, byte0:byte1], dtype=np.uint8)
    bits = np.unpackbits(packed, axis=1)
    offset = bbox.xmin - byte0 * 8
    mask = bits[:, offset:offset + bbox.width].astype(bool, copy=False)
    if mask.shape != (grid.height, grid.width):
        raise RuntimeError(f"캐시 격자 복원 오류: {mask.shape} != {(grid.height, grid.width)}")
    return np.ascontiguousarray(mask, dtype=bool)


def load_cropped_mask(
    item: LayerItem,
    bbox: BBox,
    resolved: ResolvedBinary,
) -> np.ndarray:
    if item.path is None:
        return np.zeros((bbox.height, bbox.width), dtype=bool)
    full = load_mask_full(item.path, resolved.threshold, resolved.print_is_white, (bbox.full_w, bbox.full_h))
    mask = full[bbox.ymin:bbox.ymax, bbox.xmin:bbox.xmax]
    return np.ascontiguousarray(mask, dtype=bool)


def load_model_mask(
    item: LayerItem,
    bbox: BBox,
    resolved: ResolvedBinary,
    grid: ModelingGrid,
) -> np.ndarray:
    """원본 이진 마스크를 확대·축소 없이 그대로 반환."""
    mask = load_cropped_mask(item, bbox, resolved)
    if mask.shape != (grid.height, grid.width):
        raise RuntimeError(
            f"원본 격자 보존 오류: mask={mask.shape}, grid={(grid.height, grid.width)}"
        )
    return np.ascontiguousarray(mask, dtype=bool)


def validate_params(params: Params) -> None:
    if params.dpi_x <= 0 or params.dpi_y <= 0:
        raise ValueError("X/Y DPI는 0보다 커야 합니다.")
    if params.layer_thickness_mm <= 0:
        raise ValueError("레이어 두께는 0보다 커야 합니다.")
    if not 0 <= params.threshold <= 255:
        raise ValueError("임계값은 0~255 범위여야 합니다.")
    if params.crop_margin_px < 0:
        raise ValueError("Crop 여백은 0 이상이어야 합니다.")
    if params.workers < 1:
        raise ValueError("Workers는 1 이상이어야 합니다.")
    if params.surface_mode not in ("원본 충실형", "표면 보간형", "약한 스무딩형", "레이어 출력 전용"):
        raise ValueError("올바르지 않은 표면 생성 방식입니다.")
    if params.mesh_mode not in ("고속 병합", "호환성 우선"):
        raise ValueError("올바르지 않은 원본형 STL 경계 방식입니다.")
    if params.output_stl.suffix.lower() != ".stl":
        raise ValueError("출력 파일 확장자는 .stl이어야 합니다.")


def scan_bbox_cached(items,params,resolved,log,cancel_event,cache_path,*,expected_size=None):
    first=next((x.path for x in items if x.path is not None),None)
    if first is None:raise ValueError('실제 이미지 레이어가 없습니다.')
    if expected_size is None:
        with open_layer(first) as im:
            expected_size = im.size
    w, h = expected_size
    n=len(items);bpr=(w+7)//8;cache_path.parent.mkdir(parents=True,exist_ok=True)
    size=n*h*bpr
    if shutil.disk_usage(cache_path.parent).free<size+256*1024**2:raise OSError('재구성 mask 캐시 디스크 공간이 부족합니다.')
    arr=np.memmap(cache_path,np.uint8,'w+',shape=(n,h,bpr))
    xmin=w;ymin=h;xmax=0;ymax=0;zmin=n;zmax=-1
    workers=_bjt_workers(params.workers,w*h,8)
    try:
        next_i=0;pending={}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done in range(n):
                check_cancel(cancel_event)
                while next_i<n and len(pending)<workers:
                    i = next_i
                    pending[i] = pool.submit(
                        bbox_worker_cached, i, items[i], resolved.threshold, resolved.print_is_white,
                        expected_size, cancel_event,
                    )
                    next_i += 1
                i,filled,x0,x1,y0,y1,packed=pending.pop(done).result()
                if packed is not None:arr[i]=packed
                else:arr[i]=0
                if filled:
                    xmin=min(xmin,x0);xmax=max(xmax,x1);ymin=min(ymin,y0);ymax=max(ymax,y1);zmin=min(zmin,i);zmax=max(zmax,i)
                if done%25==0 or done+1==n:log.progress(20.*(done+1)/n,f'입력 검사/캐시 {done+1:,}/{n:,}')
        if zmax<0:raise ValueError('슬라이스에 재료가 없습니다.')
        margin=max(0,params.crop_margin_px)
        if params.crop_xy:xmin=max(0,xmin-margin);xmax=min(w,xmax+margin);ymin=max(0,ymin-margin);ymax=min(h,ymax+margin)
        else:xmin,xmax,ymin,ymax=0,w,0,h
        if not params.crop_empty_z:zmin,zmax=0,n-1
        arr.flush()
        return BBox(xmin,xmax,ymin,ymax,zmin,zmax,w,h),PackedMaskStore(cache_path,arr,n,h,w,bpr)
    except BaseException:
        arr._mmap.close();cache_path.unlink(missing_ok=True);raise
