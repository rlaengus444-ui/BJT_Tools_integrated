"""SEM 이미지 명암 분석기 v65 · 통합 실행 환경용."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, simpledialog, ttk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore
except Exception:
    DND_FILES = None
    TkinterDnD = None


APP_TITLE = "SEM 이미지 명암 분석기 v65"
SUPPORTED_FILETYPES = [
    ("지원 이미지", "*.png *.jpg *.jpeg *.gif *.bmp *.tif *.tiff *.webp"),
    ("PNG", "*.png"),
    ("JPEG", "*.jpg *.jpeg"),
    ("GIF", "*.gif"),
    ("BMP", "*.bmp"),
    ("TIFF", "*.tif *.tiff"),
    ("WebP", "*.webp"),
    ("모든 파일", "*.*"),
]

GROUP_PALETTE = [
    (230, 25, 75),    # red
    (60, 180, 75),    # green
    (0, 130, 200),    # blue
    (245, 130, 48),   # orange
    (145, 30, 180),   # purple
    (70, 240, 240),   # cyan
    (240, 50, 230),   # magenta
    (210, 245, 60),   # lime
    (250, 190, 212),  # pink
    (0, 128, 128),    # teal
    (220, 190, 255),  # lavender
    (170, 110, 40),   # brown
    (255, 250, 200),  # beige
    (128, 0, 0),      # maroon
    (170, 255, 195),  # mint
    (128, 128, 0),    # olive
    (255, 215, 180),  # apricot
    (0, 0, 128),      # navy
    (128, 128, 128),  # gray
    (255, 255, 255),  # white
]


@dataclass
class ImageData:
    array: np.ndarray
    bit_depth: int
    channels: int
    max_value: int
    preview_rgb8: np.ndarray
    source_description: str
    source_dpi: tuple[float, float] | None = None

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])


@dataclass
class Sample:
    point: tuple[int, int]
    raw_value: tuple[int, ...]


@dataclass
class SampleGroup:
    group_id: str
    name: str
    display_color: tuple[int, int, int]
    samples: list[Sample] = field(default_factory=list)


@dataclass
class AnalysisResult:
    group_id: str
    name: str
    display_color: tuple[int, int, int]
    pixels: int
    percent: float
    sample_count: int
    representative_raw: tuple[int, ...]
    rule: str
    mean_value: float | None = None
    std_value: float | None = None


@dataclass
class GaussianMixture1D:
    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    thresholds: tuple[int, ...]



def read_file_bytes(path: Path) -> np.ndarray:
    return np.fromfile(str(path), dtype=np.uint8)


def normalize_dpi(value: object) -> tuple[float, float] | None:
    """Pillow가 반환한 DPI 값을 안전한 (x_dpi, y_dpi) 튜플로 정리한다."""
    try:
        if value is None:
            return None

        if isinstance(value, (int, float)):
            x_dpi = y_dpi = float(value)
        elif isinstance(value, (tuple, list)) and len(value) >= 2:
            x_dpi = float(value[0])
            y_dpi = float(value[1])
        else:
            return None

        if (
            not np.isfinite(x_dpi)
            or not np.isfinite(y_dpi)
            or x_dpi <= 0
            or y_dpi <= 0
        ):
            return None

        return (x_dpi, y_dpi)
    except (TypeError, ValueError, OverflowError):
        return None


def format_dpi(dpi: tuple[float, float] | None) -> str:
    if dpi is None:
        return "DPI 메타데이터 없음"
    return f"{dpi[0]:.2f}×{dpi[1]:.2f} DPI"


def load_image_preserve_depth(path: Path) -> ImageData:
    """
    8/16-bit PNG, TIFF 등을 원본 비트 깊이로 읽는다.
    GIF는 첫 번째 프레임을 8-bit RGB로 읽는다.
    """
    suffix = path.suffix.lower()

    source_dpi: tuple[float, float] | None = None
    try:
        with Image.open(path) as metadata_image:
            source_dpi = normalize_dpi(metadata_image.info.get("dpi"))
    except Exception:
        source_dpi = None

    if suffix == ".gif":
        with Image.open(path) as opened:
            opened.seek(0)
            rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        return ImageData(
            array=rgb,
            bit_depth=8,
            channels=3,
            max_value=255,
            preview_rgb8=rgb.copy(),
            source_description="GIF 첫 프레임 / 8-bit RGB",
            source_dpi=source_dpi,
        )

    buffer = read_file_bytes(path)
    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)

    if decoded is None:
        raise ValueError("이미지를 읽지 못했습니다. 지원 형식인지 확인하세요.")

    if decoded.dtype == np.uint8:
        bit_depth = 8
        max_value = 255
    elif decoded.dtype == np.uint16:
        bit_depth = 16
        max_value = 65535
    else:
        # 예외적 형식은 실제 최소/최대값을 보존해 uint16로 정규화한다.
        arr = decoded.astype(np.float64)
        low = float(np.nanmin(arr))
        high = float(np.nanmax(arr))
        if high <= low:
            decoded = np.zeros_like(arr, dtype=np.uint16)
        else:
            decoded = np.clip((arr - low) / (high - low) * 65535.0, 0, 65535).astype(np.uint16)
        bit_depth = 16
        max_value = 65535

    if decoded.ndim == 2:
        array = decoded
        channels = 1
        description = f"{bit_depth}-bit Grayscale"

    elif decoded.ndim == 3 and decoded.shape[2] == 1:
        array = decoded[:, :, 0]
        channels = 1
        description = f"{bit_depth}-bit Grayscale"

    elif decoded.ndim == 3 and decoded.shape[2] == 3:
        array = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        channels = 3
        description = f"{bit_depth}-bit RGB"

    elif decoded.ndim == 3 and decoded.shape[2] == 4:
        bgra = decoded
        bgr = bgra[:, :, :3].astype(np.float64)
        alpha = bgra[:, :, 3:4].astype(np.float64) / max_value
        white = np.full_like(bgr, max_value, dtype=np.float64)
        composite = bgr * alpha + white * (1.0 - alpha)
        composite = np.clip(np.rint(composite), 0, max_value).astype(decoded.dtype)
        array = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
        channels = 3
        description = f"{bit_depth}-bit RGBA → 흰 배경 RGB"

    else:
        raise ValueError(f"지원하지 않는 이미지 배열 형식입니다: shape={decoded.shape}")

    preview = make_preview_rgb8(array, max_value)
    return ImageData(
        array=array,
        bit_depth=bit_depth,
        channels=channels,
        max_value=max_value,
        preview_rgb8=preview,
        source_description=description,
        source_dpi=source_dpi,
    )


def percentile_scale_to_uint8(channel: np.ndarray, max_value: int) -> np.ndarray:
    """
    미리보기 전용 자동 대비 변환.
    실제 분석 데이터에는 적용하지 않는다.
    """
    channel_f = channel.astype(np.float32)
    if channel_f.size == 0:
        return np.zeros(channel.shape, dtype=np.uint8)

    low, high = np.percentile(channel_f, [0.5, 99.5])
    if high <= low:
        low, high = 0.0, float(max_value)

    scaled = (channel_f - low) / max(high - low, 1e-12)
    return np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)


def make_preview_rgb8(array: np.ndarray, max_value: int) -> np.ndarray:
    if array.ndim == 2:
        gray8 = percentile_scale_to_uint8(array, max_value)
        return np.repeat(gray8[:, :, None], 3, axis=2)

    channels = [
        percentile_scale_to_uint8(array[:, :, index], max_value)
        for index in range(3)
    ]
    return np.stack(channels, axis=2)


def raw_to_gray_native(image_data: ImageData) -> np.ndarray:
    if image_data.channels == 1:
        return image_data.array

    return cv2.cvtColor(image_data.array, cv2.COLOR_RGB2GRAY)


def normalize_raw(array: np.ndarray, max_value: int) -> np.ndarray:
    return array.astype(np.float32) / float(max_value)


def color_features(
    array: np.ndarray,
    max_value: int,
    color_space: str,
) -> np.ndarray:
    """
    16-bit 데이터도 8-bit로 양자화하지 않고 float32 0~1로 변환한 뒤
    RGB 또는 CIELAB 특징값을 만든다.
    """
    normalized = normalize_raw(array, max_value)

    if array.ndim == 2:
        return normalized.reshape(-1, 1)

    if color_space == "Lab":
        lab = cv2.cvtColor(normalized, cv2.COLOR_RGB2LAB)
        return lab.reshape(-1, 3)

    return normalized.reshape(-1, 3)


def sample_raw_median(
    image_data: ImageData,
    x: int,
    y: int,
    radius: int,
) -> tuple[int, ...]:
    array = image_data.array
    height, width = array.shape[:2]

    x = min(max(int(x), 0), width - 1)
    y = min(max(int(y), 0), height - 1)
    radius = max(int(radius), 0)

    x0 = max(0, x - radius)
    x1 = min(width, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(height, y + radius + 1)

    patch = array[y0:y1, x0:x1]

    if image_data.channels == 1:
        value = int(np.rint(np.median(patch)))
        return (value,)

    values = np.rint(np.median(patch.reshape(-1, 3), axis=0)).astype(np.int64)
    return tuple(int(value) for value in values)


def raw_samples_to_features(
    raw_samples: list[tuple[int, ...]],
    channels: int,
    max_value: int,
    color_space: str,
) -> np.ndarray:
    sample_array = np.asarray(raw_samples)

    if channels == 1:
        return (sample_array.astype(np.float32) / max_value).reshape(-1, 1)

    rgb = sample_array.astype(np.float32).reshape(-1, 1, 3) / max_value

    if color_space == "Lab":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)

    return rgb.reshape(-1, 3)


def assign_nearest_reference(
    pixel_features: np.ndarray,
    reference_features: np.ndarray,
    chunk_size: int = 200_000,
) -> np.ndarray:
    labels = np.empty(len(pixel_features), dtype=np.int32)

    for start in range(0, len(pixel_features), chunk_size):
        end = min(start + chunk_size, len(pixel_features))
        chunk = pixel_features[start:end]
        distances = ((chunk[:, None, :] - reference_features[None, :, :]) ** 2).sum(axis=2)
        labels[start:end] = np.argmin(distances, axis=1)

    return labels


def representative_raw_value(group: SampleGroup) -> tuple[int, ...]:
    values = np.asarray([sample.raw_value for sample in group.samples], dtype=np.float64)
    representative = np.rint(np.median(values, axis=0)).astype(np.int64)
    return tuple(int(value) for value in representative)


def analyze_multi_sample(
    image_data: ImageData,
    groups: list[SampleGroup],
    color_space: str,
) -> tuple[np.ndarray, np.ndarray, list[AnalysisResult]]:
    """
    모든 표본점 중 가장 가까운 표본을 찾고,
    해당 표본이 속한 그룹으로 픽셀을 분류한다.
    그룹마다 여러 표본을 가질 수 있어 밝기/색 편차를 반영한다.
    """
    usable_groups = [group for group in groups if group.samples]
    if len(usable_groups) < 2:
        raise ValueError("표본이 있는 그룹이 최소 2개 필요합니다.")

    raw_samples: list[tuple[int, ...]] = []
    sample_to_group: list[int] = []

    for group_index, group in enumerate(usable_groups):
        for sample in group.samples:
            raw_samples.append(sample.raw_value)
            sample_to_group.append(group_index)

    pixel_features = color_features(
        image_data.array,
        image_data.max_value,
        color_space,
    )
    reference_features = raw_samples_to_features(
        raw_samples,
        image_data.channels,
        image_data.max_value,
        color_space,
    )

    nearest_sample = assign_nearest_reference(pixel_features, reference_features)
    sample_to_group_array = np.asarray(sample_to_group, dtype=np.int32)
    group_labels_flat = sample_to_group_array[nearest_sample]

    height, width = image_data.array.shape[:2]
    group_labels = group_labels_flat.reshape(height, width)

    segmented_rgb = np.empty((height, width, 3), dtype=np.uint8)
    results: list[AnalysisResult] = []
    total = int(group_labels_flat.size)

    for group_index, group in enumerate(usable_groups):
        mask = group_labels == group_index
        count = int(mask.sum())
        segmented_rgb[mask] = group.display_color

        results.append(
            AnalysisResult(
                group_id=group.group_id,
                name=group.name,
                display_color=group.display_color,
                pixels=count,
                percent=count / total * 100.0,
                sample_count=len(group.samples),
                representative_raw=representative_raw_value(group),
                rule=f"{color_space} 공간 / 최근접 표본",
            )
        )

    # 16-bit 라벨 마스크: 1, 2, 3... (0은 미사용)
    label_mask_uint16 = (group_labels.astype(np.uint16) + 1)
    return segmented_rgb, label_mask_uint16, results


def normalize_roi_rect(
    roi_rect: tuple[int, int, int, int] | None,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    if roi_rect is None:
        return None
    x0, y0, x1, y1 = [int(v) for v in roi_rect]
    x0 = min(max(x0, 0), width)
    x1 = min(max(x1, 0), width)
    y0 = min(max(y0, 0), height)
    y1 = min(max(y1, 0), height)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return x0, y0, x1, y1


def make_roi_mask(shape: tuple[int, int], roi_rect: tuple[int, int, int, int] | None) -> np.ndarray:
    height, width = shape
    rect = normalize_roi_rect(roi_rect, width, height)
    if rect is None:
        return np.ones((height, width), dtype=bool)
    x0, y0, x1, y1 = rect
    mask = np.zeros((height, width), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask



def apply_white_mask_to_labels(labels: np.ndarray) -> np.ndarray:
    """
    중간색(label 2) 픽셀 중 주변 8방향에서 밝은색(label 3)이 7개 이상이면
    밝은색으로 재분류한다. SEM 분석 결과에서 밝은 상 내부에 남는
    1픽셀성 중간색 점을 줄이기 위한 선택형 white mask 후처리다.
    """
    labels = np.asarray(labels, dtype=np.uint16)
    if labels.size == 0:
        return labels.copy()

    middle_mask = labels == 2
    if not np.any(middle_mask):
        return labels.copy()

    bright_mask = labels == 3
    valid_mask = labels > 0
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0

    bright_neighbors = cv2.filter2D(
        bright_mask.astype(np.uint8),
        cv2.CV_16S,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )
    valid_neighbors = cv2.filter2D(
        valid_mask.astype(np.uint8),
        cv2.CV_16S,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    # ROI/이미지 경계처럼 이웃이 너무 부족한 곳은 보수적으로 제외한다.
    to_bright = middle_mask & (valid_neighbors >= 7) & (bright_neighbors >= 7)
    if not np.any(to_bright):
        return labels.copy()

    corrected = labels.copy()
    corrected[to_bright] = 3
    return corrected




def apply_gray_mask_to_labels(labels: np.ndarray, radius: int = 3) -> np.ndarray:
    """
    밝은색(label 3) 단일 픽셀 중 반경 radius px 이내의 유효 이웃이
    모두 중간색(label 2)이면 중간색으로 재분류한다.

    - center 픽셀은 검사에서 제외한다.
    - ROI/이미지 경계처럼 반경 내 이웃이 부족한 곳은 보수적으로 제외한다.
    - radius=3이면 원형 3px 반경의 28개 이웃이 모두 중간색이어야 한다.
    """
    labels = np.asarray(labels, dtype=np.uint16)
    if labels.size == 0:
        return labels.copy()

    bright_mask = labels == 3
    if not np.any(bright_mask):
        return labels.copy()

    radius = max(1, int(radius))
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    kernel_bool = (x * x + y * y <= radius * radius)
    kernel_bool[radius, radius] = False
    expected_neighbors = int(kernel_bool.sum())
    if expected_neighbors <= 0:
        return labels.copy()

    kernel = kernel_bool.astype(np.uint8)
    middle_mask = labels == 2
    valid_mask = labels > 0

    middle_neighbors = cv2.filter2D(
        middle_mask.astype(np.uint8),
        cv2.CV_16S,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )
    valid_neighbors = cv2.filter2D(
        valid_mask.astype(np.uint8),
        cv2.CV_16S,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    to_middle = (
        bright_mask
        & (valid_neighbors == expected_neighbors)
        & (middle_neighbors == expected_neighbors)
    )
    if not np.any(to_middle):
        return labels.copy()

    corrected = labels.copy()
    corrected[to_middle] = 2
    return corrected


def analyze_threshold(
    image_data: ImageData,
    dark_threshold: int,
    bright_threshold: int,
    min_dark_area: int,
    roi_rect: tuple[int, int, int, int] | None = None,
    use_white_mask: bool = False,
    use_gray_mask: bool = False,
    gray_mask_radius: int = 3,
    class_names: list[str] | None = None,
    class_colors: list[tuple[int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[AnalysisResult]]:
    if not (0 <= dark_threshold < bright_threshold <= image_data.max_value):
        raise ValueError(
            f"임계값은 0 ≤ 어두운 경계 < 밝은 경계 ≤ {image_data.max_value} 조건이어야 합니다."
        )

    gray = raw_to_gray_native(image_data)
    roi_mask = make_roi_mask(gray.shape, roi_rect)
    roi_pixels = int(roi_mask.sum())
    if roi_pixels <= 0:
        raise ValueError("분석 영역에 유효한 픽셀이 없습니다.")

    dark_mask = (gray < dark_threshold) & roi_mask

    if min_dark_area > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            dark_mask.astype(np.uint8),
            connectivity=8,
        )
        cleaned = np.zeros_like(dark_mask, dtype=bool)
        for label_id in range(1, count):
            if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_dark_area:
                cleaned[labels == label_id] = True
        dark_mask = cleaned & roi_mask

    bright_mask = (gray >= bright_threshold) & roi_mask
    middle_mask = roi_mask & ~(dark_mask | bright_mask)

    label_mask = np.zeros(gray.shape, dtype=np.uint16)
    label_mask[dark_mask] = 1
    label_mask[middle_mask] = 2
    label_mask[bright_mask] = 3

    if use_white_mask:
        label_mask = apply_white_mask_to_labels(label_mask)

    if use_gray_mask:
        label_mask = apply_gray_mask_to_labels(label_mask, radius=gray_mask_radius)

    dark_mask = label_mask == 1
    middle_mask = label_mask == 2
    bright_mask = label_mask == 3

    masks = [dark_mask, middle_mask, bright_mask]
    default_names = ["어두운색", "중간색", "밝은색"]
    default_palette = [(0, 0, 0), (128, 128, 128), (255, 255, 255)]
    names = list(class_names) if class_names is not None else default_names
    palette = list(class_colors) if class_colors is not None else default_palette
    if len(names) != 3:
        names = default_names
    if len(palette) != 3:
        palette = default_palette

    if roi_rect is None:
        segmented = np.empty((*gray.shape, 3), dtype=np.uint8)
    else:
        # ROI 밖은 원본 미리보기를 어둡게 남겨서 분석 제외 영역을 구분한다.
        segmented = np.clip(image_data.preview_rgb8.astype(np.float32) * 0.35 + 35, 0, 255).astype(np.uint8)

    total = roi_pixels
    results: list[AnalysisResult] = []

    area_rule = "전체 이미지" if roi_rect is None else f"ROI {normalize_roi_rect(roi_rect, image_data.width, image_data.height)}"
    white_mask_rule = " / white mask" if use_white_mask else ""
    gray_mask_rule = f" / gray mask r={int(gray_mask_radius)}" if use_gray_mask else ""
    post_rule = f"{white_mask_rule}{gray_mask_rule}"
    rules = [
        f"밝기 < {dark_threshold} / {area_rule}{post_rule}",
        f"{dark_threshold} ≤ 밝기 < {bright_threshold} / {area_rule}{post_rule}",
        f"밝기 ≥ {bright_threshold} / {area_rule}{post_rule}",
    ]

    for index, (mask, name, color, rule) in enumerate(
        zip(masks, names, palette, rules),
        start=1,
    ):
        segmented[mask] = color
        label_mask[mask] = index
        count = int(mask.sum())
        if count > 0:
            class_values = gray[mask].astype(np.float64)
            mean_value = float(np.mean(class_values))
            std_value = float(np.std(class_values))
        else:
            mean_value = None
            std_value = None

        results.append(
            AnalysisResult(
                group_id=str(index),
                name=name,
                display_color=color,
                pixels=count,
                percent=count / total * 100.0,
                sample_count=0,
                representative_raw=(),
                rule=rule,
                mean_value=mean_value,
                std_value=std_value,
            )
        )

    return segmented, label_mask, results

def gaussian_smooth_1d(values: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """1차원 배열을 간단한 Gaussian 커널로 평활화한다."""
    data = np.asarray(values, dtype=np.float64)
    if data.size < 3 or sigma <= 0:
        return data.copy()

    radius = max(1, int(round(sigma * 3)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel /= max(float(kernel.sum()), 1e-12)
    padded = np.pad(data, (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _bin_to_native_value(index: int, bin_count: int, max_value: int) -> int:
    if bin_count <= 1:
        return 0
    return int(round(index / (bin_count - 1) * max_value))


def _weighted_quantile_bin(counts: np.ndarray, fraction: float) -> int:
    """히스토그램 누적비 기준 bin index를 반환한다."""
    total = float(np.sum(counts))
    if total <= 0:
        return 0
    fraction = min(max(float(fraction), 0.0), 1.0)
    return int(np.searchsorted(np.cumsum(counts), total * fraction))


def _find_local_maxima(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 3:
        return np.array([], dtype=np.int64)
    return np.where((values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:]))[0] + 1


def calculate_histogram_valley_thresholds(
    histogram: np.ndarray | None,
    max_value: int,
) -> tuple[int, int] | None:
    """
    픽셀 밝기 히스토그램에서 어두운/중간/밝은 피크 3개를 잡고,
    인접 피크 사이 valley point를 경계값으로 추정한다.

    v47 변경점:
    - carbon_peak 변수가 오른쪽 중간피크를 임시 carbon으로 잡은 경우에도,
      왼쪽 피크 위치가 충분히 낮지 않으면 0 근처 가상 dark peak를 넣는다.

    v46 변경점:
    - 보완 피크/shoulder 때문에 chosen이 3개가 되어도, 왼쪽 저밝기 피크가
      실제로 없다고 판단되면 0 근처 가상 dark peak를 강제로 포함한다.

    v45 변경점:
    - 피크가 2개만 검출되고 왼쪽 dark peak가 누락된 것으로 판단되면,
      0 근처/저밝기 샘플 구간을 가상 dark peak로 추가한다.
      카본 면적비가 너무 작아 실제 local peak로 잡히지 않는 SEM 이미지 보정용이다.

    v44 변경점:
    - 실제 화면에 표시하지는 않지만, 내부적으로 "분포도 plot 곡선"에 가까운
      log1p(histogram) 평활 곡선을 만든다.
    - 피크 검출은 linear count만 보지 않고 log-plot 곡선의 local peak/prominence를
      함께 본다. 그래서 카본/어두운 상의 면적비가 낮아 linear histogram에서
      묻히는 경우를 더 잘 잡는다.
    - threshold valley는 원본 count 기반 곡선과 log-plot 곡선을 함께 고려해,
      작은 노이즈 피크에 과민해지는 것을 줄인다.
    """
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    counts = np.maximum(counts, 0.0)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    bin_count = int(counts.size)
    total = float(counts.sum())
    cdf = np.cumsum(counts)

    low_bin = int(np.searchsorted(cdf, total * 0.001))
    high_bin = int(np.searchsorted(cdf, total * 0.995))
    low_bin = max(0, min(low_bin, bin_count - 3))
    high_bin = max(low_bin + 3, min(high_bin, bin_count - 2))

    fallback_dark_bin = _weighted_quantile_bin(counts, 0.3333)
    fallback_bright_bin = _weighted_quantile_bin(counts, 0.6667)

    # threshold valley용 linear 곡선. 기존 방식과의 결과 연속성을 위해 유지한다.
    linear_smooth = gaussian_smooth_1d(counts, sigma=2.5)
    linear_smooth = np.maximum(linear_smooth, 0.0)

    # 내부 분포도 plot 곡선. 어두운 상처럼 면적비가 낮은 피크를 살리기 위해
    # log1p(count)를 쓴다. 이 곡선은 표시하지 않고 peak picking에만 사용한다.
    plot_curve = gaussian_smooth_1d(np.log1p(counts), sigma=1.35)
    plot_curve = np.maximum(plot_curve, 0.0)

    search_linear = linear_smooth.copy()
    search_plot = plot_curve.copy()
    search_linear[:low_bin] = 0.0
    search_linear[high_bin + 1:] = 0.0
    search_plot[:low_bin] = 0.0
    search_plot[high_bin + 1:] = 0.0

    def local_maxima_with_edges(values: np.ndarray) -> np.ndarray:
        peaks = _find_local_maxima(values).astype(np.int64)
        extras: list[int] = []
        if values.size >= 2:
            if values[0] > 0 and values[0] >= values[1]:
                extras.append(0)
            if values[-1] > 0 and values[-1] >= values[-2]:
                extras.append(values.size - 1)
        if extras:
            peaks = np.unique(np.concatenate([peaks, np.asarray(extras, dtype=np.int64)]))
        return peaks

    plot_peaks = local_maxima_with_edges(search_plot)
    linear_peaks = local_maxima_with_edges(search_linear)
    peaks = np.unique(np.concatenate([plot_peaks, linear_peaks])).astype(np.int64)
    peaks = peaks[(peaks >= low_bin) & (peaks <= high_bin)]

    if peaks.size == 0:
        dark_bin, bright_bin = sorted((fallback_dark_bin, fallback_bright_bin))
        return (
            _bin_to_native_value(dark_bin, bin_count, max_value),
            _bin_to_native_value(bright_bin, bin_count, max_value),
        )

    active_span = max(1, high_bin - low_bin)
    min_peak_distance = max(4, bin_count // 24)
    support_radius = max(2, min_peak_distance // 3)

    plot_active = search_plot[low_bin:high_bin + 1]
    linear_active = search_linear[low_bin:high_bin + 1]
    plot_range = max(float(plot_active.max() - plot_active.min()), 1e-12)
    linear_max = max(float(linear_active.max()), 1.0)

    def peak_support(index: int) -> float:
        left = max(0, int(index) - support_radius)
        right = min(bin_count, int(index) + support_radius + 1)
        return float(counts[left:right].sum())

    def peak_prominence(curve: np.ndarray, index: int) -> float:
        index = int(index)
        left = max(low_bin, index - max(min_peak_distance, support_radius * 3))
        right = min(high_bin, index + max(min_peak_distance, support_radius * 3))
        left_min = float(np.min(curve[left:index + 1])) if index >= left else float(curve[index])
        right_min = float(np.min(curve[index:right + 1])) if right >= index else float(curve[index])
        return max(0.0, float(curve[index]) - max(left_min, right_min))

    def peak_score(index: int) -> float:
        # log-plot prominence가 핵심이고, linear count 높이와 support는 노이즈 억제용이다.
        support_fraction = min(1.0, peak_support(index) / max(total * 0.01, 1.0))
        prominence_fraction = peak_prominence(search_plot, index) / plot_range
        linear_fraction = float(search_linear[index]) / linear_max
        return 0.58 * prominence_fraction + 0.24 * linear_fraction + 0.18 * support_fraction

    # 카본/어두운색은 "가장 어두운 의미 있는 피크"로 본다.
    # 기존보다 왼쪽 탐색 범위를 약간 넓히고, log-plot prominence를 기준에 포함해
    # 낮은 dark peak가 중간상 shoulder에 묻히는 경우를 줄인다.
    carbon_search_end = int(round(low_bin + active_span * 0.52))
    carbon_search_end = max(low_bin + min_peak_distance, carbon_search_end)
    carbon_search_end = min(carbon_search_end, high_bin - min_peak_distance)
    if carbon_search_end <= low_bin:
        carbon_search_end = min(high_bin, low_bin + max(min_peak_distance, bin_count // 6))

    min_carbon_support = max(2.0, total * 0.00004)
    min_carbon_prominence = max(0.015, plot_range * 0.035)

    carbon_candidates: list[int] = []
    for peak in sorted(int(p) for p in peaks if low_bin <= int(p) <= carbon_search_end):
        support = peak_support(peak)
        prominence = peak_prominence(search_plot, peak)
        # 어두운 상은 실제 면적이 작을 수 있으므로 support 기준은 낮게 잡되,
        # prominence 또는 support 둘 중 하나는 충분해야 노이즈 bin을 피한다.
        if support >= min_carbon_support and (
            prominence >= min_carbon_prominence
            or support >= min_carbon_support * 4.0
            or search_linear[peak] >= linear_max * 0.004
        ):
            carbon_candidates.append(peak)

    if carbon_candidates:
        # 카본/어두운 상은 높은 peak가 아니라 "가장 어두운 의미 있는 peak"가 우선이다.
        # 오른쪽 shoulder가 더 높아도, 왼쪽에 support/prominence 기준을 통과한
        # 피크가 있으면 그 피크를 dark peak로 채택한다.
        carbon_peak = int(sorted(carbon_candidates)[0])
    else:
        # local maximum 형태가 약한 넓은 dark 분포도 고려한다.
        low_zone = np.arange(low_bin, carbon_search_end + 1, dtype=np.int64)
        if low_zone.size:
            candidate = int(low_zone[int(np.argmax(search_plot[low_zone]))])
            if peak_support(candidate) >= min_carbon_support:
                carbon_peak = candidate
            else:
                carbon_peak = None
        else:
            carbon_peak = None

    # 중간/밝은 피크는 carbon보다 오른쪽에서 score가 높은 분리 피크를 고른다.
    chosen: list[int] = []
    if carbon_peak is not None:
        chosen.append(int(carbon_peak))

    min_main_support = max(3.0, total * 0.00008)
    right_peaks = [
        int(p)
        for p in peaks
        if (carbon_peak is None or int(p) >= int(carbon_peak) + min_peak_distance)
        and peak_support(int(p)) >= min_main_support
        and (
            peak_prominence(search_plot, int(p)) >= max(0.012, plot_range * 0.025)
            or search_linear[int(p)] >= linear_max * 0.01
        )
    ]
    right_peaks = sorted(right_peaks, key=peak_score, reverse=True)

    for peak in right_peaks:
        if all(abs(peak - item) >= min_peak_distance for item in chosen):
            chosen.append(peak)
        if len(chosen) >= 3:
            break

    # 그래도 부족하면 linear/log 통합 score 기준으로 보완한다.
    if len(chosen) < 3:
        remaining = sorted(
            [int(p) for p in peaks if peak_support(int(p)) >= max(2.0, total * 0.00003)],
            key=lambda idx: peak_score(idx) - 0.04 * (idx / max(bin_count - 1, 1)),
            reverse=True,
        )
        for peak in remaining:
            if all(abs(peak - item) >= min_peak_distance for item in chosen):
                chosen.append(peak)
            if len(chosen) >= 3:
                break

    def artificial_near_zero_dark_peak(first_real_peak: int) -> int | None:
        """
        dark/carbon 상의 면적비가 너무 작으면 local peak로 검출되지 않고,
        중간/밝은 피크 2개만 남을 수 있다. 이때 0 근처의 실제 저밝기
        샘플 구간이 있으면 그 위치를, 없으면 0에 가까운 bin을 가상 dark peak로 둔다.

        이 가상 peak는 화면에 표시하지 않고 자동 임계값 계산에만 사용한다.
        """
        first_real_peak = int(first_real_peak)
        max_allowed = min(first_real_peak - min_peak_distance, bin_count - 1)
        if max_allowed < 0:
            return None

        # 256-bin 히스토그램 기준 앞쪽 12% 또는 첫 실제 피크의 절반 중
        # 더 넓은 쪽까지만 본다. 즉, 진짜 중간상 피크를 dark로 착각하지 않게
        # 가상 peak는 항상 0 근처/저밝기 구간에 제한한다.
        near_zero_limit = max(min_peak_distance, int(round(bin_count * 0.12)), first_real_peak // 2)
        near_zero_limit = min(max_allowed, near_zero_limit)
        if near_zero_limit < 0:
            return None

        low_zone = np.arange(0, near_zero_limit + 1, dtype=np.int64)
        if low_zone.size == 0:
            return None

        nonzero_zone = low_zone[counts[low_zone] > 0]
        if nonzero_zone.size > 0:
            # 실제 저밝기 픽셀이 조금이라도 있으면 그 구간에서 가장 뚜렷한
            # bin을 dark sample peak로 간주한다. log 곡선과 원 count를 함께 봐서
            # 단일 노이즈 bin에만 끌려가지 않게 한다.
            local_score = search_plot[nonzero_zone] + 0.08 * np.log1p(counts[nonzero_zone])
            candidate = int(nonzero_zone[int(np.argmax(local_score))])
        else:
            # 정말로 0 근처 count가 없으면 0 bin을 가상 peak로 둔다.
            # 이 경우 dark 영역은 거의 생기지 않고, 첫 valley만 안정적으로 만든다.
            candidate = 0

        candidate = max(0, min(candidate, max_allowed))
        if all(abs(candidate - item) >= min_peak_distance for item in chosen):
            return int(candidate)
        return None

    # v45 fallback:
    # 의미 있는 피크가 2개만 남고, 왼쪽 피크가 충분히 어두운 위치가 아니라면
    # dark/carbon peak가 면적비 부족으로 누락된 상황으로 보고 0 근처 가상 피크를 넣는다.
    if len(chosen) == 2:
        chosen = sorted(int(v) for v in chosen)
        first_real_peak = int(chosen[0])
        near_zero_guard = max(min_peak_distance, int(round(bin_count * 0.20)))
        dark_peak_already_present = first_real_peak <= near_zero_guard
        if not dark_peak_already_present:
            artificial_peak = artificial_near_zero_dark_peak(first_real_peak)
            if artificial_peak is not None:
                chosen.append(artificial_peak)

    if len(chosen) < 3:
        for fallback in (fallback_dark_bin, fallback_bright_bin):
            fallback = int(fallback)
            if all(abs(fallback - item) >= min_peak_distance for item in chosen):
                chosen.append(fallback)
            if len(chosen) >= 3:
                break

    # v46 strong fallback:
    # shoulder/보완 피크 때문에 개수는 3개가 되었더라도, 왼쪽 저밝기 피크가
    # 없으면 실제로는 중간/밝은 피크만 잡힌 것으로 보고 0 근처 가상 dark peak를 넣는다.
    # 이렇게 해야 어두운 상 면적비가 극히 작을 때 dark threshold가 중간 피크 내부로
    # 밀려 들어가는 문제를 막을 수 있다.
    if chosen:
        sorted_chosen_for_dark = sorted(int(v) for v in chosen)
        first_real_peak = int(sorted_chosen_for_dark[0])
        near_zero_guard = max(min_peak_distance, int(round(bin_count * 0.20)))
        dark_peak_already_present = first_real_peak <= near_zero_guard
        if not dark_peak_already_present:
            artificial_peak = artificial_near_zero_dark_peak(first_real_peak)
            if artificial_peak is not None:
                right_candidates = [
                    int(v) for v in sorted_chosen_for_dark
                    if int(v) >= artificial_peak + min_peak_distance
                ]
                # 오른쪽은 중간/밝은 피크 2개가 필요하다. 보완 과정에서 생긴
                # shoulder 피크가 끼어 있으면 위치상 가장 왼쪽과 가장 오른쪽을 우선 사용한다.
                if len(right_candidates) >= 2:
                    chosen = [int(artificial_peak), int(right_candidates[0]), int(right_candidates[-1])]
                elif len(right_candidates) == 1:
                    chosen = [int(artificial_peak), int(right_candidates[0])]
                else:
                    chosen = [int(artificial_peak)] + sorted_chosen_for_dark[:2]

    if len(chosen) < 3:
        dark_bin, bright_bin = sorted((fallback_dark_bin, fallback_bright_bin))
        return (
            _bin_to_native_value(dark_bin, bin_count, max_value),
            _bin_to_native_value(bright_bin, bin_count, max_value),
        )

    chosen = sorted(chosen[:3])
    left_peak, middle_peak, right_peak = chosen

    def valley_between(a: int, b: int) -> int:
        a, b = sorted((int(a), int(b)))
        if b <= a + 1:
            return int(round((a + b) / 2))
        zone = np.arange(a + 1, b, dtype=np.int64)
        if zone.size == 0:
            return int(round((a + b) / 2))

        margin = max(1, min((b - a) // 8, min_peak_distance // 2))
        core = zone[(zone >= a + margin) & (zone <= b - margin)]
        if core.size == 0:
            core = zone

        # linear valley만 쓰면 작은 dark peak가 무시될 수 있고,
        # log valley만 쓰면 노이즈에 흔들릴 수 있어 두 곡선을 정규화해 함께 본다.
        linear_zone = linear_smooth[core]
        plot_zone = plot_curve[core]
        linear_norm = linear_zone / max(float(np.max(linear_smooth[a:b + 1])), 1e-12)
        plot_norm = plot_zone / max(float(np.max(plot_curve[a:b + 1])), 1e-12)
        valley_score_curve = linear_norm + 0.35 * plot_norm

        min_value = float(valley_score_curve.min())
        candidates = core[valley_score_curve <= min_value * 1.000001 + 1e-12]
        center = (a + b) / 2.0
        return int(candidates[int(np.argmin(np.abs(candidates - center)))])

    dark_bin = valley_between(left_peak, middle_peak)
    bright_bin = valley_between(middle_peak, right_peak)

    if dark_bin >= bright_bin:
        dark_bin, bright_bin = sorted((fallback_dark_bin, fallback_bright_bin))

    dark_value = _bin_to_native_value(dark_bin, bin_count, max_value)
    bright_value = _bin_to_native_value(bright_bin, bin_count, max_value)

    if dark_value >= bright_value:
        gap = max(1, max_value // 100)
        dark_value = max(0, min(dark_value, max_value - gap))
        bright_value = min(max_value, max(dark_value + gap, bright_value))

    return dark_value, bright_value

def _native_value_to_bin(value: int, bin_count: int, max_value: int) -> int:
    if bin_count <= 1 or max_value <= 0:
        return 0
    return int(min(max(round(float(value) / float(max_value) * (bin_count - 1)), 0), bin_count - 1))


def refine_dark_threshold_to_rise_onset(
    histogram: np.ndarray | None,
    max_value: int,
    base_thresholds: tuple[int, int],
) -> int | None:
    """
    어두운 경계 보정.

    기본 valley(minimum) 값을 출발점으로 두고, 그 오른쪽에서 두 번째 피크로
    향하는 구간의 기울기를 본다. valley 주변의 완만한 기울기를 기준선으로
    삼은 뒤, 그 기준선보다 유의미하게 커지는 첫 지점을 보수적으로 어두운
    경계로 선택한다.

    의도:
    - minimum 부근의 완만한 저분포/tail 구간은 카본 쪽으로 포함
    - 이미 SiC 피크가 크게 상승한 뒤의 지점은 피함
    - dark threshold는 base valley보다 작은 쪽으로 이동하지 않음
    """
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    dark_base, bright_base = int(base_thresholds[0]), int(base_thresholds[1])
    if not (0 <= dark_base < bright_base <= max_value):
        return None

    bin_count = int(counts.size)
    dark_bin = _native_value_to_bin(dark_base, bin_count, max_value)
    bright_bin = _native_value_to_bin(bright_base, bin_count, max_value)
    if bright_bin <= dark_bin + 3:
        return dark_base

    smooth = gaussian_smooth_1d(np.maximum(counts, 0.0), sigma=2.5)
    smooth = np.maximum(smooth, 0.0)

    # valley 오른쪽에서 두 번째 피크(중간상/SiC 피크)를 추정한다.
    right_start = min(dark_bin + 1, bin_count - 1)
    right_end = max(right_start + 1, min(bright_bin, bin_count - 1))
    peaks = _find_local_maxima(smooth)
    right_peaks = [int(p) for p in peaks if right_start <= int(p) <= right_end]
    if right_peaks:
        middle_peak = max(right_peaks, key=lambda idx: smooth[idx])
    else:
        zone = np.arange(right_start, right_end + 1, dtype=np.int64)
        if zone.size == 0:
            return dark_base
        middle_peak = int(zone[int(np.argmax(smooth[zone]))])

    search_start = dark_bin
    search_end = min(middle_peak - 1, bright_bin - 1, bin_count - 2)
    if search_end <= search_start + 1:
        return dark_base

    raw_slope = np.diff(smooth)
    slope = gaussian_smooth_1d(raw_slope, sigma=0.9)
    zone_bins = np.arange(search_start, search_end + 1, dtype=np.int64)
    local_slope = slope[zone_bins]
    positive = local_slope[local_slope > 0]
    if positive.size == 0:
        return dark_base

    valley_level = float(smooth[dark_bin])
    peak_level = float(smooth[middle_peak])
    amplitude = max(0.0, peak_level - valley_level)
    if amplitude <= max(1.0, float(counts.sum()) * 1e-9):
        return dark_base

    # minimum 주변의 완만한 기울기를 기준선으로 잡는다.
    # 기존 v28처럼 count가 충분히 오른 지점까지 기다리지 않고, slope 변화만
    # 먼저 감지해 보수적으로 경계를 잡는다.
    baseline_radius = max(3, min(8, max(3, (search_end - search_start) // 10)))
    baseline_start = max(0, dark_bin - baseline_radius)
    baseline_end = min(len(slope) - 1, dark_bin + baseline_radius)
    baseline_zone = slope[baseline_start:baseline_end + 1]
    if baseline_zone.size == 0:
        baseline_zone = local_slope[:max(2, min(6, len(local_slope)))]

    slope_baseline = float(np.median(baseline_zone))
    slope_mad = float(np.median(np.abs(baseline_zone - slope_baseline)))
    robust_sigma = 1.4826 * slope_mad

    # baseline noise가 너무 작게 잡히는 경우를 대비해 전체 상승기울기의 작은 비율을
    # 하한으로 둔다. 다크 경계가 SiC 상승부 안쪽까지 밀려 카본이 과대평가되는
    # 것을 줄이기 위해, v30보다 더 낮은 감지 기준을 사용해 변화 초입을 더 일찍 잡는다.
    max_slope = float(positive.max())
    slope_threshold = max(
        slope_baseline + 2.0 * robust_sigma,
        max_slope * 0.025,
        amplitude * 0.00055,
        0.0,
    )

    # 2 bin 연속으로 기준을 넘으면 유의미한 변화로 본다.
    # 두 번째 bin은 약간 낮아도 허용해, 시작점을 너무 늦게 잡지 않는다.
    onset_bin: int | None = None
    for offset in range(0, len(local_slope)):
        current = float(local_slope[offset])
        next_value = float(local_slope[offset + 1]) if offset + 1 < len(local_slope) else current
        sustained = current >= slope_threshold and next_value >= slope_threshold * 0.55
        clearly_above_baseline = current >= slope_baseline + 1.25 * robust_sigma
        positive_rise = current > 0 and next_value > 0
        if sustained and clearly_above_baseline and positive_rise:
            onset_bin = int(zone_bins[offset])
            break

    if onset_bin is None:
        return dark_base

    # 기울기 index i는 i→i+1 증가를 의미한다.
    # v32보다 1 bin 더 보수적으로 카본을 잡기 위해 감지 지점의 4 bin 앞을
    # 최종 경계 후보로 사용한다. 단, 기본 minimum보다 작게 이동하지는 않는다.
    onset_bin = max(dark_bin, min(onset_bin - 4, search_end))
    corrected = _bin_to_native_value(onset_bin, bin_count, max_value)
    corrected = max(dark_base, min(corrected, bright_base - 1))
    return int(corrected)

def _threshold_candidate_values(
    center: int,
    radius_native: int,
    max_value: int,
    direction: str = "both",
) -> list[int]:
    """
    중심값 주변의 후보 임계값을 만든다.
    16-bit에서는 8-bit 1 step에 해당하는 간격으로 검사한다.

    direction:
    - "both": center 기준 -/+ 양방향 탐색
    - "plus": center 이상, 즉 +방향만 탐색
    - "minus": center 이하, 즉 -방향만 탐색
    """
    center = int(round(center))
    radius_native = max(0, int(round(radius_native)))
    max_value = max(1, int(max_value))
    step = max(1, int(round(max_value / 255)))

    if direction == "plus":
        start = center
        end = min(max_value, center + radius_native)
    elif direction == "minus":
        start = max(0, center - radius_native)
        end = center
    else:
        start = max(0, center - radius_native)
        end = min(max_value, center + radius_native)

    values = list(range(start, end + 1, step))
    values.append(center)
    values.append(start)
    values.append(end)
    return sorted(set(int(min(max(value, 0), max_value)) for value in values))


def _isolated_pixel_count_from_labels(labels: np.ndarray) -> int:
    """
    라벨 이미지에서 1픽셀성 고립 픽셀 수를 센다.
    주변 유효 8방향 픽셀 중 6개 이상이 자기와 다른 상이면 고립 픽셀로 본다.
    ROI 경계 때문에 이웃 수가 부족한 픽셀은 판정에서 제외한다.
    """
    labels = np.asarray(labels, dtype=np.uint8)
    if labels.size == 0:
        return 0

    valid = labels > 0
    if not np.any(valid):
        return 0

    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    valid_neighbors = cv2.filter2D(
        valid.astype(np.uint8),
        cv2.CV_16S,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )

    isolated_total = 0
    for label_id in (1, 2, 3):
        class_mask = labels == label_id
        if not np.any(class_mask):
            continue
        same_neighbors = cv2.filter2D(
            class_mask.astype(np.uint8),
            cv2.CV_16S,
            kernel,
            borderType=cv2.BORDER_CONSTANT,
        )
        different_neighbors = valid_neighbors - same_neighbors
        isolated = class_mask & (valid_neighbors >= 6) & (different_neighbors >= 6)
        isolated_total += int(isolated.sum())

    return isolated_total


def _labels_for_thresholds(
    gray: np.ndarray,
    dark_threshold: int,
    bright_threshold: int,
    roi_mask: np.ndarray,
) -> np.ndarray:
    labels = np.zeros(gray.shape, dtype=np.uint8)
    labels[(gray < dark_threshold) & roi_mask] = 1
    labels[(gray >= dark_threshold) & (gray < bright_threshold) & roi_mask] = 2
    labels[(gray >= bright_threshold) & roi_mask] = 3
    return labels


def refine_thresholds_by_isolated_pixel_minimization(
    image_data: ImageData,
    base_thresholds: tuple[int, int],
    bright_radius_8bit: int = 5,
    roi_rect: tuple[int, int, int, int] | None = None,
) -> tuple[int, int] | None:
    """
    히스토그램 valley로 얻은 밝은 경계 주변에서 고립 픽셀이 가장 적은 값을 고른다.
    어두운 경계는 이 보정에서 움직이지 않는다.
    bright_radius_8bit는 8-bit 밝기값 기준 보정 범위이며,
    16-bit 이미지는 원시값 범위로 환산한다.
    """
    dark_base, bright_base = (int(base_thresholds[0]), int(base_thresholds[1]))
    if not (0 <= dark_base < bright_base <= image_data.max_value):
        return None

    gray_full = raw_to_gray_native(image_data)
    normalized_roi = normalize_roi_rect(roi_rect, image_data.width, image_data.height)

    if normalized_roi is None:
        gray = gray_full
        roi_mask = np.ones(gray.shape, dtype=bool)
    else:
        x0, y0, x1, y1 = normalized_roi
        gray = gray_full[y0:y1, x0:x1]
        roi_mask = np.ones(gray.shape, dtype=bool)

    roi_pixels = int(roi_mask.sum())
    if roi_pixels <= 0:
        return None

    bright_radius_8bit = max(0, int(bright_radius_8bit))

    if image_data.max_value > 255:
        bright_radius_native = int(round(bright_radius_8bit / 255 * image_data.max_value))
    else:
        bright_radius_native = bright_radius_8bit

    bright_radius_native = max(0, bright_radius_native)

    # 어두운 경계는 고립 픽셀 보정에서 고정한다.
    # 밝은 경계만 base minimum 기준 -/+ 양방향 후보를 검사한다.
    dark_candidates = [dark_base]
    bright_candidates = _threshold_candidate_values(
        bright_base,
        bright_radius_native,
        image_data.max_value,
        direction="both",
    )
    step_native = max(1, int(round(image_data.max_value / 255)))

    # minimum point에서 너무 멀리 이동하지 않도록 약한 패널티를 둔다.
    # ROI가 클수록 1 step 이동에도 약간 더 큰 근거가 필요하게 만든다.
    penalty_per_step = max(0.25, roi_pixels * 0.000003)

    best_score: tuple[float, int, float, int, int] | None = None
    best_thresholds: tuple[int, int] | None = None

    for dark in dark_candidates:
        for bright in bright_candidates:
            if dark >= bright:
                continue
            labels = _labels_for_thresholds(gray, dark, bright, roi_mask)
            isolated_count = _isolated_pixel_count_from_labels(labels)
            distance_steps = (abs(dark - dark_base) + abs(bright - bright_base)) / step_native
            score_value = float(isolated_count) + penalty_per_step * float(distance_steps)
            score = (score_value, isolated_count, float(distance_steps), int(dark), int(bright))
            if best_score is None or score < best_score:
                best_score = score
                best_thresholds = (int(dark), int(bright))

    return best_thresholds



def refine_thresholds_by_masked_second_boundary(
    image_data: ImageData,
    base_thresholds: tuple[int, int],
    roi_rect: tuple[int, int, int, int] | None = None,
    use_white_mask: bool = False,
    use_gray_mask: bool = False,
    gray_mask_radius: int = 3,
    search_radius_8bit: int = 8,
) -> tuple[int, int] | None:
    """
    mask 적용 2차 경계설정.

    1차 자동경계(base_thresholds)로 label mask를 만든 뒤 white/gray mask를 적용한다.
    그 보정 label을 기준으로 class별 내부 밝기 분포를 만들고, 기존 경계 주변의
    작은 범위에서 분포 골짜기/공간적 고립 픽셀 수가 가장 안정적인 경계를 고른다.

    표시용 히스토그램은 바꾸지 않고, 자동 경계 후보값 계산에만 사용한다.
    과보정을 막기 위해 8-bit 기준 ±search_radius_8bit 안에서만 움직인다.
    """
    dark_base, bright_base = int(base_thresholds[0]), int(base_thresholds[1])
    max_value = int(image_data.max_value)
    if not (0 <= dark_base < bright_base <= max_value):
        return None

    gray_full = raw_to_gray_native(image_data)
    normalized_roi = normalize_roi_rect(roi_rect, image_data.width, image_data.height)
    if normalized_roi is None:
        gray = gray_full
        roi_mask = np.ones(gray.shape, dtype=bool)
    else:
        x0, y0, x1, y1 = normalized_roi
        gray = gray_full[y0:y1, x0:x1]
        roi_mask = np.ones(gray.shape, dtype=bool)

    roi_pixels = int(roi_mask.sum())
    if roi_pixels <= 0:
        return None

    if max_value > 255:
        search_radius_native = int(round(search_radius_8bit / 255 * max_value))
    else:
        search_radius_native = int(search_radius_8bit)
    search_radius_native = max(1, int(search_radius_native))
    step_native = max(1, int(round(max_value / 255)))

    base_labels = _labels_for_thresholds(gray, dark_base, bright_base, roi_mask).astype(np.uint16)
    if use_white_mask:
        base_labels = apply_white_mask_to_labels(base_labels)
    if use_gray_mask:
        base_labels = apply_gray_mask_to_labels(base_labels, radius=gray_mask_radius)

    # 각 class가 너무 적으면 후처리 label 분포를 신뢰하기 어렵다.
    min_class_pixels = max(30, int(round(roi_pixels * 0.00015)))
    label_counts = [int(np.sum(base_labels == label_id)) for label_id in (1, 2, 3)]

    def local_distribution_density(labels: np.ndarray, boundary: int, left_label: int, right_label: int) -> float:
        """경계 주변 ±2 bin 상당의 label별 밝기 분포 밀도. 낮을수록 valley에 가깝다."""
        half_width = max(step_native * 2, 1)
        lo = max(0, int(boundary) - half_width)
        hi = min(max_value, int(boundary) + half_width)
        adjacent = (labels == left_label) | (labels == right_label)
        if not np.any(adjacent):
            return float(roi_pixels)
        values = gray[adjacent]
        near = np.sum((values >= lo) & (values <= hi))
        return float(near) / max(float(values.size), 1.0)

    def area_drift_penalty(labels: np.ndarray, base: np.ndarray) -> float:
        # 2차 보정이 mask 후 결과 면적을 과도하게 바꾸지 않도록 약하게 묶는다.
        penalty = 0.0
        for label_id in (1, 2, 3):
            a = int(np.sum(labels == label_id))
            b = int(np.sum(base == label_id))
            penalty += abs(a - b) / max(float(roi_pixels), 1.0)
        return penalty

    def evaluate(dark: int, bright: int, which: str) -> tuple[float, int, float, int, int]:
        labels = _labels_for_thresholds(gray, dark, bright, roi_mask).astype(np.uint16)
        if use_white_mask:
            labels = apply_white_mask_to_labels(labels)
        if use_gray_mask:
            labels = apply_gray_mask_to_labels(labels, radius=gray_mask_radius)

        counts = [int(np.sum(labels == label_id)) for label_id in (1, 2, 3)]
        missing_penalty = 0.0
        for count in counts:
            if count < min_class_pixels:
                missing_penalty += (min_class_pixels - count) / max(float(min_class_pixels), 1.0)

        isolated = _isolated_pixel_count_from_labels(labels.astype(np.uint8))
        drift = area_drift_penalty(labels, base_labels)
        if which == "dark":
            density = local_distribution_density(labels, dark, 1, 2)
            distance = abs(dark - dark_base) / max(float(step_native), 1.0)
        else:
            density = local_distribution_density(labels, bright, 2, 3)
            distance = abs(bright - bright_base) / max(float(step_native), 1.0)

        # isolated는 큰 이미지에서 과도하게 지배하지 않도록 ROI 비율로 정규화.
        isolated_rate = isolated / max(float(roi_pixels), 1.0)
        score = (
            density * 100.0
            + isolated_rate * 120.0
            + drift * 18.0
            + missing_penalty * 250.0
            + distance * 0.035
        )
        return (float(score), int(isolated), float(density), int(dark), int(bright))

    dark_result = dark_base
    bright_result = bright_base

    # Dark boundary는 dark/middle label이 충분히 있을 때만 보정.
    if label_counts[0] >= min_class_pixels and label_counts[1] >= min_class_pixels:
        dark_candidates = _threshold_candidate_values(
            dark_base,
            search_radius_native,
            max_value,
            direction="both",
        )
        scored_dark = []
        for candidate in dark_candidates:
            candidate = int(candidate)
            if 0 <= candidate < bright_result:
                scored_dark.append(evaluate(candidate, bright_result, "dark"))
        if scored_dark:
            best = min(scored_dark)
            dark_result = int(best[3])

    # Bright boundary는 보정된 dark를 고정하고 middle/bright label 기준으로 보정.
    if label_counts[1] >= min_class_pixels and label_counts[2] >= min_class_pixels:
        bright_candidates = _threshold_candidate_values(
            bright_base,
            search_radius_native,
            max_value,
            direction="both",
        )
        scored_bright = []
        for candidate in bright_candidates:
            candidate = int(candidate)
            if dark_result < candidate <= max_value:
                scored_bright.append(evaluate(dark_result, candidate, "bright"))
        if scored_bright:
            best = min(scored_bright)
            bright_result = int(best[4])

    if not (0 <= dark_result < bright_result <= max_value):
        return None

    return int(dark_result), int(bright_result)


# ---- v64 robust automatic boundary override ----
# v44~v63에서 확인된 문제를 반영해 자동경계 계산부를 한 번 더 감싼다.
# - legacy peak/valley 방식은 어두운 피크가 작을 때 유리하므로 보존한다.
# - 밝은상이 독립 피크가 아니라 shoulder/tail일 때는 peak 3개 강제 해석이 흔들리므로
#   원본 linear count 기반 3-class Otsu를 보조 기준으로 쓴다.
# - legacy가 "가상 dark + 실제 dark + 실제 middle"처럼 한 칸 밀리면 Otsu 기준으로 재배정한다.
_legacy_calculate_histogram_valley_thresholds = calculate_histogram_valley_thresholds


def _multi_otsu_3class_bins(histogram: np.ndarray | None) -> tuple[int, int] | None:
    """256-bin 밝기 히스토그램을 3 class로 나누는 1D multi-Otsu threshold bin 2개를 반환한다."""
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    counts = np.maximum(counts, 0.0)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    # 원본 픽셀수 기반이 핵심이다. 단, 단일 bin 노이즈에 끌리지 않도록 약하게만 평활화한다.
    smooth = gaussian_smooth_1d(counts, sigma=1.0)
    smooth = np.maximum(smooth, 0.0)
    total = float(smooth.sum())
    if total <= 0:
        return None

    p = smooth / total
    x = np.arange(counts.size, dtype=np.float64)
    omega = np.cumsum(p)
    mu = np.cumsum(p * x)
    mu_t = float(mu[-1])

    best_score = -1.0
    best: tuple[int, int] | None = None
    n = counts.size
    min_weight = 1e-5

    # n=256이라 O(n^2)도 충분히 빠르다.
    for t1 in range(1, n - 2):
        w0 = float(omega[t1])
        if w0 <= min_weight:
            continue
        m0 = float(mu[t1] / w0)
        for t2 in range(t1 + 1, n - 1):
            w1 = float(omega[t2] - omega[t1])
            w2 = float(1.0 - omega[t2])
            if w1 <= min_weight or w2 <= min_weight:
                continue
            m1 = float((mu[t2] - mu[t1]) / w1)
            m2 = float((mu[-1] - mu[t2]) / w2)
            score = w0 * (m0 - mu_t) ** 2 + w1 * (m1 - mu_t) ** 2 + w2 * (m2 - mu_t) ** 2
            if score > best_score:
                best_score = float(score)
                best = (int(t1), int(t2))

    return best


def _native_pair_to_bins(pair: tuple[int, int], bin_count: int, max_value: int) -> tuple[int, int]:
    return (
        _native_value_to_bin(int(pair[0]), bin_count, max_value),
        _native_value_to_bin(int(pair[1]), bin_count, max_value),
    )


def _bins_to_native_pair(pair: tuple[int, int], bin_count: int, max_value: int) -> tuple[int, int]:
    a, b = int(pair[0]), int(pair[1])
    if a >= b:
        a, b = sorted((a, b))
        if a == b:
            b = min(bin_count - 1, a + 1)
    return (
        _bin_to_native_value(a, bin_count, max_value),
        _bin_to_native_value(b, bin_count, max_value),
    )


def _dominant_peak_bin_between(counts: np.ndarray, start: int, end: int) -> int | None:
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if counts.size == 0:
        return None
    n = counts.size
    start = max(0, min(int(start), n - 1))
    end = max(start, min(int(end), n - 1))
    if end <= start:
        return None
    smooth = gaussian_smooth_1d(np.maximum(counts, 0.0), sigma=2.0)
    zone = np.arange(start, end + 1, dtype=np.int64)
    if zone.size == 0:
        return None
    return int(zone[int(np.argmax(smooth[zone]))])


def _right_tail_mass_fraction(counts: np.ndarray, bin_index: int) -> float:
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    total = float(np.maximum(counts, 0.0).sum())
    if total <= 0:
        return 0.0
    idx = max(0, min(int(bin_index), counts.size - 1))
    return float(np.maximum(counts[idx:], 0.0).sum() / total)


def _refine_bright_near_otsu(
    counts: np.ndarray,
    dark_bin: int,
    otsu_bright_bin: int,
    max_value: int,
) -> int:
    """
    Otsu bright 값을 중심으로 너무 왼쪽/오른쪽으로 튀지 않게 선형 분포의 약한 valley를 찾는다.
    shoulder/tail 케이스에서 208 같은 tail 끝점으로 밀리지 않게 검색 폭을 제한한다.
    """
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    n = counts.size
    if n < 8:
        return int(otsu_bright_bin)

    otsu_bright_bin = max(0, min(int(otsu_bright_bin), n - 1))
    dark_bin = max(0, min(int(dark_bin), n - 2))

    smooth = gaussian_smooth_1d(np.maximum(counts, 0.0), sigma=2.0)
    log_smooth = gaussian_smooth_1d(np.log1p(np.maximum(counts, 0.0)), sigma=1.4)

    # Otsu 주변만 본다. 밝은 경계가 tail 끝쪽으로 가는 것을 구조적으로 막는다.
    # Otsu 값은 이미 middle tail / bright shoulder를 나누는 전역 최적점이다.
    # 여기서는 화면상 얕은 valley를 약간만 따라가며, tail 끝으로 밀리지 않도록 +방향 폭을 작게 둔다.
    left = max(dark_bin + 4, otsu_bright_bin - max(5, n // 32))
    right = min(n - 2, otsu_bright_bin + max(6, n // 30))
    if right <= left:
        return int(otsu_bright_bin)

    zone = np.arange(left, right + 1, dtype=np.int64)
    if zone.size == 0:
        return int(otsu_bright_bin)

    # 경계 근처 픽셀수가 낮고, 오른쪽 밝은 class가 너무 적지 않은 후보를 선호한다.
    local_linear = smooth[zone]
    local_log = log_smooth[zone]
    linear_norm = local_linear / max(float(np.max(local_linear)), 1e-12)
    log_norm = local_log / max(float(np.max(local_log)), 1e-12)
    distance = np.abs(zone - otsu_bright_bin) / max(float(n), 1.0)
    tail_fraction = np.array([_right_tail_mass_fraction(counts, int(z)) for z in zone], dtype=np.float64)

    # bright class가 지나치게 작아지는 tail 끝쪽은 벌점. 너무 큰 벌점은 피하고 하한만 둔다.
    min_tail = 0.01
    tail_penalty = np.where(tail_fraction < min_tail, (min_tail - tail_fraction) * 8.0, 0.0)
    score = 0.56 * linear_norm + 0.18 * log_norm + 0.26 * distance + tail_penalty
    best = int(zone[int(np.argmin(score))])
    return max(dark_bin + 1, min(best, n - 1))


def calculate_histogram_valley_thresholds(
    histogram: np.ndarray | None,
    max_value: int,
) -> tuple[int, int] | None:
    """
    v64 자동경계.

    기본값은 업로드된 v44-logplot-peak의 peak/valley 결과를 유지한다.
    단, 지금까지 확인된 shoulder/tail 오판 케이스에서는 원본 pixel-count 기반
    3-class Otsu를 안전장치로 사용해 경계 재배정을 수행한다.
    """
    if histogram is None:
        return None

    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    counts = np.maximum(counts, 0.0)
    if counts.size < 8 or float(counts.sum()) <= 0:
        return None

    bin_count = int(counts.size)
    legacy_native = _legacy_calculate_histogram_valley_thresholds(counts, max_value)
    otsu_bins = _multi_otsu_3class_bins(counts)

    if legacy_native is None and otsu_bins is None:
        return None
    if legacy_native is None:
        return _bins_to_native_pair(otsu_bins, bin_count, max_value) if otsu_bins is not None else None
    if otsu_bins is None:
        return legacy_native

    legacy_bins = _native_pair_to_bins(legacy_native, bin_count, max_value)
    legacy_dark, legacy_bright = legacy_bins
    otsu_dark, otsu_bright = otsu_bins

    # active 영역 및 중간 피크 추정.
    total = float(counts.sum())
    cdf = np.cumsum(counts)
    low_bin = int(np.searchsorted(cdf, total * 0.001))
    high_bin = int(np.searchsorted(cdf, total * 0.995))
    low_bin = max(0, min(low_bin, bin_count - 3))
    high_bin = max(low_bin + 3, min(high_bin, bin_count - 2))

    dominant_middle_peak = _dominant_peak_bin_between(counts, max(legacy_dark + 1, otsu_dark + 1), high_bin)
    if dominant_middle_peak is None:
        dominant_middle_peak = _dominant_peak_bin_between(counts, low_bin, high_bin)

    # 문제 1: v45~v47 가상 dark peak가 개입하면서 한 칸 밀린 경우.
    # 예: legacy=(29,103), otsu≈(106,167). 이때 legacy_bright가 실제 dark/middle 경계다.
    shifted_by_virtual_dark = (
        legacy_dark < max(otsu_dark - 12, int(round(bin_count * 0.22)))
        and abs(legacy_bright - otsu_dark) <= max(10, bin_count // 14)
        and otsu_bright >= legacy_bright + max(12, bin_count // 12)
    )

    # 문제 2: 밝은 shoulder/tail을 peak로 못 잡아 legacy bright가 main peak 왼쪽이거나 tail 끝쪽으로 간 경우.
    bright_before_middle_peak = (
        dominant_middle_peak is not None
        and legacy_bright <= int(dominant_middle_peak) - 2
        and otsu_bright > legacy_bright + max(8, bin_count // 18)
    )
    bright_too_far_right = (
        legacy_bright >= otsu_bright + max(14, bin_count // 12)
        and _right_tail_mass_fraction(counts, legacy_bright) < max(0.006, _right_tail_mass_fraction(counts, otsu_bright) * 0.55)
    )

    use_otsu_family = shifted_by_virtual_dark or bright_before_middle_peak or bright_too_far_right

    if use_otsu_family:
        final_dark = int(otsu_dark)
        final_bright = _refine_bright_near_otsu(counts, final_dark, int(otsu_bright), max_value)
    else:
        # legacy와 Otsu가 크게 충돌하지 않으면 legacy valley 결과를 유지한다.
        final_dark, final_bright = int(legacy_dark), int(legacy_bright)

        # 단, bright만 tail 끝쪽으로 과도하게 밀린 경우에는 bright만 Otsu 쪽으로 되돌린다.
        if legacy_bright >= otsu_bright + max(18, bin_count // 10):
            final_bright = _refine_bright_near_otsu(counts, final_dark, int(otsu_bright), max_value)

    if final_dark >= final_bright:
        final_dark, final_bright = int(otsu_dark), int(otsu_bright)

    final_dark = max(0, min(int(final_dark), bin_count - 2))
    final_bright = max(final_dark + 1, min(int(final_bright), bin_count - 1))
    return _bins_to_native_pair((final_dark, final_bright), bin_count, max_value)
# ---- v64 robust automatic boundary override end ----

# 이전 v6 내부명과의 호환용 alias. 사용자 표시명은 v7에서 모두 최소점/valley로 바꿨다.
calculate_histogram_inflection_thresholds = calculate_histogram_valley_thresholds


def _normal_pdf_1d(x: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    variances = np.maximum(variances.astype(np.float64), 1e-12)
    diff = x[:, None] - means[None, :]
    return np.exp(-(diff ** 2) / (2.0 * variances[None, :])) / np.sqrt(2.0 * np.pi * variances[None, :])


def _fit_gmm_1d_from_histogram(
    histogram: np.ndarray,
    max_value: int,
    components: int,
    iterations: int = 120,
) -> GaussianMixture1D:
    """외부 sklearn 없이 1D 밝기 히스토그램에 weighted EM으로 GMM을 맞춘다."""
    counts = np.asarray(histogram, dtype=np.float64).reshape(-1)
    if counts.size < components or float(counts.sum()) <= 0:
        raise ValueError("GMM을 계산할 유효한 밝기 히스토그램이 없습니다.")

    components = int(components)
    if not (2 <= components <= 8):
        raise ValueError("GMM 성분 수는 2~8 사이를 권장합니다.")

    bin_count = int(counts.size)
    x_native = np.linspace(0.0, float(max_value), bin_count, dtype=np.float64)
    x = x_native / max(float(max_value), 1.0)
    total = float(counts.sum())

    fractions = [(i + 1) / (components + 1) for i in range(components)]
    means = np.array([x[_weighted_quantile_bin(counts, frac)] for frac in fractions], dtype=np.float64)
    if np.unique(np.round(means, 8)).size < components:
        means = np.linspace(float(x[counts > 0][0]), float(x[counts > 0][-1]), components)

    global_var = float(np.average((x - np.average(x, weights=counts)) ** 2, weights=counts))
    variances = np.full(components, max(global_var / max(components, 1), 1e-5), dtype=np.float64)
    weights = np.full(components, 1.0 / components, dtype=np.float64)
    min_variance = max((1.0 / max(bin_count - 1, 1) / 2.0) ** 2, 1e-7)

    for _ in range(max(1, iterations)):
        pdf = _normal_pdf_1d(x, means, variances)
        weighted_pdf = pdf * weights[None, :]
        denom = weighted_pdf.sum(axis=1)
        denom = np.maximum(denom, 1e-300)
        responsibilities = weighted_pdf / denom[:, None]

        effective = (counts[:, None] * responsibilities).sum(axis=0)
        # 거의 비어버린 성분은 분위수 위치로 재초기화한다.
        for idx in range(components):
            if effective[idx] < max(total * 1e-6, 1.0):
                means[idx] = x[_weighted_quantile_bin(counts, (idx + 1) / (components + 1))]
                variances[idx] = max(global_var / max(components, 1), min_variance)
                effective[idx] = max(total / components, 1.0)

        weights = effective / max(float(effective.sum()), 1e-300)
        means = (counts[:, None] * responsibilities * x[:, None]).sum(axis=0) / np.maximum(effective, 1e-300)
        variances = (counts[:, None] * responsibilities * ((x[:, None] - means[None, :]) ** 2)).sum(axis=0) / np.maximum(effective, 1e-300)
        variances = np.maximum(variances, min_variance)

    order = np.argsort(means)
    weights = weights[order]
    means = means[order]
    variances = variances[order]

    thresholds: list[int] = []
    for idx in range(components - 1):
        boundary_x = _gmm_adjacent_intersection(
            weights[idx], means[idx], variances[idx],
            weights[idx + 1], means[idx + 1], variances[idx + 1],
        )
        native = int(round(min(max(boundary_x, 0.0), 1.0) * max_value))
        thresholds.append(native)

    return GaussianMixture1D(
        weights=weights,
        means=means * max_value,
        variances=variances * (max_value ** 2),
        thresholds=tuple(thresholds),
    )


def _gmm_adjacent_intersection(
    w1: float,
    m1: float,
    v1: float,
    w2: float,
    m2: float,
    v2: float,
) -> float:
    """인접한 두 1D Gaussian posterior가 같아지는 평균 사이 교차점을 찾는다."""
    low, high = sorted((float(m1), float(m2)))
    if high <= low:
        return low

    def logp(x: float, w: float, m: float, v: float) -> float:
        v = max(float(v), 1e-12)
        return np.log(max(float(w), 1e-300)) - 0.5 * np.log(v) - ((x - m) ** 2) / (2.0 * v)

    # 해석해 후보를 구하고, 평균 사이에 있는 후보 중 posterior 차이가 가장 작은 점을 선택한다.
    a = 1.0 / (2.0 * v2) - 1.0 / (2.0 * v1)
    b = m1 / v1 - m2 / v2
    c = (m2 ** 2) / (2.0 * v2) - (m1 ** 2) / (2.0 * v1) + np.log(max(w1 / np.sqrt(v1), 1e-300)) - np.log(max(w2 / np.sqrt(v2), 1e-300))

    candidates: list[float] = []
    if abs(a) < 1e-12:
        if abs(b) > 1e-12:
            candidates.append(-c / b)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0:
            root = float(np.sqrt(disc))
            candidates.extend([(-b - root) / (2.0 * a), (-b + root) / (2.0 * a)])

    valid = [x for x in candidates if low <= x <= high and np.isfinite(x)]
    if valid:
        return min(valid, key=lambda x: abs(logp(x, w1, m1, v1) - logp(x, w2, m2, v2)))

    # 교차점이 평균 사이에 없으면 grid search로 가장 posterior 차이가 작은 지점 사용.
    grid = np.linspace(low, high, 512)
    diff = np.abs([logp(float(x), w1, m1, v1) - logp(float(x), w2, m2, v2) for x in grid])
    return float(grid[int(np.argmin(diff))])


def _gmm_predict_labels(gray: np.ndarray, model: GaussianMixture1D, max_value: int) -> np.ndarray:
    flat = gray.reshape(-1).astype(np.float64)
    values = flat[:, None]
    variances = np.maximum(model.variances.astype(np.float64), 1e-9)
    weights = np.maximum(model.weights.astype(np.float64), 1e-300)
    means = model.means.astype(np.float64)
    log_prob = (
        np.log(weights)[None, :]
        - 0.5 * np.log(variances)[None, :]
        - ((values - means[None, :]) ** 2) / (2.0 * variances[None, :])
    )
    labels = np.argmax(log_prob, axis=1).astype(np.int32)
    return labels.reshape(gray.shape)


def analyze_gmm_brightness(
    image_data: ImageData,
    components: int,
) -> tuple[np.ndarray, np.ndarray, list[AnalysisResult]]:
    """밝기값 1D GMM을 4성분으로 고정하고 3개 구간으로 합산한다.

    사용자 지정:
    - 1번 성분: 가장 어두운 것, 카본 후보
    - 2번+3번 성분: 중간상 후보
    - 4번 성분: 가장 밝은상 후보
    """
    components = 4

    gray = raw_to_gray_native(image_data)
    histogram, _edges = np.histogram(
        gray.reshape(-1),
        bins=256,
        range=(0, image_data.max_value + 1),
    )
    model = _fit_gmm_1d_from_histogram(histogram, image_data.max_value, components)
    component_labels = _gmm_predict_labels(gray, model, image_data.max_value)

    # 4개 GMM 성분을 3개 표시 그룹으로 합친다.
    # 성분 0 = 가장 어두운 것, 성분 1+2 = 중간, 성분 3 = 가장 밝은 것.
    grouped_labels = np.zeros_like(component_labels, dtype=np.int32)
    grouped_labels[component_labels == 0] = 0
    grouped_labels[(component_labels == 1) | (component_labels == 2)] = 1
    grouped_labels[component_labels == 3] = 2

    height, width = gray.shape
    label_mask = grouped_labels.astype(np.uint16) + 1
    segmented = np.empty((height, width, 3), dtype=np.uint8)
    results: list[AnalysisResult] = []
    total = int(gray.size)

    groups = [
        ("GMM 가장 어두운 성분", [0], (0, 0, 0)),
        ("GMM 중간 성분 2+3", [1, 2], (128, 128, 128)),
        ("GMM 가장 밝은 성분", [3], (255, 255, 255)),
    ]

    def component_rule(indices: list[int]) -> str:
        parts: list[str] = []
        for idx in indices:
            std_native = float(np.sqrt(max(model.variances[idx], 0.0)))
            weight = float(model.weights[idx]) * 100.0
            parts.append(
                f"C{idx + 1}: μ={model.means[idx]:.1f}, σ={std_native:.1f}, w={weight:.1f}%"
            )
        return "밝기 1D GMM 4성분 / " + " / ".join(parts)

    for group_index, (name, component_indices, color) in enumerate(groups):
        mask = grouped_labels == group_index
        count = int(mask.sum())
        segmented[mask] = color

        comp_weights = model.weights[component_indices]
        if float(comp_weights.sum()) > 0:
            representative = int(round(float(np.average(model.means[component_indices], weights=comp_weights))))
        else:
            representative = int(round(float(np.mean(model.means[component_indices]))))

        results.append(
            AnalysisResult(
                group_id=str(group_index + 1),
                name=name,
                display_color=color,
                pixels=count,
                percent=count / total * 100.0,
                sample_count=0,
                representative_raw=(representative,),
                rule=component_rule(component_indices),
            )
        )

    return segmented, label_mask, results


class ImageCanvas(ttk.Frame):
    """
    확대·축소 및 이동이 가능한 이미지 캔버스.

    조작:
    - 마우스 휠: 커서 위치 중심 확대/축소
    - 마우스 가운데 버튼 또는 오른쪽 버튼 드래그: 화면 이동
    - 왼쪽 클릭: 스포이드 표본 지정
    - 맞춤: 전체 이미지를 창에 맞춤
    - 100%: 원본 1픽셀을 화면 1픽셀로 표시
    """

    def __init__(
        self,
        master: tk.Widget,
        title: str,
        click_callback: Callable[[int, int], None] | None = None,
        view_callback: Callable[["ImageCanvas"], None] | None = None,
        rect_callback: Callable[[tuple[int, int, int, int]], None] | None = None,
    ):
        super().__init__(master)

        self.image: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.click_callback = click_callback
        self.view_callback = view_callback
        self.rect_callback = rect_callback
        self.markers: list[tuple[int, int, str, tuple[int, int, int]]] = []
        self.roi_rect: tuple[int, int, int, int] | None = None
        self.selection_enabled = False
        self.selection_start: tuple[int, int] | None = None
        self.selection_current: tuple[int, int] | None = None

        self.scale = 1.0
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.fit_mode = True
        self.crosshair_enabled = False
        self.pan_button_active = False
        self.pan_start: tuple[int, int] | None = None
        self.pan_origin: tuple[float, float] | None = None
        self.zoom_text_var = tk.StringVar(value="100%")

        header = ttk.Frame(self)
        header.pack(fill="x", pady=(0, 4))

        ttk.Label(
            header,
            text=title,
            style="SEM.Title.TLabel",
        ).pack(side="left")

        ttk.Button(
            header,
            text="맞춤",
            width=6,
            command=self.fit_to_window,
        ).pack(side="right", padx=(3, 0))
        ttk.Button(
            header,
            text="100%",
            width=6,
            command=self.actual_size,
        ).pack(side="right", padx=(3, 0))
        ttk.Button(
            header,
            text="+",
            width=3,
            command=lambda: self.zoom_by(1.25),
        ).pack(side="right", padx=(3, 0))
        ttk.Button(
            header,
            text="−",
            width=3,
            command=lambda: self.zoom_by(0.8),
        ).pack(side="right", padx=(3, 0))
        ttk.Label(
            header,
            textvariable=self.zoom_text_var,
            width=8,
            anchor="e",
        ).pack(side="right", padx=(4, 0))

        self.canvas = tk.Canvas(
            self,
            background="#202124",
            highlightthickness=1,
            highlightbackground="#777777",
        )
        self.canvas.pack(fill="both", expand=True)

        self.canvas.bind("<Configure>", self._on_configure)
        self.canvas.bind("<ButtonPress-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_motion)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._zoom_at(1.15, event.x, event.y))
        self.canvas.bind("<Button-5>", lambda event: self._zoom_at(1 / 1.15, event.x, event.y))

        for button in (2, 3):
            self.canvas.bind(
                f"<ButtonPress-{button}>",
                self._start_pan,
            )
            self.canvas.bind(
                f"<B{button}-Motion>",
                self._pan_motion,
            )
            self.canvas.bind(
                f"<ButtonRelease-{button}>",
                self._end_pan,
            )

    def set_image(self, image: Image.Image | None, preserve_view: bool = False) -> None:
        old_view = (self.scale, self.offset_x, self.offset_y, self.fit_mode)
        can_preserve = (
            preserve_view
            and self.image is not None
            and image is not None
            and self.image.size == image.size
        )

        self.image = image
        self.photo = None

        if image is None:
            self.fit_mode = True
            self.refresh()
            return

        if can_preserve:
            self.scale, self.offset_x, self.offset_y, self.fit_mode = old_view
            self.refresh()
        else:
            self.fit_mode = True
            self.root_after_fit()

    def root_after_fit(self) -> None:
        image = self.image

        def fit_current():
            if self.image is image and self.fit_mode:
                self.fit_to_window(notify=False)

        self.after_idle(fit_current)

    def get_view_state(self) -> dict[str, float | bool] | None:
        if self.image is None:
            return None
        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        center_x = (canvas_width / 2 - self.offset_x) / max(self.scale, 1e-12)
        center_y = (canvas_height / 2 - self.offset_y) / max(self.scale, 1e-12)
        return {
            "scale": float(self.scale),
            "center_x": float(center_x),
            "center_y": float(center_y),
            "fit_mode": bool(self.fit_mode),
        }

    def apply_view_state(
        self,
        state: dict[str, float | bool] | None,
        notify: bool = False,
    ) -> None:
        if self.image is None or state is None:
            return

        if bool(state.get("fit_mode", False)):
            self.fit_to_window(notify=notify)
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        self.scale = min(max(float(state.get("scale", self.scale)), 0.01), 64.0)
        center_x = float(state.get("center_x", self.image.width / 2))
        center_y = float(state.get("center_y", self.image.height / 2))
        self.offset_x = canvas_width / 2 - center_x * self.scale
        self.offset_y = canvas_height / 2 - center_y * self.scale
        self.fit_mode = False
        self.refresh()
        if notify:
            self._notify_view_changed()

    def _notify_view_changed(self) -> None:
        if self.view_callback is not None:
            self.view_callback(self)

    def set_markers(
        self,
        markers: list[tuple[int, int, str, tuple[int, int, int]]],
    ) -> None:
        self.markers = markers
        self.refresh()

    def set_crosshair(self, enabled: bool) -> None:
        self.crosshair_enabled = enabled
        if not self.pan_button_active:
            self.canvas.configure(cursor="crosshair" if (enabled or self.selection_enabled) else "")

    def set_selection_mode(self, enabled: bool) -> None:
        self.selection_enabled = bool(enabled)
        self.selection_start = None
        self.selection_current = None
        if not self.pan_button_active:
            self.canvas.configure(cursor="crosshair" if (self.selection_enabled or self.crosshair_enabled) else "")
        self.refresh()

    def set_roi_rect(self, rect: tuple[int, int, int, int] | None) -> None:
        self.roi_rect = rect
        self.refresh()

    def _canvas_to_image_point(self, canvas_x: float, canvas_y: float) -> tuple[int, int] | None:
        if self.image is None:
            return None
        image_x = int((canvas_x - self.offset_x) / self.scale)
        image_y = int((canvas_y - self.offset_y) / self.scale)
        if not (0 <= image_x < self.image.width and 0 <= image_y < self.image.height):
            return None
        return image_x, image_y

    def _on_configure(self, _event: tk.Event) -> None:
        if self.fit_mode:
            self.fit_to_window(notify=False)
        else:
            self.refresh()

    def fit_to_window(self, notify: bool = True) -> None:
        if self.image is None:
            self.refresh()
            return

        canvas_width = max(self.canvas.winfo_width() - 12, 1)
        canvas_height = max(self.canvas.winfo_height() - 12, 1)

        self.scale = min(
            canvas_width / max(self.image.width, 1),
            canvas_height / max(self.image.height, 1),
        )
        self.scale = max(self.scale, 0.001)
        self.offset_x = (
            self.canvas.winfo_width() - self.image.width * self.scale
        ) / 2
        self.offset_y = (
            self.canvas.winfo_height() - self.image.height * self.scale
        ) / 2
        self.fit_mode = True
        self.refresh()
        if notify:
            self._notify_view_changed()

    def actual_size(self) -> None:
        if self.image is None:
            return

        self.scale = 1.0
        self.offset_x = (
            self.canvas.winfo_width() - self.image.width
        ) / 2
        self.offset_y = (
            self.canvas.winfo_height() - self.image.height
        ) / 2
        self.fit_mode = False
        self.refresh()
        self._notify_view_changed()

    def zoom_by(self, factor: float) -> None:
        center_x = self.canvas.winfo_width() / 2
        center_y = self.canvas.winfo_height() / 2
        self._zoom_at(factor, center_x, center_y)

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        if event.delta == 0:
            return
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        self._zoom_at(factor, event.x, event.y)

    def _zoom_at(self, factor: float, canvas_x: float, canvas_y: float) -> None:
        if self.image is None:
            return

        old_scale = self.scale
        new_scale = min(max(old_scale * factor, 0.01), 64.0)
        if abs(new_scale - old_scale) < 1e-12:
            return

        image_x = (canvas_x - self.offset_x) / old_scale
        image_y = (canvas_y - self.offset_y) / old_scale

        self.scale = new_scale
        self.offset_x = canvas_x - image_x * new_scale
        self.offset_y = canvas_y - image_y * new_scale
        self.fit_mode = False
        self.refresh()
        self._notify_view_changed()

    def _start_pan(self, event: tk.Event) -> None:
        if self.image is None:
            return

        self.pan_button_active = True
        self.pan_start = (event.x, event.y)
        self.pan_origin = (self.offset_x, self.offset_y)
        self.canvas.configure(cursor="fleur")

    def _pan_motion(self, event: tk.Event) -> None:
        if (
            not self.pan_button_active
            or self.pan_start is None
            or self.pan_origin is None
        ):
            return

        dx = event.x - self.pan_start[0]
        dy = event.y - self.pan_start[1]
        self.offset_x = self.pan_origin[0] + dx
        self.offset_y = self.pan_origin[1] + dy
        self.fit_mode = False
        self.refresh()
        self._notify_view_changed()

    def _end_pan(self, _event: tk.Event) -> None:
        self.pan_button_active = False
        self.pan_start = None
        self.pan_origin = None
        self.canvas.configure(
            cursor="crosshair" if (self.crosshair_enabled or self.selection_enabled) else ""
        )

    def _on_left_press(self, event: tk.Event) -> None:
        point = self._canvas_to_image_point(event.x, event.y)
        if point is None:
            return

        if self.selection_enabled:
            self.selection_start = point
            self.selection_current = point
            self.refresh()
            return

        if self.click_callback is not None:
            self.click_callback(point[0], point[1])

    def _on_left_motion(self, event: tk.Event) -> None:
        if not self.selection_enabled or self.selection_start is None or self.image is None:
            return
        image_x = int((event.x - self.offset_x) / self.scale)
        image_y = int((event.y - self.offset_y) / self.scale)
        image_x = min(max(image_x, 0), self.image.width - 1)
        image_y = min(max(image_y, 0), self.image.height - 1)
        self.selection_current = (image_x, image_y)
        self.refresh()

    def _on_left_release(self, event: tk.Event) -> None:
        if not self.selection_enabled or self.selection_start is None or self.image is None:
            return

        image_x = int((event.x - self.offset_x) / self.scale)
        image_y = int((event.y - self.offset_y) / self.scale)
        image_x = min(max(image_x, 0), self.image.width - 1)
        image_y = min(max(image_y, 0), self.image.height - 1)

        x0 = min(self.selection_start[0], image_x)
        y0 = min(self.selection_start[1], image_y)
        x1 = max(self.selection_start[0], image_x) + 1
        y1 = max(self.selection_start[1], image_y) + 1

        self.selection_start = None
        self.selection_current = None

        if x1 - x0 < 2 or y1 - y0 < 2:
            self.refresh()
            return

        rect = (x0, y0, x1, y1)
        self.roi_rect = rect
        self.refresh()
        if self.rect_callback is not None:
            self.rect_callback(rect)

    def refresh(self) -> None:
        self.canvas.delete("all")
        self.photo = None

        if self.image is None:
            width = max(self.canvas.winfo_width(), 100)
            height = max(self.canvas.winfo_height(), 100)
            self.canvas.create_text(
                width // 2,
                height // 2,
                text="이미지 없음",
                fill="#DDDDDD",
                font=("맑은 고딕", 12),
            )
            self.zoom_text_var.set("—")
            return

        canvas_width = max(self.canvas.winfo_width(), 1)
        canvas_height = max(self.canvas.winfo_height(), 1)
        self.zoom_text_var.set(f"{self.scale * 100:.0f}%")

        # 현재 화면에 보이는 원본 영역만 잘라서 확대한다.
        image_x0 = max(
            0,
            int(np.floor((0 - self.offset_x) / self.scale)),
        )
        image_y0 = max(
            0,
            int(np.floor((0 - self.offset_y) / self.scale)),
        )
        image_x1 = min(
            self.image.width,
            int(np.ceil((canvas_width - self.offset_x) / self.scale)),
        )
        image_y1 = min(
            self.image.height,
            int(np.ceil((canvas_height - self.offset_y) / self.scale)),
        )

        if image_x1 > image_x0 and image_y1 > image_y0:
            crop = self.image.crop(
                (image_x0, image_y0, image_x1, image_y1)
            )
            display_width = max(
                1,
                int(round((image_x1 - image_x0) * self.scale)),
            )
            display_height = max(
                1,
                int(round((image_y1 - image_y0) * self.scale)),
            )

            if self.scale >= 4.0:
                resample = Image.Resampling.NEAREST
            elif self.scale >= 1.0:
                resample = Image.Resampling.BICUBIC
            else:
                resample = Image.Resampling.LANCZOS

            resized = crop.resize(
                (display_width, display_height),
                resample,
            )
            self.photo = ImageTk.PhotoImage(resized)
            draw_x = self.offset_x + image_x0 * self.scale
            draw_y = self.offset_y + image_y0 * self.scale
            self.canvas.create_image(
                draw_x,
                draw_y,
                image=self.photo,
                anchor="nw",
            )

        # 스포이드 표본 위치 표시
        for image_x, image_y, label, color_rgb in self.markers:
            canvas_x = self.offset_x + (image_x + 0.5) * self.scale
            canvas_y = self.offset_y + (image_y + 0.5) * self.scale

            if not (
                -30 <= canvas_x <= canvas_width + 30
                and -30 <= canvas_y <= canvas_height + 30
            ):
                continue

            fill = "#{:02X}{:02X}{:02X}".format(*color_rgb)
            radius = 7

            self.canvas.create_oval(
                canvas_x - radius,
                canvas_y - radius,
                canvas_x + radius,
                canvas_y + radius,
                outline="#000000",
                width=4,
            )
            self.canvas.create_oval(
                canvas_x - radius + 1,
                canvas_y - radius + 1,
                canvas_x + radius - 1,
                canvas_y + radius - 1,
                outline=fill,
                width=3,
            )
            self.canvas.create_text(
                canvas_x + 9,
                canvas_y - 8,
                text=label,
                fill="#FFFF00",
                anchor="sw",
                font=("맑은 고딕", 9, "bold"),
            )

        # 분석 영역(ROI) 표시
        rect_to_draw = self.roi_rect
        if self.selection_enabled and self.selection_start is not None and self.selection_current is not None:
            sx, sy = self.selection_start
            cx, cy = self.selection_current
            rect_to_draw = (min(sx, cx), min(sy, cy), max(sx, cx) + 1, max(sy, cy) + 1)

        if rect_to_draw is not None:
            x0, y0, x1, y1 = rect_to_draw
            cx0 = self.offset_x + x0 * self.scale
            cy0 = self.offset_y + y0 * self.scale
            cx1 = self.offset_x + x1 * self.scale
            cy1 = self.offset_y + y1 * self.scale
            if not (cx1 < -50 or cy1 < -50 or cx0 > canvas_width + 50 or cy0 > canvas_height + 50):
                self.canvas.create_rectangle(cx0, cy0, cx1, cy1, outline="#00FFFF", width=3)
                self.canvas.create_rectangle(cx0 + 2, cy0 + 2, cx1 - 2, cy1 - 2, outline="#000000", width=1)
                self.canvas.create_text(
                    cx0 + 5,
                    cy0 + 5,
                    text="분석 영역",
                    fill="#00FFFF",
                    anchor="nw",
                    font=("맑은 고딕", 9, "bold"),
                )


class HistogramCanvas(ttk.Frame):
    """명암 임계값 모드용 픽셀 밝기 분포 그래프."""

    def __init__(self, master: tk.Widget):
        super().__init__(master)

        self.histogram: np.ndarray | None = None
        self.max_value = 255
        # active_thresholds는 사용자가 현재 입력한 값입니다.
        # base_thresholds는 보정/마스크/2차경계 반영 전 1차 자동경계값,
        # final_thresholds는 모든 보정과 mask 적용 2차경계설정까지 반영된 최종 자동경계값입니다.
        self.dark_threshold: int | None = None
        self.bright_threshold: int | None = None
        self.base_thresholds: tuple[int, int] | None = None
        self.final_thresholds: tuple[int, int] | None = None

        ttk.Label(
            self,
            text="픽셀 밝기값 분포도",
            style="SEM.Title.TLabel",
        ).pack(anchor="w", pady=(8, 2))

        self.canvas = tk.Canvas(
            self,
            height=130,
            background="#FFFFFF",
            highlightthickness=1,
            highlightbackground="#BBBBBB",
        )
        self.canvas.pack(fill="x", expand=False)
        self.canvas.bind("<Configure>", lambda _event: self._draw())

        self.legend_var = tk.StringVar(value="이미지를 열면 분포도가 표시됩니다.")
        ttk.Label(
            self,
            textvariable=self.legend_var,
            foreground="#444444",
            wraplength=420,
            justify="left",
        ).pack(fill="x", pady=(3, 0))

    def set_histogram(
        self,
        histogram: np.ndarray | None,
        max_value: int,
        base_thresholds: tuple[int, int] | None,
        final_thresholds: tuple[int, int] | None = None,
    ) -> None:
        self.histogram = histogram
        self.max_value = int(max_value)
        self.base_thresholds = base_thresholds
        self.final_thresholds = final_thresholds
        self._draw()

    def set_thresholds(
        self,
        dark_threshold: int | None,
        bright_threshold: int | None,
    ) -> None:
        self.dark_threshold = dark_threshold
        self.bright_threshold = bright_threshold
        self._draw()

    def _x_from_value(self, value: int, left: int, width: int) -> float:
        if self.max_value <= 0:
            return float(left)
        value = min(max(int(value), 0), self.max_value)
        return left + (value / self.max_value) * width

    def _draw_marker(
        self,
        value: int | None,
        label: str,
        color: str,
        top: int,
        bottom: int,
        left: int,
        width: int,
        label_offset: int,
    ) -> None:
        if value is None:
            return
        x = self._x_from_value(value, left, width)
        self.canvas.create_line(x, top, x, bottom, fill=color, width=2)
        self.canvas.create_text(
            x + 3,
            top + label_offset,
            text=f"{label} {value}",
            fill=color,
            anchor="nw",
            font=("맑은 고딕", 8, "bold"),
        )

    def _draw(self) -> None:
        self.canvas.delete("all")
        width = max(self.canvas.winfo_width(), 320)
        height = max(self.canvas.winfo_height(), 170)

        left = 42
        right = 10
        top = 14
        bottom = height - 30
        graph_width = max(width - left - right, 1)
        graph_height = max(bottom - top, 1)

        self.canvas.create_rectangle(
            left,
            top,
            left + graph_width,
            bottom,
            outline="#DDDDDD",
            fill="#FFFFFF",
        )

        if self.histogram is None or self.histogram.size == 0:
            self.canvas.create_text(
                width // 2,
                height // 2,
                text="이미지 없음",
                fill="#777777",
                font=("맑은 고딕", 10),
            )
            self.legend_var.set("이미지를 열면 분포도가 표시됩니다.")
            return

        hist = self.histogram.astype(np.float64)
        # SEM 이미지처럼 특정 밝기에 픽셀이 몰리는 경우도 보여주기 위해 log 스케일로 표시한다.
        y = np.log1p(hist)
        max_y = float(y.max())
        if max_y <= 0:
            max_y = 1.0

        points: list[float] = []
        bins = len(y)
        for index, value in enumerate(y):
            x = left + (index / max(bins - 1, 1)) * graph_width
            yy = bottom - (value / max_y) * graph_height
            points.extend([x, yy])

        if len(points) >= 4:
            self.canvas.create_line(*points, fill="#555555", width=1.5)

        # 축 눈금
        for fraction, label in (
            (0.0, "0"),
            (0.5, f"{self.max_value // 2}"),
            (1.0, f"{self.max_value}"),
        ):
            x = left + fraction * graph_width
            self.canvas.create_line(x, bottom, x, bottom + 4, fill="#888888")
            self.canvas.create_text(
                x,
                bottom + 15,
                text=label,
                fill="#555555",
                font=("맑은 고딕", 8),
            )

        self.canvas.create_text(
            8,
            top,
            text="픽셀수\n(log)",
            fill="#555555",
            anchor="nw",
            font=("맑은 고딕", 8),
        )

        # 자동경계가 계산된 경우:
        # - 어두운/밝은: 보정, mask, mask 적용 2차경계설정 반영 전 1차 자동경계
        # - 어두운2/밝은2: 현재 실제 적용 경계값
        #   자동경계 적용 직후에는 모든 보정과 2차경계설정까지 반영된 최종 자동경계이고,
        #   사용자가 슬라이더/입력칸으로 수동 조정하면 그 수동값을 즉시 따라간다.
        active_thresholds: tuple[int, int] | None = None
        if self.dark_threshold is not None and self.bright_threshold is not None:
            active_thresholds = (int(self.dark_threshold), int(self.bright_threshold))
        elif self.final_thresholds is not None:
            active_thresholds = self.final_thresholds

        if self.base_thresholds is not None:
            self._draw_marker(
                self.base_thresholds[0],
                "어두운",
                "#1F77B4",
                top,
                bottom,
                left,
                graph_width,
                2,
            )
            self._draw_marker(
                self.base_thresholds[1],
                "밝은",
                "#D62728",
                top,
                bottom,
                left,
                graph_width,
                18,
            )

            if active_thresholds is not None:
                self._draw_marker(
                    active_thresholds[0],
                    "어두운2",
                    "#2CA02C",
                    top,
                    bottom,
                    left,
                    graph_width,
                    34,
                )
                self._draw_marker(
                    active_thresholds[1],
                    "밝은2",
                    "#9467BD",
                    top,
                    bottom,
                    left,
                    graph_width,
                    50,
                )
        else:
            # 자동경계가 아직 없으면 현재 입력 임계값만 참고선으로 표시한다.
            self._draw_marker(
                self.dark_threshold,
                "어두운",
                "#1F77B4",
                top,
                bottom,
                left,
                graph_width,
                2,
            )
            self._draw_marker(
                self.bright_threshold,
                "밝은",
                "#D62728",
                top,
                bottom,
                left,
                graph_width,
                18,
            )

        self.legend_var.set(
            "분포도는 원본 밝기값 기준입니다. 선 높이는 log 스케일이며, "
            "어두운/밝은=보정 전 1차 자동경계, "
            "어두운2/밝은2=현재 실제 적용 경계값입니다."
        )


class ColorAreaAnalyzerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1420x900")
        self.root.minsize(1120, 740)

        self.image_path: Path | None = None
        self.image_data: ImageData | None = None
        self.segmented_rgb8: np.ndarray | None = None
        self.label_mask_uint16: np.ndarray | None = None
        self.results: list[AnalysisResult] = []
        self.batch_results: list[dict[str, object]] = []

        # 이전 버전의 다중 스포이드 분류 상태값은 저장/호환성을 위해 남겨두되,
        # v6 UI에서는 명암 임계값/자동 군집만 노출한다.
        self.groups: list[SampleGroup] = []
        self.picker_active = False

        self.mode_var = tk.StringVar(value="명암 임계값")
        self.color_space_var = tk.StringVar(value="Lab (권장)")
        self.sample_radius_var = tk.IntVar(value=2)
        self.dark_threshold_var = tk.StringVar(value="110")
        self.bright_threshold_var = tk.StringVar(value="180")
        self.dark_slider_var = tk.DoubleVar(value=110)
        self.bright_slider_var = tk.DoubleVar(value=180)
        self.min_dark_area_var = tk.IntVar(value=0)
        self.cluster_var = tk.IntVar(value=4)
        self.max_sample_var = tk.IntVar(value=200_000)

        self.valley_value_var = tk.StringVar(value="경계 자동설정: 이미지 없음")
        self.dark_rise_boundary_correction_var = tk.BooleanVar(value=False)
        self.isolated_boundary_correction_var = tk.BooleanVar(value=False)
        self.bright_isolated_correction_radius_var = tk.IntVar(value=5)
        self.white_mask_var = tk.BooleanVar(value=False)
        self.gray_mask_var = tk.BooleanVar(value=False)
        self.gray_mask_radius_var = tk.IntVar(value=3)
        self.mask_second_boundary_var = tk.BooleanVar(value=False)
        self.class_name_vars = [
            tk.StringVar(value="어두운색"),
            tk.StringVar(value="중간색"),
            tk.StringVar(value="밝은색"),
        ]
        self.class_colors: list[tuple[int, int, int]] = [
            (0, 0, 0),
            (128, 128, 128),
            (255, 255, 255),
        ]
        self.class_color_buttons: list[tk.Button] = []
        # 상 표시 여부는 미리보기에만 적용한다. 분류/면적비/저장 데이터는 유지한다.
        self.class_visible_vars = [tk.BooleanVar(value=True) for _ in range(3)]
        self.class_visibility_buttons: list[ttk.Checkbutton] = []
        self.sync_view_var = tk.BooleanVar(value=False)
        self._syncing_canvas_view = False
        self._saved_segmented_view = None
        self.pixel_probe_var = tk.StringVar(value="밝기 스포이드: 대기")
        self.threshold_picker_active = False
        self.threshold_probe_marker: tuple[int, int, int] | None = None
        self._threshold_syncing = False
        self._threshold_after_id: str | None = None
        self._threshold_generation = 0
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sem")
        self._analysis_future = None
        self._analysis_poll = None
        self._histogram_counts: np.ndarray | None = None
        self._histogram_base_valley_values: tuple[int, int] | None = None
        self._histogram_valley_values: tuple[int, int] | None = None
        self.roi_rect: tuple[int, int, int, int] | None = None
        self.roi_select_active = False
        self.roi_info_var = tk.StringVar(value="분석 영역: 전체 이미지")
        self.batch_summary_var = tk.StringVar(value="누적 결과: 0개")
        self.attach_analysis_images_var = tk.BooleanVar(value=False)

        self.status_var = tk.StringVar(value="이미지 파일을 열어주세요.")
        self.image_info_var = tk.StringVar(value="이미지 정보 없음")
        self.summary_var = tk.StringVar(value="분석 결과가 여기에 표시됩니다.")

        self._build_styles()
        self._build_ui()
        self._register_threshold_traces()
        self._create_default_groups()
        self._toggle_mode_controls()
        if hasattr(root, "tool_key"):
            root.bind_all("<Escape>", lambda _event: self._handle_escape())
        else:
            root.bind("<Escape>", lambda _event: self._handle_escape())
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        style.configure("SEM.Title.TLabel", font=("맑은 고딕", 11, "bold"))
        style.configure("SEM.Summary.TLabel", font=("맑은 고딕", 10, "bold"))
        style.configure("SEM.Accent.TButton", font=("맑은 고딕", 10, "bold"))

    _preferences = (
        "dark_rise_boundary_correction", "isolated_boundary_correction",
        "white_mask", "gray_mask", "mask_second_boundary", "sync_view",
        "attach_analysis_images",
    )

    def input_state(self):
        settings = {key: bool(getattr(self, key + "_var").get()) for key in self._preferences}
        settings["names"] = self._class_names()
        settings["colors"] = [list(rgb) for rgb in self.class_colors]
        settings["gray_radius"] = self._safe_int_from_var(self.gray_mask_radius_var, 3)
        settings["bright_radius"] = self._safe_int_from_var(self.bright_isolated_correction_radius_var, 5)
        return settings

    def restore_input_state(self, settings):
        if not isinstance(settings, dict):
            return
        for key in self._preferences:
            if isinstance(settings.get(key), bool):
                getattr(self, key + "_var").set(settings[key])
        names = settings.get("names")
        if isinstance(names, list) and len(names) == 3 and all(isinstance(v, str) for v in names):
            for field, value in zip(self.class_name_vars, names):
                field.set(value)
        colors = settings.get("colors")
        if isinstance(colors, list) and len(colors) == 3 and all(
            isinstance(rgb, list) and len(rgb) == 3 and
            all(type(c) is int and 0 <= c <= 255 for c in rgb) for rgb in colors
        ):
            self.class_colors = [tuple(rgb) for rgb in colors]
            self._refresh_class_color_buttons()
        for key, variable, low, high in (
            ("gray_radius", self.gray_mask_radius_var, 1, 20),
            ("bright_radius", self.bright_isolated_correction_radius_var, 0, 30),
        ):
            value = settings.get(key)
            if type(value) is int and low <= value <= high:
                variable.set(value)

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.pack(fill="x")

        ttk.Button(toolbar, text="이미지 열기", command=self.open_image).pack(
            side="left",
            padx=(0, 6),
        )
        ttk.Button(
            toolbar,
            text="분석 실행",
            command=self.start_analysis,
            style="SEM.Accent.TButton",
        ).pack(side="left", padx=(0, 6))
        ttk.Button(
            toolbar,
            text="분석 결과 미리보기 저장",
            command=self.save_segmented_preview,
        ).pack(side="left", padx=(12, 6))
        ttk.Button(toolbar, text="현재 XLSX 저장", command=self.save_xlsx).pack(
            side="left",
            padx=(0, 6),
        )
        ttk.Button(toolbar, text="결과 복사", command=self.copy_results).pack(
            side="left",
            padx=(0, 6),
        )
        ttk.Checkbutton(
            toolbar,
            text="원본/분석 결과 화면 동기화",
            variable=self.sync_view_var,
            command=self._on_sync_view_toggled,
        ).pack(side="left", padx=(12, 6))

        ttk.Label(
            toolbar,
            textvariable=self.image_info_var,
            foreground="#444444",
        ).pack(side="right")

        main_pane = ttk.Panedwindow(self.root, orient="horizontal")
        main_pane.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        left_panel = ttk.Frame(main_pane, padding=4)
        settings_panel = ttk.Frame(main_pane)
        main_pane.add(left_panel, weight=3)
        main_pane.add(settings_panel, weight=2)
        # Controls remain reachable on small screens and at high DPI.
        scroll = tk.Canvas(settings_panel, width=550, height=360, highlightthickness=0)
        vertical = ttk.Scrollbar(settings_panel, orient="vertical", command=scroll.yview)
        horizontal = ttk.Scrollbar(settings_panel, orient="horizontal", command=scroll.xview)
        scroll.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        settings_panel.columnconfigure(0, weight=1)
        settings_panel.rowconfigure(0, weight=1)
        scroll.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        right_panel = ttk.Frame(scroll)
        window = scroll.create_window(0, 0, anchor="nw", window=right_panel)

        def resize_controls(_event):
            scroll.itemconfigure(window, width=max(scroll.winfo_width(), right_panel.winfo_reqwidth()))
            scroll.configure(scrollregion=scroll.bbox("all"))

        def wheel(event):
            if str(event.widget).startswith(str(right_panel)) or event.widget is scroll:
                scroll.yview_scroll(-1 if event.delta > 0 else 1, "units")
                return "break"

        right_panel.bind("<Configure>", resize_controls)
        scroll.bind("<Configure>", resize_controls)
        self.root.bind_all("<MouseWheel>", wheel, add="+")

        previews = ttk.Panedwindow(left_panel, orient="horizontal")
        previews.pack(fill="both", expand=True)

        self.original_canvas = ImageCanvas(
            previews,
            "원본 미리보기",
            click_callback=self.on_original_image_click,
            view_callback=self._on_canvas_view_changed,
            rect_callback=self.on_roi_selected,
        )
        self.segmented_canvas = ImageCanvas(
            previews,
            "분석 결과",
            view_callback=self._on_canvas_view_changed,
        )
        previews.add(self.original_canvas, weight=1)
        previews.add(self.segmented_canvas, weight=1)

        controls = ttk.LabelFrame(right_panel, text="분석 설정", padding=10)
        controls.pack(fill="x")

        ttk.Label(controls, text="분석 방식").grid(
            row=0,
            column=0,
            sticky="w",
            pady=4,
        )
        mode_combo = ttk.Combobox(
            controls,
            textvariable=self.mode_var,
            values=["명암 임계값"],
            state="disabled",
            width=20,
        )
        mode_combo.grid(row=0, column=1, sticky="ew", pady=4)
        mode_combo.bind(
            "<<ComboboxSelected>>",
            lambda _event: self._toggle_mode_controls(),
        )

        self.picker_frame = ttk.Frame(controls)
        self.picker_frame.grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(4, 0),
        )

        picker_toolbar = ttk.Frame(self.picker_frame)
        picker_toolbar.pack(fill="x", pady=(0, 5))

        ttk.Button(
            picker_toolbar,
            text="그룹 추가",
            command=self.add_group,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            picker_toolbar,
            text="이름 변경",
            command=self.rename_selected_group,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            picker_toolbar,
            text="그룹 삭제",
            command=self.delete_selected_group,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            picker_toolbar,
            text="표본 전체 삭제",
            command=self.clear_selected_group_samples,
        ).pack(side="left")

        group_frame = ttk.Frame(self.picker_frame)
        group_frame.pack(fill="x")

        self.group_tree = ttk.Treeview(
            group_frame,
            columns=("name", "samples", "representative"),
            show="headings",
            height=6,
            selectmode="browse",
        )
        self.group_tree.heading("name", text="그룹")
        self.group_tree.heading("samples", text="표본 수")
        self.group_tree.heading("representative", text="대표 원시값")
        self.group_tree.column("name", width=95, anchor="w")
        self.group_tree.column("samples", width=62, anchor="center")
        self.group_tree.column("representative", width=180, anchor="w")
        self.group_tree.pack(side="left", fill="x", expand=True)
        self.group_tree.bind(
            "<<TreeviewSelect>>",
            lambda _event: self._on_group_selection_changed(),
        )

        group_scroll = ttk.Scrollbar(
            group_frame,
            orient="vertical",
            command=self.group_tree.yview,
        )
        group_scroll.pack(side="right", fill="y")
        self.group_tree.configure(yscrollcommand=group_scroll.set)

        option_frame = ttk.Frame(self.picker_frame)
        option_frame.pack(fill="x", pady=(6, 0))

        ttk.Label(option_frame, text="표본 반경(px)").grid(
            row=0,
            column=0,
            sticky="w",
            pady=3,
        )
        ttk.Spinbox(
            option_frame,
            from_=0,
            to=50,
            textvariable=self.sample_radius_var,
            width=8,
        ).grid(row=0, column=1, sticky="w", pady=3)

        ttk.Label(option_frame, text="색상 거리").grid(
            row=0,
            column=2,
            sticky="w",
            padx=(12, 0),
            pady=3,
        )
        ttk.Combobox(
            option_frame,
            textvariable=self.color_space_var,
            values=["Lab (권장)", "RGB"],
            state="readonly",
            width=13,
        ).grid(row=0, column=3, sticky="w", pady=3)

        self.picker_button = ttk.Button(
            option_frame,
            text="스포이드 시작",
            command=self.toggle_picker,
        )
        self.picker_button.grid(row=1, column=0, columnspan=2, sticky="ew", pady=3)

        ttk.Button(
            option_frame,
            text="마지막 표본 삭제",
            command=self.remove_last_sample,
        ).grid(row=1, column=2, columnspan=2, sticky="ew", padx=(12, 0), pady=3)

        ttk.Label(
            self.picker_frame,
            text=(
                "선택한 그룹에 여러 지점을 계속 찍을 수 있습니다. "
                "균일한 내부 영역을 여러 곳 선택한 뒤 Esc로 종료하세요."
            ),
            wraplength=420,
            justify="left",
        ).pack(fill="x", pady=(6, 0))

        self.threshold_frame = ttk.Frame(controls)
        self.threshold_frame.grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="ew",
            pady=(4, 0),
        )

        ttk.Label(self.threshold_frame, text="어두운 경계").grid(
            row=0,
            column=0,
            sticky="w",
            pady=3,
        )
        ttk.Entry(
            self.threshold_frame,
            textvariable=self.dark_threshold_var,
            width=12,
        ).grid(row=0, column=1, sticky="w", pady=3)
        ttk.Button(
            self.threshold_frame,
            text="−1",
            width=4,
            command=lambda: self.adjust_threshold("dark", -1),
        ).grid(row=0, column=2, sticky="w", padx=(4, 0), pady=3)
        ttk.Button(
            self.threshold_frame,
            text="+1",
            width=4,
            command=lambda: self.adjust_threshold("dark", 1),
        ).grid(row=0, column=3, sticky="w", padx=(2, 0), pady=3)
        self.dark_scale = ttk.Scale(
            self.threshold_frame,
            from_=0,
            to=255,
            orient="horizontal",
            variable=self.dark_slider_var,
            command=lambda value: self._on_threshold_slider_changed("dark", value),
        )
        self.dark_scale.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        ttk.Label(self.threshold_frame, text="밝은 경계").grid(
            row=2,
            column=0,
            sticky="w",
            pady=3,
        )
        ttk.Entry(
            self.threshold_frame,
            textvariable=self.bright_threshold_var,
            width=12,
        ).grid(row=2, column=1, sticky="w", pady=3)
        ttk.Button(
            self.threshold_frame,
            text="−1",
            width=4,
            command=lambda: self.adjust_threshold("bright", -1),
        ).grid(row=2, column=2, sticky="w", padx=(4, 0), pady=3)
        ttk.Button(
            self.threshold_frame,
            text="+1",
            width=4,
            command=lambda: self.adjust_threshold("bright", 1),
        ).grid(row=2, column=3, sticky="w", padx=(2, 0), pady=3)
        self.bright_scale = ttk.Scale(
            self.threshold_frame,
            from_=0,
            to=255,
            orient="horizontal",
            variable=self.bright_slider_var,
            command=lambda value: self._on_threshold_slider_changed("bright", value),
        )
        self.bright_scale.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        correction_row = ttk.Frame(self.threshold_frame)
        correction_row.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(2, 0))
        ttk.Checkbutton(
            correction_row,
            text="다크 기울기 보정",
            variable=self.dark_rise_boundary_correction_var,
        ).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(
            correction_row,
            text="밝은 경계 고립 보정",
            variable=self.isolated_boundary_correction_var,
        ).pack(side="left", padx=(0, 6))
        ttk.Label(correction_row, text="범위±").pack(side="left")
        ttk.Spinbox(
            correction_row,
            from_=0,
            to=30,
            textvariable=self.bright_isolated_correction_radius_var,
            width=5,
        ).pack(side="left", padx=(2, 0))

        mask_row_1 = ttk.Frame(self.threshold_frame)
        mask_row_1.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(2, 0))
        ttk.Checkbutton(
            mask_row_1,
            text="White mask 사용: 밝은색에 둘러싸인 중간 1픽셀 → 밝은색",
            variable=self.white_mask_var,
        ).pack(side="left", padx=(0, 8))

        mask_row_2 = ttk.Frame(self.threshold_frame)
        mask_row_2.grid(row=6, column=0, columnspan=4, sticky="ew", pady=(2, 0))
        ttk.Checkbutton(
            mask_row_2,
            text="Gray mask 사용: 중간색에 둘러싸인 밝은 단일 픽셀 → 중간색",
            variable=self.gray_mask_var,
        ).pack(side="left", padx=(0, 6))
        ttk.Label(mask_row_2, text="반경").pack(side="left")
        ttk.Spinbox(
            mask_row_2,
            from_=1,
            to=20,
            textvariable=self.gray_mask_radius_var,
            width=5,
        ).pack(side="left", padx=(2, 0))
        ttk.Label(mask_row_2, text="px").pack(side="left", padx=(2, 8))
        ttk.Checkbutton(
            mask_row_2,
            text="mask 적용 2차경계설정",
            variable=self.mask_second_boundary_var,
        ).pack(side="left", padx=(4, 0))

        self.class_settings_frame = ttk.LabelFrame(self.threshold_frame, text="인덱스/표시색", padding=(5, 3))
        self.class_settings_frame.grid(row=7, column=0, columnspan=4, sticky="ew", pady=(5, 0))
        for class_index, name_var in enumerate(self.class_name_vars, start=1):
            compact_class_frame = ttk.Frame(self.class_settings_frame)
            compact_class_frame.grid(
                row=0,
                column=class_index - 1,
                sticky="ew",
                padx=(0 if class_index == 1 else 4, 0),
            )
            ttk.Label(compact_class_frame, text=f"{class_index}").pack(side="left", padx=(0, 2))
            ttk.Entry(
                compact_class_frame,
                textvariable=name_var,
                width=8,
            ).pack(side="left", padx=(0, 2), fill="x", expand=True)
            color_button = tk.Button(
                compact_class_frame,
                text=self._rgb_to_hex(self.class_colors[class_index - 1]),
                width=7,
                command=lambda idx=class_index - 1: self.choose_class_color(idx),
            )
            color_button.pack(side="left")
            self.class_color_buttons.append(color_button)
            visibility_button = ttk.Checkbutton(
                self.class_settings_frame,
                text="화면 표시",
                variable=self.class_visible_vars[class_index - 1],
                command=self._on_class_visibility_changed,
            )
            visibility_button.grid(
                row=1,
                column=class_index - 1,
                sticky="w",
                padx=(0 if class_index == 1 else 4, 0),
                pady=(3, 0),
            )
            self.class_visibility_buttons.append(visibility_button)
            self.class_settings_frame.columnconfigure(class_index - 1, weight=1)
        self._refresh_class_color_buttons()

        action_row = ttk.Frame(self.threshold_frame)
        action_row.grid(row=8, column=0, columnspan=4, sticky="ew", pady=(5, 0))
        ttk.Button(
            action_row,
            text="경계 자동설정",
            command=self.apply_valley_thresholds,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.threshold_picker_button = ttk.Button(
            action_row,
            text="밝기 스포이드",
            command=self.toggle_threshold_picker,
        )
        self.threshold_picker_button.pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(
            action_row,
            text="분석 영역 지정",
            command=self.toggle_roi_selection,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(
            action_row,
            text="보정/mask 모두 적용",
            command=self.apply_all_corrections_and_masks,
        ).pack(side="left", fill="x", expand=True)

        info_row = ttk.Frame(self.threshold_frame)
        info_row.grid(row=9, column=0, columnspan=4, sticky="ew", pady=(3, 0))
        ttk.Label(
            info_row,
            textvariable=self.pixel_probe_var,
            foreground="#444444",
            wraplength=205,
            justify="left",
        ).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ttk.Label(
            info_row,
            textvariable=self.roi_info_var,
            foreground="#444444",
            wraplength=205,
            justify="left",
        ).pack(side="left", fill="x", expand=True)

        self.histogram_canvas = HistogramCanvas(self.threshold_frame)
        self.histogram_canvas.grid(row=10, column=0, columnspan=4, sticky="ew", pady=(3, 0))
        self.threshold_frame.columnconfigure(1, weight=1)

        self.kmeans_frame = ttk.Frame(controls)

        controls.columnconfigure(1, weight=1)

        ttk.Label(
            left_panel,
            textvariable=self.summary_var,
            style="SEM.Summary.TLabel",
            wraplength=430,
            justify="left",
        ).pack(side="bottom", fill="x", pady=(3, 2), before=previews)

        self.results_notebook = ttk.Notebook(left_panel, height=165, width=360)
        self.results_notebook.pack(side="bottom", fill="x", before=previews)

        current_result_tab = ttk.Frame(self.results_notebook, padding=6)
        batch_result_tab = ttk.Frame(self.results_notebook, padding=6)
        self.results_notebook.add(current_result_tab, text="현재 결과")
        self.results_notebook.add(batch_result_tab, text="누적 결과")

        result_frame = ttk.LabelFrame(
            current_result_tab,
            text="색상별 면적비",
            padding=6,
        )
        result_frame.pack(fill="both", expand=True)

        columns = (
            "name",
            "color",
            "pixels",
            "percent",
            "rule",
        )
        self.result_tree = ttk.Treeview(
            result_frame,
            columns=columns,
            show="headings",
            selectmode="browse",
        )
        headings = {
            "name": "구분",
            "color": "표시색",
            "pixels": "픽셀 수",
            "percent": "면적비",
            "rule": "기준",
        }
        for column, title in headings.items():
            self.result_tree.heading(column, text=title)

        self.result_tree.column("name", width=90, anchor="w")
        self.result_tree.column("color", width=75, anchor="center")
        self.result_tree.column("pixels", width=85, anchor="e")
        self.result_tree.column("percent", width=72, anchor="e")
        self.result_tree.column("rule", width=220, anchor="w")

        yscroll = ttk.Scrollbar(
            result_frame,
            orient="vertical",
            command=self.result_tree.yview,
        )
        xscroll = ttk.Scrollbar(
            result_frame,
            orient="horizontal",
            command=self.result_tree.xview,
        )
        self.result_tree.configure(
            yscrollcommand=yscroll.set,
            xscrollcommand=xscroll.set,
        )

        self.result_tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        result_frame.rowconfigure(0, weight=1)
        result_frame.columnconfigure(0, weight=1)

        batch_toolbar = ttk.Frame(batch_result_tab)
        batch_toolbar.pack(fill="x", pady=(0, 6))
        ttk.Button(
            batch_toolbar,
            text="현재 결과 누적",
            command=self.add_current_result_to_batch,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            batch_toolbar,
            text="선택 삭제",
            command=self.delete_selected_batch_results,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            batch_toolbar,
            text="누적 XLSX 저장",
            command=self.save_batch_xlsx,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            batch_toolbar,
            text="누적 초기화",
            command=self.clear_batch_results,
        ).pack(side="left", padx=(0, 4))
        ttk.Checkbutton(
            batch_toolbar,
            text="분석사진 첨부",
            variable=self.attach_analysis_images_var,
        ).pack(side="left", padx=(8, 4))
        ttk.Label(
            batch_toolbar,
            textvariable=self.batch_summary_var,
            foreground="#444444",
        ).pack(side="right")

        batch_frame = ttk.LabelFrame(
            batch_result_tab,
            text="누적된 분석 결과",
            padding=6,
        )
        batch_frame.pack(fill="both", expand=True)

        self.batch_tree = ttk.Treeview(
            batch_frame,
            columns=tuple(self._batch_display_headers()),
            show="headings",
            selectmode="extended",
        )
        batch_yscroll = ttk.Scrollbar(
            batch_frame,
            orient="vertical",
            command=self.batch_tree.yview,
        )
        batch_xscroll = ttk.Scrollbar(
            batch_frame,
            orient="horizontal",
            command=self.batch_tree.xview,
        )
        self.batch_tree.configure(
            yscrollcommand=batch_yscroll.set,
            xscrollcommand=batch_xscroll.set,
        )
        self.batch_tree.grid(row=0, column=0, sticky="nsew")
        batch_yscroll.grid(row=0, column=1, sticky="ns")
        batch_xscroll.grid(row=1, column=0, sticky="ew")
        batch_frame.rowconfigure(0, weight=1)
        batch_frame.columnconfigure(0, weight=1)
        self.refresh_batch_tree()

        status = ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief="sunken",
            anchor="w",
            padding=(8, 4),
        )
        status.pack(fill="x", side="bottom", before=main_pane)
        self._setup_drag_and_drop()


    def _setup_drag_and_drop(self) -> None:
        if DND_FILES is None or not hasattr(self.root, "drop_target_register"):
            self.status_var.set("이미지 파일을 열어주세요. 드래그앤드롭은 tkinterdnd2 설치 시 활성화됩니다.")
            return
        widgets = [self.root]
        for name in ("original_canvas", "segmented_canvas"):
            if hasattr(self, name):
                widgets.append(getattr(self, name).canvas)
        for widget in widgets:
            try:
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._on_file_dropped)
            except Exception:
                pass

    def _on_file_dropped(self, event: tk.Event) -> str:
        try:
            paths = list(self.root.tk.splitlist(event.data))
        except Exception:
            paths = [str(getattr(event, "data", ""))]
        for raw_path in paths:
            path_text = str(raw_path)
            if not path_text:
                continue
            path = Path(path_text)
            if path.is_file():
                self.load_image_from_path(path)
                return "copy"
        messagebox.showwarning("안내", "드롭한 항목에서 이미지 파일을 찾지 못했습니다.")
        return "refuse_drop"

    def adjust_threshold(self, which: str, delta: int) -> None:
        default = self._safe_int_from_var(
            self.dark_threshold_var if which == "dark" else self.bright_threshold_var,
            0,
        )
        self._set_threshold_value(which, default + int(delta))
        self.schedule_threshold_realtime_analysis()

    def toggle_roi_selection(self) -> None:
        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return
        self.stop_threshold_picker()
        self.roi_select_active = not self.roi_select_active
        self.original_canvas.set_selection_mode(self.roi_select_active)
        if self.roi_select_active:
            self.status_var.set("원본 이미지에서 드래그하여 분석할 사각 영역을 지정하세요. 지정된 영역은 Esc로 해제할 수 있습니다.")
        else:
            self.status_var.set("분석 영역 지정 모드를 종료했습니다.")

    def on_roi_selected(self, rect: tuple[int, int, int, int]) -> None:
        if self.image_data is None:
            return
        normalized = normalize_roi_rect(rect, self.image_data.width, self.image_data.height)
        if normalized is None:
            return
        self.roi_rect = normalized
        self.roi_select_active = False
        self.original_canvas.set_selection_mode(False)
        self.original_canvas.set_roi_rect(normalized)
        self.segmented_canvas.set_roi_rect(normalized)
        x0, y0, x1, y1 = normalized
        self.roi_info_var.set(f"분석 영역: x {x0}~{x1 - 1}, y {y0}~{y1 - 1} / {x1 - x0}×{y1 - y0}px")
        self._update_histogram_for_current_image()
        if not self.auto_apply_valley_thresholds("분석 영역 지정"):
            self.schedule_threshold_realtime_analysis()
            self.status_var.set("분석 영역을 지정했습니다. 이후 면적비와 분포도는 해당 영역 기준으로 계산됩니다.")

    def clear_roi(self, status_message: str = "분석 영역을 전체 이미지로 되돌렸습니다.") -> None:
        self.roi_rect = None
        self.roi_select_active = False
        if hasattr(self, "original_canvas"):
            self.original_canvas.set_selection_mode(False)
            self.original_canvas.set_roi_rect(None)
        if hasattr(self, "segmented_canvas"):
            self.segmented_canvas.set_roi_rect(None)
        self.roi_info_var.set("분석 영역: 전체 이미지")
        self._update_histogram_for_current_image()
        if not self.auto_apply_valley_thresholds(status_message):
            self.schedule_threshold_realtime_analysis()
            self.status_var.set(status_message)

    def _on_canvas_view_changed(self, source: ImageCanvas) -> None:
        if self._syncing_canvas_view or not self.sync_view_var.get():
            return
        if not hasattr(self, "original_canvas") or not hasattr(self, "segmented_canvas"):
            return

        target = self.segmented_canvas if source is self.original_canvas else self.original_canvas
        if source.image is None or target.image is None:
            return

        state = source.get_view_state()
        self._syncing_canvas_view = True
        try:
            target.apply_view_state(state, notify=False)
        finally:
            self._syncing_canvas_view = False

    def _on_sync_view_toggled(self) -> None:
        if self.sync_view_var.get():
            self._on_canvas_view_changed(self.original_canvas)
            self.status_var.set("원본/분석 결과창 확대·위치 동기화 모드가 켜졌습니다.")
        else:
            self.status_var.set("원본/분석 결과창 확대·위치 동기화 모드가 꺼졌습니다.")

    def _create_default_groups(self) -> None:
        self.groups = []
        for name in ["검은색", "회색", "흰색"]:
            self._append_group(name)
        self.refresh_group_tree()
        if self.groups:
            self.group_tree.selection_set(self.groups[0].group_id)

    def _append_group(self, name: str) -> SampleGroup:
        index = len(self.groups)
        group = SampleGroup(
            group_id=str(uuid.uuid4()),
            name=name,
            display_color=GROUP_PALETTE[index % len(GROUP_PALETTE)],
        )
        self.groups.append(group)
        return group

    def selected_group(self) -> SampleGroup | None:
        selection = self.group_tree.selection()
        if not selection:
            return None
        group_id = selection[0]
        return next(
            (group for group in self.groups if group.group_id == group_id),
            None,
        )

    def refresh_group_tree(self) -> None:
        selected_id = None
        selection = self.group_tree.selection()
        if selection:
            selected_id = selection[0]

        for item in self.group_tree.get_children():
            self.group_tree.delete(item)

        for group in self.groups:
            representative = (
                str(representative_raw_value(group))
                if group.samples
                else "미지정"
            )
            tag = f"group_{group.group_id}"
            self.group_tree.tag_configure(
                tag,
                foreground="#000000",
            )
            self.group_tree.insert(
                "",
                "end",
                iid=group.group_id,
                values=(group.name, len(group.samples), representative),
                tags=(tag,),
            )

        if selected_id and self.group_tree.exists(selected_id):
            self.group_tree.selection_set(selected_id)
        elif self.groups:
            self.group_tree.selection_set(self.groups[0].group_id)

        self.update_markers()

    def _on_group_selection_changed(self) -> None:
        if self.picker_active:
            group = self.selected_group()
            if group:
                self.status_var.set(
                    f"[{group.name}] 그룹에 표본을 추가합니다. 원본 이미지를 클릭하세요."
                )

    def add_group(self) -> None:
        name = simpledialog.askstring(
            "그룹 추가",
            "새 그룹 이름:",
            parent=self.root,
        )
        if name is None:
            return
        name = name.strip() or f"그룹 {len(self.groups) + 1}"
        group = self._append_group(name)
        self.refresh_group_tree()
        self.group_tree.selection_set(group.group_id)
        self.group_tree.see(group.group_id)

    def rename_selected_group(self) -> None:
        group = self.selected_group()
        if group is None:
            messagebox.showwarning("안내", "이름을 바꿀 그룹을 선택하세요.")
            return

        name = simpledialog.askstring(
            "이름 변경",
            "새 그룹 이름:",
            initialvalue=group.name,
            parent=self.root,
        )
        if name is None:
            return

        group.name = name.strip() or group.name
        self.refresh_group_tree()

    def delete_selected_group(self) -> None:
        group = self.selected_group()
        if group is None:
            messagebox.showwarning("안내", "삭제할 그룹을 선택하세요.")
            return

        if len(self.groups) <= 2:
            messagebox.showwarning("안내", "최소 2개 그룹은 유지해야 합니다.")
            return

        if not messagebox.askyesno(
            "그룹 삭제",
            f"'{group.name}' 그룹과 표본 {len(group.samples)}개를 삭제할까요?",
        ):
            return

        self.groups = [
            item for item in self.groups if item.group_id != group.group_id
        ]
        self.refresh_group_tree()

    def clear_selected_group_samples(self) -> None:
        group = self.selected_group()
        if group is None:
            messagebox.showwarning("안내", "그룹을 선택하세요.")
            return

        group.samples.clear()
        self.refresh_group_tree()
        self.status_var.set(f"[{group.name}] 그룹의 표본을 모두 삭제했습니다.")

    def remove_last_sample(self) -> None:
        group = self.selected_group()
        if group is None or not group.samples:
            messagebox.showwarning("안내", "삭제할 표본이 없습니다.")
            return

        removed = group.samples.pop()
        self.refresh_group_tree()
        self.status_var.set(
            f"[{group.name}] 마지막 표본 {removed.point}을 삭제했습니다."
        )

    def toggle_picker(self) -> None:
        if self.picker_active:
            self.stop_picker()
            return

        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return

        group = self.selected_group()
        if group is None:
            messagebox.showwarning("안내", "표본을 추가할 그룹을 선택하세요.")
            return

        self.picker_active = True
        self.picker_button.configure(text="스포이드 종료")
        self.original_canvas.set_crosshair(True)
        self.status_var.set(
            f"[{group.name}] 그룹에 표본을 추가합니다. 여러 지점을 클릭하고 Esc로 종료하세요."
        )

    def stop_picker(self) -> None:
        self.picker_active = False
        self.picker_button.configure(text="스포이드 시작")
        if not self.threshold_picker_active:
            self.original_canvas.set_crosshair(False)

    def on_original_image_click(self, x: int, y: int) -> None:
        if self.image_data is None:
            return

        if self.mode_var.get() == "명암 임계값" and self.threshold_picker_active:
            gray = raw_to_gray_native(self.image_data)
            brightness = int(gray[y, x])
            raw_value = sample_raw_median(self.image_data, x, y, 0)
            self.threshold_probe_marker = (x, y, brightness)
            self.update_markers()
            self.pixel_probe_var.set(
                f"밝기 스포이드: ({x}, {y}) 밝기값 {brightness} / 원시 픽셀 {raw_value}"
            )
            self.status_var.set(
                f"스포이드 측정: ({x}, {y}) 밝기값 {brightness} "
                f"({self.image_data.bit_depth}-bit 원시값)"
            )
            return

        # v5에서는 다중 스포이드 모드를 UI에서 제거했지만, 이전 설정 파일/실행 중 상태에 대한 안전장치로 유지한다.
        if not self.picker_active:
            return

        group = self.selected_group()
        if group is None:
            self.stop_picker()
            return

        radius = max(0, int(self.sample_radius_var.get()))
        raw_value = sample_raw_median(
            self.image_data,
            x,
            y,
            radius,
        )
        group.samples.append(
            Sample(
                point=(x, y),
                raw_value=raw_value,
            )
        )
        self.refresh_group_tree()
        self.group_tree.selection_set(group.group_id)

        patch_size = 2 * radius + 1
        self.status_var.set(
            f"[{group.name}] 표본 추가: ({x}, {y}), 원시값 {raw_value}, "
            f"{patch_size}×{patch_size} 중앙값"
        )

    def update_markers(self) -> None:
        markers: list[tuple[int, int, str, tuple[int, int, int]]] = []

        for group in self.groups:
            for index, sample in enumerate(group.samples, start=1):
                markers.append(
                    (
                        sample.point[0],
                        sample.point[1],
                        f"{group.name}:{index}",
                        group.display_color,
                    )
                )

        if self.threshold_probe_marker is not None:
            x, y, brightness = self.threshold_probe_marker
            markers.append((x, y, f"밝기 {brightness}", (255, 255, 0)))

        self.original_canvas.set_markers(markers)

    def _handle_escape(self) -> None:
        was_roi_selecting = self.roi_select_active
        self.stop_picker()
        self.stop_threshold_picker()
        self.roi_select_active = False
        if hasattr(self, "original_canvas"):
            self.original_canvas.set_selection_mode(False)

        if was_roi_selecting:
            self.status_var.set("분석 영역 지정 모드를 취소했습니다.")
            return

        if self.roi_rect is not None:
            self.clear_roi(status_message="Esc로 분석 영역을 해제했습니다.")
            return

        self.status_var.set("선택/스포이드 모드를 종료했습니다.")

    def _register_threshold_traces(self) -> None:
        self.dark_threshold_var.trace_add(
            "write",
            lambda *_args: self._on_threshold_entry_changed(),
        )
        self.bright_threshold_var.trace_add(
            "write",
            lambda *_args: self._on_threshold_entry_changed(),
        )
        self.min_dark_area_var.trace_add(
            "write",
            lambda *_args: self.schedule_threshold_realtime_analysis(),
        )
        self.dark_rise_boundary_correction_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        self.isolated_boundary_correction_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        self.bright_isolated_correction_radius_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        self.white_mask_var.trace_add(
            "write",
            lambda *_args: self._on_mask_setting_changed(),
        )
        self.gray_mask_var.trace_add(
            "write",
            lambda *_args: self._on_mask_setting_changed(),
        )
        self.gray_mask_radius_var.trace_add(
            "write",
            lambda *_args: self._on_mask_setting_changed(),
        )
        self.mask_second_boundary_var.trace_add(
            "write",
            lambda *_args: self._on_boundary_correction_changed(),
        )
        for name_var in self.class_name_vars:
            name_var.trace_add(
                "write",
                lambda *_args: self._on_class_settings_changed(),
            )

    def apply_all_corrections_and_masks(self) -> None:
        self.dark_rise_boundary_correction_var.set(True)
        self.isolated_boundary_correction_var.set(True)
        self.white_mask_var.set(True)
        self.gray_mask_var.set(True)
        self.mask_second_boundary_var.set(True)
        self.apply_valley_thresholds()
        self.status_var.set("보정/mask 및 2차경계설정을 모두 켜고 경계 자동설정을 적용했습니다.")

    def _rgb_to_hex(self, color: tuple[int, int, int]) -> str:
        return "#{:02X}{:02X}{:02X}".format(
            int(color[0]),
            int(color[1]),
            int(color[2]),
        )

    def _class_names(self) -> list[str]:
        defaults = ["어두운색", "중간색", "밝은색"]
        names: list[str] = []
        for index, variable in enumerate(self.class_name_vars):
            try:
                value = str(variable.get()).strip()
            except tk.TclError:
                value = ""
            names.append(value or defaults[index])
        return names

    def _class_colors(self) -> list[tuple[int, int, int]]:
        return [tuple(int(channel) for channel in color) for color in self.class_colors]

    def _refresh_segmented_display(self, preserve_view: bool = True) -> None:
        """원본 분석 결과를 보존하면서 선택한 상만 미리보기에 표시한다."""
        if self.segmented_rgb8 is None:
            self.segmented_canvas.set_image(None)
            return

        display_rgb8 = self.segmented_rgb8
        labels = self.label_mask_uint16
        if self.mode_var.get() == "명암 임계값" and labels is not None:
            visible = [variable.get() for variable in self.class_visible_vars]
            if not all(visible):
                # 색상/이름 대신 라벨 인덱스로 선택하므로 사용자 설정 변경에도 유지된다.
                hidden = np.zeros(labels.shape, dtype=bool)
                for label_id, is_visible in enumerate(visible, start=1):
                    if not is_visible:
                        hidden |= labels == label_id
                display_rgb8 = self.segmented_rgb8.copy()
                # 숨긴 상은 캔버스 배경색으로 표시한다. ROI 밖의 기존 표시는 유지한다.
                display_rgb8[hidden] = (32, 33, 36)

        self.segmented_canvas.set_image(
            Image.fromarray(display_rgb8, mode="RGB"),
            preserve_view=preserve_view,
        )

    def _on_class_visibility_changed(self) -> None:
        self._refresh_segmented_display(preserve_view=True)
        if self.segmented_rgb8 is None:
            return
        visible_names = [
            f"{index}: {name}"
            for index, (name, variable) in enumerate(
                zip(self._class_names(), self.class_visible_vars), start=1
            )
            if variable.get()
        ]
        selection = ", ".join(visible_names) if visible_names else "모든 상 숨김"
        self.status_var.set(f"화면 표시: {selection} / 면적비·저장은 전체 상 기준")

    def _refresh_class_color_buttons(self) -> None:
        if not hasattr(self, "class_color_buttons"):
            return
        for index, button in enumerate(self.class_color_buttons):
            if index >= len(self.class_colors):
                continue
            hex_color = self._rgb_to_hex(self.class_colors[index])
            luminance = (
                0.2126 * self.class_colors[index][0]
                + 0.7152 * self.class_colors[index][1]
                + 0.0722 * self.class_colors[index][2]
            )
            fg = "#FFFFFF" if luminance < 125 else "#000000"
            try:
                button.configure(text=hex_color, bg=hex_color, fg=fg, activebackground=hex_color)
            except tk.TclError:
                pass

    def choose_class_color(self, index: int) -> None:
        if not (0 <= index < len(self.class_colors)):
            return
        initial = self._rgb_to_hex(self.class_colors[index])
        selected = colorchooser.askcolor(
            color=initial,
            title=f"표시색 선택 - {self._class_names()[index]}",
            parent=self.root,
        )
        rgb = selected[0] if selected else None
        if rgb is None:
            return
        self.class_colors[index] = tuple(int(round(channel)) for channel in rgb)
        self._refresh_class_color_buttons()
        self._on_class_settings_changed()

    def _on_class_settings_changed(self) -> None:
        if hasattr(self, "batch_tree"):
            self.refresh_batch_tree()
        if hasattr(self, "root") and self.image_data is not None:
            self.schedule_threshold_realtime_analysis()

    def _refresh_auto_boundary_after_option_change(
        self,
        apply_to_threshold_inputs: bool,
        reason: str = "",
    ) -> None:
        """
        보정/마스크 옵션 변경 후 자동경계 후보, 분포도 marker, 실제 분석 결과를 한 번에 갱신한다.

        - apply_to_threshold_inputs=True:
          새로 계산된 자동경계 후보를 어두운/밝은 경계 입력값에도 즉시 반영한다.
          다크 기울기 보정, 밝은 경계 보정, mask 적용 2차경계설정처럼
          임계값 자체를 바꾸는 옵션에 사용한다.

        - apply_to_threshold_inputs=False:
          현재 수동/기존 임계값은 유지하고 분포도와 분석 결과만 갱신한다.
          white/gray mask만 바뀌고 2차경계설정이 꺼져 있을 때 사용한다.
        """
        if not hasattr(self, "root") or self.image_data is None:
            return

        self._update_histogram_for_current_image()

        applied = False
        if apply_to_threshold_inputs and self._histogram_valley_values is not None:
            dark, bright = self._histogram_valley_values
            if 0 <= int(dark) < int(bright) <= int(self.image_data.max_value):
                self._set_threshold_value("dark", int(dark))
                self._set_threshold_value("bright", int(bright))
                applied = True

        # _update_histogram_for_current_image()는 후보선을 갱신하고,
        # _set_threshold_value()는 실제 적용선을 갱신한다. 마지막으로 한 번 더 그려
        # 체크/해제 직후 분포도에 현재 적용값이 즉시 보이게 한다.
        self._update_histogram_threshold_lines()
        self.schedule_threshold_realtime_analysis()

        if applied and reason:
            try:
                dark = int(str(self.dark_threshold_var.get()).strip())
                bright = int(str(self.bright_threshold_var.get()).strip())
                self.status_var.set(f"{reason}: 자동 경계값 반영 - 어두운 {dark}, 밝은 {bright}")
            except (ValueError, tk.TclError):
                self.status_var.set(f"{reason}: 자동 경계값을 반영했습니다.")
        elif reason:
            self.status_var.set(f"{reason}: 현재 경계값으로 결과를 갱신했습니다.")

    def _on_boundary_correction_changed(self) -> None:
        # 다크 기울기 보정, 밝은 경계 보정, 밝은 보정 범위,
        # mask 적용 2차경계설정은 자동경계 후보 자체를 바꾸므로
        # 체크/해제 즉시 실제 입력 경계값에도 반영한다.
        self._refresh_auto_boundary_after_option_change(
            apply_to_threshold_inputs=True,
            reason="보정 옵션 변경",
        )

    def _on_mask_setting_changed(self) -> None:
        # white/gray mask는 기본적으로 라벨 후처리 옵션이다.
        # 단, mask 적용 2차경계설정이 켜져 있으면 자동경계 계산에도 영향을 주므로
        # 체크/해제 즉시 새 자동경계값을 입력값에 반영한다.
        apply_to_inputs = bool(self.mask_second_boundary_var.get())
        self._refresh_auto_boundary_after_option_change(
            apply_to_threshold_inputs=apply_to_inputs,
            reason="mask 옵션 변경",
        )

    def _safe_int_from_var(self, variable: tk.Variable, default: int) -> int:
        try:
            return int(str(variable.get()).strip())
        except (ValueError, tk.TclError):
            return int(default)

    def _set_threshold_value(self, which: str, value: int) -> None:
        if self.image_data is not None:
            max_value = self.image_data.max_value
        else:
            max_value = 255
        value = min(max(int(round(value)), 0), max_value)

        self._threshold_syncing = True
        try:
            if which == "dark":
                self.dark_threshold_var.set(str(value))
                self.dark_slider_var.set(value)
            else:
                self.bright_threshold_var.set(str(value))
                self.bright_slider_var.set(value)
        finally:
            self._threshold_syncing = False

        self._update_histogram_threshold_lines()

    def _configure_threshold_range(self, max_value: int) -> None:
        max_value = int(max_value)
        self.dark_scale.configure(from_=0, to=max_value)
        self.bright_scale.configure(from_=0, to=max_value)
        self._set_threshold_value("dark", self._safe_int_from_var(self.dark_threshold_var, 0))
        self._set_threshold_value("bright", self._safe_int_from_var(self.bright_threshold_var, max_value))

    def _on_threshold_slider_changed(self, which: str, value: object) -> None:
        if self._threshold_syncing:
            return
        try:
            threshold = int(round(float(value)))
        except (TypeError, ValueError):
            return
        self._set_threshold_value(which, threshold)
        self.schedule_threshold_realtime_analysis()

    def _on_threshold_entry_changed(self) -> None:
        if self._threshold_syncing:
            return

        try:
            dark, bright, _min_area = self._get_threshold_values()
        except ValueError as exc:
            self._invalidate_analysis()
            self.segmented_canvas.set_image(None)
            self.status_var.set(str(exc))
            return

        self._threshold_syncing = True
        try:
            self.dark_slider_var.set(dark)
            self.bright_slider_var.set(bright)
        finally:
            self._threshold_syncing = False

        self._update_histogram_threshold_lines()
        self.schedule_threshold_realtime_analysis()

    def _get_threshold_values(self) -> tuple[int, int, int]:
        if self.image_data is None:
            max_value = 255
        else:
            max_value = self.image_data.max_value

        try:
            dark = int(str(self.dark_threshold_var.get()).strip())
            bright = int(str(self.bright_threshold_var.get()).strip())
        except (ValueError, tk.TclError):
            raise ValueError("임계값은 정수로 입력해야 합니다.")

        if not (0 <= dark < bright <= max_value):
            raise ValueError(
                f"임계값 조건: 0 ≤ 어두운 경계 < 밝은 경계 ≤ {max_value}"
            )
        return dark, bright, 0

    def _update_histogram_threshold_lines(self) -> None:
        if not hasattr(self, "histogram_canvas"):
            return
        dark: int | None
        bright: int | None
        try:
            dark = int(str(self.dark_threshold_var.get()).strip())
        except (ValueError, tk.TclError):
            dark = None
        try:
            bright = int(str(self.bright_threshold_var.get()).strip())
        except (ValueError, tk.TclError):
            bright = None
        self.histogram_canvas.set_thresholds(dark, bright)

    def _update_histogram_for_current_image(self) -> None:
        if self.image_data is None:
            self._histogram_counts = None
            self._histogram_base_valley_values = None
            self._histogram_valley_values = None
            self.valley_value_var.set("경계 자동설정: 이미지 없음")
            self.histogram_canvas.set_histogram(None, 255, None, None)
            return

        gray = raw_to_gray_native(self.image_data)
        roi_mask = make_roi_mask(gray.shape, self.roi_rect)
        values = gray[roi_mask]
        counts, _edges = np.histogram(
            values.reshape(-1),
            bins=256,
            range=(0, self.image_data.max_value + 1),
        )
        self._histogram_counts = counts.astype(np.int64)
        base_valley_values = calculate_histogram_valley_thresholds(
            self._histogram_counts,
            self.image_data.max_value,
        )
        valley_values = base_valley_values
        self._histogram_base_valley_values = base_valley_values
        correction_notes: list[str] = []
        if base_valley_values is not None:
            working_values = base_valley_values

            if self.dark_rise_boundary_correction_var.get():
                corrected_dark = refine_dark_threshold_to_rise_onset(
                    self._histogram_counts,
                    self.image_data.max_value,
                    working_values,
                )
                if corrected_dark is not None:
                    previous_dark = working_values[0]
                    working_values = (corrected_dark, working_values[1])
                    if corrected_dark != previous_dark:
                        correction_notes.append(f"다크 기울기 보정 {previous_dark}→{corrected_dark}")
                    else:
                        correction_notes.append("다크 기울기 보정 이동 없음")

            if self.isolated_boundary_correction_var.get():
                try:
                    bright_radius_8bit = int(self.bright_isolated_correction_radius_var.get())
                except (ValueError, tk.TclError):
                    bright_radius_8bit = 5
                corrected = refine_thresholds_by_isolated_pixel_minimization(
                    self.image_data,
                    working_values,
                    bright_radius_8bit=bright_radius_8bit,
                    roi_rect=self.roi_rect,
                )
                if corrected is not None:
                    previous_bright = working_values[1]
                    working_values = corrected
                    if corrected[1] != previous_bright:
                        correction_notes.append(f"밝은 고립픽셀 보정 {previous_bright}→{corrected[1]}")
                    else:
                        correction_notes.append("밝은 고립픽셀 보정 이동 없음")

            if self.mask_second_boundary_var.get():
                corrected = refine_thresholds_by_masked_second_boundary(
                    self.image_data,
                    working_values,
                    roi_rect=self.roi_rect,
                    use_white_mask=bool(self.white_mask_var.get()),
                    use_gray_mask=bool(self.gray_mask_var.get()),
                    gray_mask_radius=self._safe_int_from_var(self.gray_mask_radius_var, 3),
                    search_radius_8bit=8,
                )
                if corrected is not None:
                    previous_dark, previous_bright = working_values
                    working_values = corrected
                    moves = []
                    if corrected[0] != previous_dark:
                        moves.append(f"어두운 {previous_dark}→{corrected[0]}")
                    if corrected[1] != previous_bright:
                        moves.append(f"밝은 {previous_bright}→{corrected[1]}")
                    if moves:
                        correction_notes.append("mask 2차경계 " + ", ".join(moves))
                    else:
                        correction_notes.append("mask 2차경계 이동 없음")

            valley_values = working_values
        correction_note = (" / " + " / ".join(correction_notes)) if correction_notes else ""

        self._histogram_valley_values = valley_values
        if valley_values is None:
            self.valley_value_var.set("경계 자동설정: 계산 실패")
        else:
            dark, bright = valley_values
            self.valley_value_var.set(
                f"경계 자동설정 후보: 어두운 경계 {dark}, 밝은 경계 {bright} "
                f"({self.image_data.bit_depth}-bit 원시값){correction_note}"
            )
        self.histogram_canvas.set_histogram(
            self._histogram_counts,
            self.image_data.max_value,
            self._histogram_base_valley_values,
            self._histogram_valley_values,
        )
        self._update_histogram_threshold_lines()

    @property
    def is_busy(self):
        return self._threshold_after_id is not None or self._analysis_future is not None

    def _invalidate_analysis(self):
        self._threshold_generation += 1
        if self._threshold_after_id is not None:
            self.root.after_cancel(self._threshold_after_id)
            self._threshold_after_id = None
        if self._analysis_future is not None:
            self._analysis_future.cancel()
        self.root.config(cursor="")
        self.results = []
        self.segmented_rgb8 = self.label_mask_uint16 = None
        if self.segmented_canvas.image is not None:
            self._saved_segmented_view = self.segmented_canvas.get_view_state()
        self.segmented_canvas.set_image(None)
        self.clear_results()

    def stop_analysis(self):
        if self.is_busy:
            self._invalidate_analysis()
            self.status_var.set("분석 중단")

    def close(self):
        self.stop_analysis()
        if self._analysis_poll is not None:
            self.root.after_cancel(self._analysis_poll)
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def schedule_threshold_realtime_analysis(self) -> None:
        if self.image_data is None:
            return
        self._invalidate_analysis()
        self._update_histogram_threshold_lines()
        self._threshold_after_id = self.root.after(140, self._submit_analysis)

    def _submit_analysis(self):
        self._threshold_after_id = None
        try:
            dark, bright, min_area = self._get_threshold_values()
        except ValueError as exc:
            self.status_var.set(str(exc))
            return
        self.status_var.set("분석 중…")
        self.root.config(cursor="watch")
        # Snapshot Tk inputs here. The worker only reads the image data.
        self._analysis_future = self._executor.submit(
            analyze_threshold, self.image_data, dark, bright, min_area, self.roi_rect,
            bool(self.white_mask_var.get()), bool(self.gray_mask_var.get()),
            self._safe_int_from_var(self.gray_mask_radius_var, 3),
            self._class_names(), self._class_colors(),
        )
        if self._analysis_poll is not None:
            self.root.after_cancel(self._analysis_poll)
        self._poll_analysis(self._threshold_generation)

    def _poll_analysis(self, generation):
        self._analysis_poll = None
        future = self._analysis_future
        if not future.done():
            self._analysis_poll = self.root.after(25, self._poll_analysis, generation)
            return
        self._analysis_future = None
        if generation != self._threshold_generation or future.cancelled():
            return
        self.root.config(cursor="")
        try:
            self.segmented_rgb8, self.label_mask_uint16, self.results = future.result()
        except Exception as exc:
            self.segmented_canvas.set_image(None)
            self.status_var.set(f"분석 실패 · {exc}")
            return
        self._refresh_segmented_display(preserve_view=True)
        if self.sync_view_var.get():
            self._on_canvas_view_changed(self.original_canvas)
        else:
            self.segmented_canvas.apply_view_state(self._saved_segmented_view)
        self._saved_segmented_view = None
        self.show_results(self.results)
        self.status_var.set("분석 완료")

    def toggle_threshold_picker(self) -> None:
        if self.threshold_picker_active:
            self.stop_threshold_picker()
            return

        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return

        self.threshold_picker_active = True
        self.threshold_picker_button.configure(text="밝기 스포이드 종료")
        self.original_canvas.set_crosshair(True)
        self.pixel_probe_var.set("밝기 스포이드: 원본 이미지에서 확인할 픽셀을 클릭하세요.")
        self.status_var.set("원본 이미지에서 픽셀을 클릭하면 해당 위치의 밝기값이 표시됩니다.")

    def stop_threshold_picker(self) -> None:
        self.threshold_picker_active = False
        if hasattr(self, "threshold_picker_button"):
            self.threshold_picker_button.configure(text="밝기 스포이드 시작")
        self.original_canvas.set_crosshair(False)

    def _toggle_mode_controls(self) -> None:
        self.picker_frame.grid_remove()
        self.threshold_frame.grid_remove()
        self.kmeans_frame.grid_remove()
        self.mode_var.set("명암 임계값")
        self.stop_picker()
        self.threshold_frame.grid()
        self.original_canvas.set_crosshair(self.threshold_picker_active or self.roi_select_active)
        self.schedule_threshold_realtime_analysis()

    def open_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="분석할 이미지 선택",
            filetypes=SUPPORTED_FILETYPES,
        )
        if not filename:
            return
        self.load_image_from_path(Path(filename))

    def load_image_from_path(self, path: Path) -> None:
        try:
            path = Path(path)
            image_data = load_image_preserve_depth(path)

            self._invalidate_analysis()
            self._saved_segmented_view = None
            self.image_path = path
            self.image_data = image_data
            self.segmented_rgb8 = None
            self.label_mask_uint16 = None
            self.results = []
            preserved_roi = normalize_roi_rect(self.roi_rect, image_data.width, image_data.height)
            self.roi_rect = preserved_roi
            self.roi_select_active = False

            preview_image = Image.fromarray(image_data.preview_rgb8, mode="RGB")
            self.original_canvas.set_image(preview_image)
            self.original_canvas.set_selection_mode(False)
            self.original_canvas.set_roi_rect(preserved_roi)
            self.segmented_canvas.set_image(None)
            self.segmented_canvas.set_roi_rect(preserved_roi)
            if preserved_roi is None:
                self.roi_info_var.set("분석 영역: 전체 이미지")
            else:
                x0, y0, x1, y1 = preserved_roi
                self.roi_info_var.set(f"분석 영역 유지: x {x0}~{x1 - 1}, y {y0}~{y1 - 1} / {x1 - x0}×{y1 - y0}px")
            self.clear_results()

            # 비트 깊이에 맞춰 임계값 초기화
            self._threshold_syncing = True
            try:
                if image_data.bit_depth == 16:
                    self.dark_threshold_var.set(str(round(110 / 255 * 65535)))
                    self.bright_threshold_var.set(str(round(180 / 255 * 65535)))
                else:
                    self.dark_threshold_var.set("110")
                    self.bright_threshold_var.set("180")
            finally:
                self._threshold_syncing = False
            self._configure_threshold_range(image_data.max_value)
            self._update_histogram_for_current_image()
            self.threshold_probe_marker = None
            self.pixel_probe_var.set("밝기 스포이드: 대기")
            self.update_markers()

            dnd_note = " / 드래그앤드롭 가능" if DND_FILES is not None else ""
            self.image_info_var.set(
                f"{image_data.width}×{image_data.height} / "
                f"{image_data.source_description} / "
                f"{format_dpi(image_data.source_dpi)}"
            )
            self.status_var.set(
                f"불러옴: {path.name}. 분석은 {image_data.bit_depth}-bit 원본값으로 수행됩니다. "
                f"마우스 휠로 확대하고 가운데/오른쪽 드래그로 이동할 수 있습니다. "
                f"화면 미리보기만 자동 대비가 적용됩니다{dnd_note}."
            )
            if not self.auto_apply_valley_thresholds("이미지 불러오기"):
                self.schedule_threshold_realtime_analysis()
        except Exception as exc:
            messagebox.showerror("이미지 열기 오류", str(exc))

    def apply_valley_thresholds(self, silent: bool = False) -> bool:
        if self.image_data is None:
            if not silent:
                messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return False

        thresholds = self._histogram_valley_values
        if thresholds is None:
            self._update_histogram_for_current_image()
            thresholds = self._histogram_valley_values

        if thresholds is None:
            if not silent:
                messagebox.showwarning("안내", "경계 자동설정 후보를 계산하지 못했습니다.")
            return False

        dark, bright = thresholds
        if dark >= bright:
            if not silent:
                messagebox.showwarning("안내", "유효한 최소점 경계값을 찾지 못했습니다.")
            return False

        self._set_threshold_value("dark", dark)
        self._set_threshold_value("bright", bright)
        if not silent:
            self.status_var.set(
                f"자동 경계값을 적용했습니다: "
                f"어두운 경계 {dark}, 밝은 경계 {bright}."
            )
        self.schedule_threshold_realtime_analysis()
        return True

    def auto_apply_valley_thresholds(self, reason: str = "") -> bool:
        applied = self.apply_valley_thresholds(silent=True)
        if applied:
            try:
                dark = int(str(self.dark_threshold_var.get()).strip())
                bright = int(str(self.bright_threshold_var.get()).strip())
                prefix = f"{reason}: " if reason else ""
                self.status_var.set(
                    f"{prefix}자동 경계값 적용 - 어두운 경계 {dark}, 밝은 경계 {bright}."
                )
            except (ValueError, tk.TclError):
                pass
        elif reason:
            self.status_var.set(f"{reason}: 자동 경계값을 계산하지 못했습니다.")
        return applied

    def start_analysis(self) -> None:
        if self.image_data is None:
            messagebox.showwarning("안내", "먼저 이미지를 열어주세요.")
            return
        self._invalidate_analysis()
        self._submit_analysis()

    def clear_results(self) -> None:
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        self.summary_var.set("분석 결과가 여기에 표시됩니다.")

    def show_results(self, results: list[AnalysisResult]) -> None:
        self.clear_results()

        for index, result in enumerate(results):
            tag = f"result_{index}"
            luminance = (
                0.2126 * result.display_color[0]
                + 0.7152 * result.display_color[1]
                + 0.0722 * result.display_color[2]
            )
            foreground = "#FFFFFF" if luminance < 125 else "#000000"
            background = "#{:02X}{:02X}{:02X}".format(*result.display_color)
            self.result_tree.tag_configure(
                tag,
                background=background,
                foreground=foreground,
            )
            self.result_tree.insert(
                "",
                "end",
                values=(
                    result.name,
                    background,
                    f"{result.pixels:,}",
                    f"{result.percent:.2f}%",
                    result.rule,
                ),
                tags=(tag,),
            )

        summary = " / ".join(
            f"{result.name} {result.percent:.2f}%"
            for result in results
        )
        self.summary_var.set(summary)

    def _default_output_path(self, suffix_text: str, extension: str) -> Path:
        if self.image_path is None:
            return Path(f"result_{suffix_text}.{extension}")
        return self.image_path.with_name(
            f"{self.image_path.stem}_{suffix_text}.{extension}"
        )

    def save_segmented_preview(self) -> None:
        if self.segmented_rgb8 is None:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        default_path = self._default_output_path("segmented_preview", "png")
        filename = filedialog.asksaveasfilename(
            title="분석 결과 미리보기 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("TIFF", "*.tif *.tiff")],
        )
        if not filename:
            return

        try:
            path = Path(filename)
            output_image = Image.fromarray(self.segmented_rgb8, mode="RGB")
            save_kwargs: dict[str, object] = {}

            if self.image_data is not None and self.image_data.source_dpi is not None:
                save_kwargs["dpi"] = self.image_data.source_dpi

            if path.suffix.lower() in (".tif", ".tiff"):
                save_kwargs["compression"] = "tiff_deflate"

            output_image.save(path, **save_kwargs)

            dpi_note = (
                format_dpi(self.image_data.source_dpi)
                if self.image_data is not None
                else "DPI 메타데이터 없음"
            )
            self.status_var.set(
                f"분석 결과 미리보기 저장: {path} / "
                f"{output_image.width}×{output_image.height}px / {dpi_note}"
            )
        except Exception as exc:
            messagebox.showerror("저장 오류", str(exc))

    def save_label_mask(self) -> None:
        if self.label_mask_uint16 is None:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        default_path = self._default_output_path("label_mask_16bit", "tif")
        filename = filedialog.asksaveasfilename(
            title="16-bit 라벨 마스크 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".tif",
            filetypes=[
                ("16-bit TIFF", "*.tif *.tiff"),
                ("16-bit PNG", "*.png"),
            ],
        )
        if not filename:
            return

        try:
            path = Path(filename)
            mask = self.label_mask_uint16.astype(np.uint16)
            output_image = Image.fromarray(mask)
            save_kwargs: dict[str, object] = {}

            if self.image_data is not None and self.image_data.source_dpi is not None:
                save_kwargs["dpi"] = self.image_data.source_dpi

            if path.suffix.lower() in (".tif", ".tiff"):
                save_kwargs["compression"] = "tiff_deflate"

            output_image.save(path, **save_kwargs)

            dpi_note = (
                format_dpi(self.image_data.source_dpi)
                if self.image_data is not None
                else "DPI 메타데이터 없음"
            )
            self.status_var.set(
                f"16-bit 라벨 마스크 저장: {path} / "
                f"{output_image.width}×{output_image.height}px / "
                f"{dpi_note} / 그룹 번호 1~{int(mask.max())}"
            )
        except Exception as exc:
            messagebox.showerror("저장 오류", str(exc))

    def _configure_batch_tree_columns(self, headers: list[str]) -> None:
        if not hasattr(self, "batch_tree"):
            return

        # A caption can be edited or repeated without changing class identity.
        columns = [f"data_{index}" for index in range(len(headers))]
        self.batch_tree.configure(columns=columns)
        for index, (column, header) in enumerate(zip(columns, headers)):
            self.batch_tree.heading(column, text=header)
            if index == 0:
                self.batch_tree.column(column, width=160, anchor="w", stretch=True)
            else:
                self.batch_tree.column(column, width=105, anchor="e", stretch=False)

    def _batch_display_headers(self) -> list[str]:
        """프로그램 화면의 누적 결과 탭에는 공간을 줄이기 위해 면적비만 표시한다.
        Mean/Std는 XLSX 저장 시 면적비(%) 요약 행으로만 포함한다.
        """
        return self._area_percent_headers()

    def refresh_batch_tree(self) -> None:
        if not hasattr(self, "batch_tree"):
            return

        headers = self._batch_display_headers()
        self._configure_batch_tree_columns(headers)

        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)

        for index, row in enumerate(self.batch_results):
            values = [self._row_value(row, i) for i in range(len(headers))]
            self.batch_tree.insert("", "end", iid=str(index), values=values)

        self.batch_summary_var.set(f"누적 결과: {len(self.batch_results)}개")

    def delete_selected_batch_results(self) -> None:
        if not self.batch_results:
            self.status_var.set("누적된 결과가 없습니다.")
            return

        selection = self.batch_tree.selection() if hasattr(self, "batch_tree") else ()
        if not selection:
            messagebox.showwarning("안내", "삭제할 누적 결과 행을 선택하세요.")
            return

        indices = sorted((int(item) for item in selection), reverse=True)
        for index in indices:
            if 0 <= index < len(self.batch_results):
                del self.batch_results[index]

        self.refresh_batch_tree()
        self.status_var.set(f"선택한 누적 결과 {len(indices)}개를 삭제했습니다.")

    def _format_stat_value(self, value: float | None) -> str:
        if value is None or not np.isfinite(value):
            return ""
        return f"{value:.6f}"

    def _area_percent_headers(self, include_image: bool = False) -> list[str]:
        headers = ["파일 제목"] + [f"{name}(%)" for name in self._class_names()]
        if include_image:
            headers.append("분석 결과 이미지")
        return headers

    @staticmethod
    def _row_value(row: dict[str, object], position: int) -> str:
        key = "파일 제목" if position == 0 else f"__percent_{position}"
        return str(row.get(key, ""))

    def _current_result_row(self) -> dict[str, object]:
        if not self.results or self.image_data is None:
            raise ValueError("먼저 분석을 실행해주세요.")

        source_name = self.image_path.name if self.image_path is not None else ""
        row: dict[str, object] = {"파일 제목": source_name}
        if self.segmented_rgb8 is not None:
            row["__segmented_rgb8"] = self.segmented_rgb8.copy()
        if self.image_data is not None and self.image_data.source_dpi is not None:
            row["__source_dpi"] = self.image_data.source_dpi
        for index, result in enumerate(self.results, start=1):
            row[f"__percent_{index}"] = f"{result.percent:.2f}"
        return row

    def _batch_headers(self) -> list[str]:
        return self._area_percent_headers()

    def _area_percent_summary_rows(self, rows: list[dict[str, object]]) -> list[list[str]]:
        """누적된 면적비(%) 자체의 평균/표준편차 행을 만든다.

        표준편차는 이미지가 2개 이상이면 표본 표준편차(ddof=1),
        1개이면 0으로 저장한다.
        """
        headers = self._area_percent_headers()[1:]
        mean_row = ["Mean"]
        std_row = ["Std"]

        for index in range(1, len(headers) + 1):
            values: list[float] = []
            for row in rows:
                raw = self._row_value(row, index).strip()
                if raw == "":
                    continue
                try:
                    values.append(float(raw))
                except ValueError:
                    continue

            if values:
                array = np.asarray(values, dtype=np.float64)
                mean_value = float(np.mean(array))
                std_value = float(np.std(array, ddof=1)) if array.size >= 2 else 0.0
                mean_row.append(f"{mean_value:.2f}")
                std_row.append(f"{std_value:.2f}")
            else:
                mean_row.append("")
                std_row.append("")

        return [mean_row, std_row]

    def _coerce_excel_number(self, value: object) -> object:
        """면적비 문자열은 Excel 숫자로 저장하고, 그 외 값은 그대로 둔다."""
        if isinstance(value, (int, float)) and np.isfinite(float(value)):
            return float(value)
        text = str(value).strip()
        if text == "":
            return ""
        try:
            return float(text)
        except ValueError:
            return text

    def _write_area_percent_xlsx(self, path: Path, rows: list[dict[str, object]], attach_images: bool = False) -> None:
        try:
            from openpyxl import Workbook
            from openpyxl.drawing.image import Image as XLImage
            from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
            from openpyxl.utils import get_column_letter
        except Exception as exc:
            raise RuntimeError(
                "XLSX 저장 구성 요소를 불러올 수 없습니다. 통합프로그램 설치 파일을 확인하세요."
            ) from exc

        headers = self._area_percent_headers(include_image=attach_images)
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "분석 결과"

        header_fill = PatternFill("solid", fgColor="D9EAF7")
        summary_fill = PatternFill("solid", fgColor="FCE4D6")
        thin_side = Side(style="thin", color="D9D9D9")
        border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
        center = Alignment(horizontal="center", vertical="center")
        right = Alignment(horizontal="right", vertical="center")
        left = Alignment(horizontal="left", vertical="center")

        for column_index, header in enumerate(headers, start=1):
            cell = sheet.cell(row=1, column=column_index, value=header)
            cell.data_type = "s"
            cell.font = Font(bold=True)
            cell.fill = header_fill
            cell.alignment = center
            cell.border = border

        # 데이터 행
        for row_index, row in enumerate(rows, start=2):
            for column_index, header in enumerate(headers, start=1):
                if header == "분석 결과 이미지":
                    value = "첨부됨" if attach_images and isinstance(row.get("__segmented_rgb8"), np.ndarray) else ""
                else:
                    value = self._coerce_excel_number(self._row_value(row, column_index - 1))
                cell = sheet.cell(row=row_index, column=column_index, value=value)
                if isinstance(value, str):
                    cell.data_type = "s"
                cell.border = border
                if isinstance(value, float):
                    cell.number_format = "0.00"
                    cell.alignment = right
                else:
                    cell.alignment = left if column_index == 1 else center

        # Mean / Std 요약 행
        summary_start = len(rows) + 3
        summary_rows = self._area_percent_summary_rows(rows)
        for offset, summary_row in enumerate(summary_rows):
            row_index = summary_start + offset
            for column_index, value in enumerate(summary_row, start=1):
                cell = sheet.cell(row=row_index, column=column_index, value=self._coerce_excel_number(value))
                cell.border = border
                cell.fill = summary_fill
                cell.font = Font(bold=(column_index == 1))
                if isinstance(cell.value, float):
                    cell.number_format = "0.00"
                    cell.alignment = right
                else:
                    cell.alignment = left if column_index == 1 else center
            if attach_images:
                image_column = len(headers)
                cell = sheet.cell(row=row_index, column=image_column, value="")
                cell.border = border
                cell.fill = summary_fill

        # 시트 보기와 기본 레이아웃
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(1, len(rows) + 1)}"
        sheet.column_dimensions["A"].width = 28
        for column_index in range(2, len(headers) + 1):
            header = headers[column_index - 1]
            column_letter = get_column_letter(column_index)
            if header == "분석 결과 이미지":
                sheet.column_dimensions[column_letter].width = 26
            else:
                sheet.column_dimensions[column_letter].width = max(12, min(20, len(header) + 4))

        # 분석 결과 이미지 실제 삽입
        if attach_images:
            image_column_index = headers.index("분석 결과 이미지") + 1
            image_column_letter = get_column_letter(image_column_index)
            import tempfile
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                for row_index, row in enumerate(rows, start=2):
                    array = row.get("__segmented_rgb8")
                    if not isinstance(array, np.ndarray):
                        continue
                    image = Image.fromarray(array.astype(np.uint8), mode="RGB")
                    image.thumbnail((180, 120), Image.Resampling.LANCZOS)
                    image_file = temp_path / f"analysis_{row_index:03d}.png"
                    image.save(image_file)

                    xl_image = XLImage(str(image_file))
                    xl_image.anchor = f"{image_column_letter}{row_index}"
                    sheet.add_image(xl_image)
                    sheet.row_dimensions[row_index].height = 96

                workbook.save(path)
        else:
            workbook.save(path)

    def add_current_result_to_batch(self) -> None:
        try:
            row = self._current_result_row()
        except Exception as exc:
            messagebox.showwarning("안내", str(exc))
            return

        self.batch_results.append(row)
        self.refresh_batch_tree()
        if hasattr(self, "results_notebook"):
            try:
                self.results_notebook.select(1)
            except tk.TclError:
                pass
        source_name = row.get("파일 제목", "")
        self.status_var.set(
            f"누적 저장: {source_name} / 현재 누적 {len(self.batch_results)}개"
        )

    def clear_batch_results(self) -> None:
        if not self.batch_results:
            self.status_var.set("누적된 결과가 없습니다.")
            return

        if not messagebox.askyesno(
            "누적 결과 초기화",
            f"누적된 결과 {len(self.batch_results)}개를 모두 지울까요?",
        ):
            return

        self.batch_results.clear()
        self.refresh_batch_tree()
        self.status_var.set("누적 결과를 초기화했습니다.")

    def save_batch_xlsx(self) -> None:
        if not self.batch_results:
            messagebox.showwarning("안내", "누적된 결과가 없습니다. 먼저 '현재 결과 누적'을 눌러주세요.")
            return

        default_path = self._default_output_path("area_results_batch", "xlsx")
        filename = filedialog.asksaveasfilename(
            title="누적 분석 결과 XLSX 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".xlsx",
            filetypes=[("Excel 통합 문서", "*.xlsx")],
        )
        if not filename:
            return

        try:
            self._write_area_percent_xlsx(Path(filename), self.batch_results, attach_images=bool(self.attach_analysis_images_var.get()))

            self.status_var.set(
                f"누적 XLSX 저장: {filename} / {len(self.batch_results)}개 결과 / 면적비 Mean·Std 포함" + (" / 분석 결과 이미지 삽입" if self.attach_analysis_images_var.get() else "")
            )
        except Exception as exc:
            messagebox.showerror("누적 XLSX 저장 오류", str(exc))

    def save_xlsx(self) -> None:
        if not self.results or self.image_data is None:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        default_path = self._default_output_path("area_result", "xlsx")
        filename = filedialog.asksaveasfilename(
            title="분석 결과 XLSX 저장",
            initialdir=str(default_path.parent),
            initialfile=default_path.name,
            defaultextension=".xlsx",
            filetypes=[("Excel 통합 문서", "*.xlsx")],
        )
        if not filename:
            return

        try:
            row_dict = self._current_result_row()
            self._write_area_percent_xlsx(Path(filename), [row_dict], attach_images=bool(self.attach_analysis_images_var.get()))

            self.status_var.set(f"XLSX 저장: {filename} / 면적비 Mean·Std 포함" + (" / 분석 결과 이미지 삽입" if self.attach_analysis_images_var.get() else ""))
        except Exception as exc:
            messagebox.showerror("XLSX 저장 오류", str(exc))

    def copy_results(self) -> None:
        if not self.results:
            messagebox.showwarning("안내", "먼저 분석을 실행해주세요.")
            return

        lines = [
            "구분\t픽셀 수\t면적비(%)\t분류 기준"
        ]
        for result in self.results:
            lines.append(
                f"{result.name}\t{result.pixels}\t"
                f"{result.percent:.2f}\t"
                f"{result.rule}"
            )

        self.root.clipboard_clear()
        self.root.clipboard_append("\n".join(lines))
        self.status_var.set("결과를 클립보드에 복사했습니다.")


def main() -> None:
    if TkinterDnD is not None:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    ColorAreaAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
