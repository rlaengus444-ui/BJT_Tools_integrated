from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from semkit.images import (
    AnalysisResult,
    ImageData,
    normalize_roi_rect,
    raw_to_gray_native,
)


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

    # A middle pixel cannot count itself. Seven bright neighbors are necessarily valid.
    bright_neighbors = cv2.boxFilter(
        (labels == 3).astype(np.uint8),
        cv2.CV_16S,
        (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    to_bright = middle_mask & (bright_neighbors >= 7)
    if not np.any(to_bright):
        return labels.copy()

    corrected = labels.copy()
    corrected[to_bright] = 3
    return corrected


def apply_gray_mask_to_labels(labels: np.ndarray, radius: int = 3, *, pairs=False) -> np.ndarray:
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
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel_bool = x * x + y * y <= radius * radius
    kernel_bool[radius, radius] = False
    expected_neighbors = int(kernel_bool.sum())
    if expected_neighbors <= 0:
        return labels.copy()

    kernel = kernel_bool.astype(np.uint8)
    if pairs:
        # An opt-in, conservative size test. Never touch dark neighbours or the ROI boundary.
        _, ids, stats, _ = cv2.connectedComponentsWithStats(bright_mask.astype(np.uint8), connectivity=8)
        small = stats[:, cv2.CC_STAT_AREA] <= 2
        small[0] = False
        blocked = cv2.dilate(
            (labels < 2).astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1
        )
        small[np.unique(ids[bright_mask & (blocked != 0)])] = False
        if radius >= 2:
            # All members of a 1–2 pixel component lie inside the disk. Any
            # additional bright neighbour protects the entire component.
            counts = cv2.filter2D(
                bright_mask.astype(np.uint8), cv2.CV_16S, kernel, borderType=cv2.BORDER_CONSTANT
            )
            pixels = bright_mask & small[ids]
            owners = ids[pixels]
            small[owners[counts[pixels] >= stats[owners, cv2.CC_STAT_AREA]]] = False
        result = labels.copy()
        result[small[ids]] = 2
        return result
    middle_mask = labels == 2

    middle_neighbors = cv2.filter2D(
        middle_mask.astype(np.uint8),
        cv2.CV_16S,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
    )
    # Every required neighbor must be middle, so no separate validity sum is needed.
    to_middle = bright_mask & (middle_neighbors == expected_neighbors)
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
    *,
    gray_pairs=False,
    check=None,
    render=True,
    intensity_stats=True,
) -> tuple[np.ndarray | None, np.ndarray, list[AnalysisResult]]:
    if not (0 <= dark_threshold < bright_threshold <= image_data.max_value):
        raise ValueError(
            f"임계값은 0 ≤ 어두운 경계 < 밝은 경계 ≤ {image_data.max_value} 조건이어야 합니다."
        )

    if check:
        check()
    full = raw_to_gray_native(image_data)
    rect = normalize_roi_rect(roi_rect, image_data.width, image_data.height)
    if roi_rect is not None and rect is None:
        raise ValueError("분석 영역에 유효한 픽셀이 없습니다.")
    left, top, right, bottom = rect or (0, 0, image_data.width, image_data.height)
    region = np.s_[top:bottom, left:right]
    gray = full[region]
    roi_pixels = gray.size

    dark_mask = gray < dark_threshold

    if min_dark_area > 1:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            dark_mask.astype(np.uint8),
            connectivity=8,
        )
        keep = stats[:, cv2.CC_STAT_AREA] >= min_dark_area
        keep[0] = False
        dark_mask = keep[labels]

    bright_mask = gray >= bright_threshold
    middle_mask = ~(dark_mask | bright_mask)

    label_mask = np.zeros(gray.shape, dtype=np.uint16)
    label_mask[dark_mask] = 1
    label_mask[middle_mask] = 2
    label_mask[bright_mask] = 3

    if use_white_mask:
        label_mask = apply_white_mask_to_labels(label_mask)

    if use_gray_mask:
        label_mask = apply_gray_mask_to_labels(label_mask, radius=gray_mask_radius, pairs=gray_pairs)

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

    if check:
        check()
    if not render:
        segmented = painted = None
    elif rect is None:
        segmented = np.empty((*gray.shape, 3), dtype=np.uint8)
        painted = segmented
    else:
        # Exact legacy dimming, with a byte lookup table instead of several full float frames.
        segmented = dim_background(image_data.preview_rgb8)
        painted = segmented[region]

    total = roi_pixels
    results: list[AnalysisResult] = []

    area_rule = (
        "전체 이미지"
        if roi_rect is None
        else f"ROI {normalize_roi_rect(roi_rect, image_data.width, image_data.height)}"
    )
    white_mask_rule = " / white mask" if use_white_mask else ""
    gray_mask_rule = (
        f" / 회색 마스크 r={int(gray_mask_radius)} · {'2픽셀까지' if gray_pairs else '1픽셀'}"
        if use_gray_mask
        else ""
    )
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
        if check:
            check()
        if painted is not None:
            painted[mask] = color
        count = int(np.count_nonzero(mask))
        if intensity_stats and count > 0:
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

    if rect is not None:
        labels = np.zeros(full.shape, dtype=np.uint16)
        labels[region] = label_mask
        label_mask = labels
    return segmented, label_mask, results


_DIM = (np.arange(256, dtype=np.float32) * 0.35 + 35).astype(np.uint8)


def indexed_attachment(gray, rect, labels, results):
    """Lossless palette for processed 8-bit batches, including the dimmed exterior.

    Background levels are 35..124, leaving indices 1..3 for the measured
    classes. No quantizer, resizing or change to the uint16 label mask.
    """
    x, y, right, bottom = rect
    if gray.dtype != np.uint8 or gray.ndim != 2 or labels.shape != (bottom - y, right - x):
        raise ValueError("첨부 사진과 측정 영역의 크기 또는 밝기 형식이 맞지 않습니다.")
    if labels.shape == gray.shape:
        indices = labels.astype(np.uint8)
    else:
        indices = cv2.LUT(gray, _DIM)
        indices[y:bottom, x:right] = labels
    palette = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    palette[1:4] = [r.display_color for r in results]
    image = Image.fromarray(indices)
    image.putpalette(palette.tobytes())
    return image


def dim_background(background):
    dimmed = cv2.LUT(background, _DIM)
    return cv2.cvtColor(dimmed, cv2.COLOR_GRAY2RGB) if background.ndim == 2 else dimmed
