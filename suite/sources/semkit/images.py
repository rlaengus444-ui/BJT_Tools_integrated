from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass
class ImageData:
    array: np.ndarray
    bit_depth: int
    channels: int
    max_value: int
    preview_rgb8: np.ndarray
    source_description: str
    source_dpi: tuple[float, float] | None = None

    @cached_property
    def gray_native(self):
        # Frames are immutable after decoding. A new preprocessing result owns a new frame.
        return self.array if self.channels == 1 else cv2.cvtColor(self.array, cv2.COLOR_RGB2GRAY)

    @property
    def height(self) -> int:
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        return int(self.array.shape[1])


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

        if not np.isfinite(x_dpi) or not np.isfinite(y_dpi) or x_dpi <= 0 or y_dpi <= 0:
            return None

        return (x_dpi, y_dpi)
    except (TypeError, ValueError, OverflowError):
        return None


def format_dpi(dpi: tuple[float, float] | None) -> str:
    if dpi is None:
        return "DPI 메타데이터 없음"
    return f"{dpi[0]:.2f}×{dpi[1]:.2f} DPI"


def _tiff_range(tags, observed):
    # The container depth is unchanged. Use a consistent declared maximum first.
    def uniform(tag):
        value = tags.get(tag)
        if isinstance(value, tuple):
            value = value[0] if value and len(set(value)) == 1 else None
        return value

    bits = uniform(258)
    for limit in (uniform(281), uniform(341), (1 << bits) - 1 if bits in (12, 14) else None):
        if limit in (4095, 16383, 65535) and observed <= limit:
            return int(limit), "TIFF 명시"
    # A narrow range is not evidence of the detector bit depth.
    for limit in (4095, 16383):
        if 0 < observed <= limit:
            return limit, "추정"
    return 65535, "저장 범위"


TIFF_LIMITS = {"자동": None, "12비트 · 4095": 4095, "14비트 · 16383": 16383, "16비트 · 65535": 65535}


def load_image_preserve_depth(path: Path, *, tiff_limit=None) -> ImageData:
    """
    8/16-bit PNG, TIFF 등을 원본 비트 깊이로 읽는다.
    GIF는 첫 번째 프레임을 8-bit RGB로 읽는다.
    """
    if path.stat().st_size == 0:
        raise ValueError("빈 이미지 파일입니다. 파일 크기와 복사 상태를 확인하세요.")
    suffix = path.suffix.lower()

    source_dpi = None
    tiff_tags = None
    try:
        metadata_image = Image.open(path)
    except (OSError, ValueError, SyntaxError) as exc:
        if suffix in (".tif", ".tiff"):
            raise ValueError("TIFF 페이지와 비트 정보를 확인할 수 없습니다.") from exc
    else:
        with metadata_image:
            source_dpi = normalize_dpi(metadata_image.info.get("dpi"))
            if metadata_image.format == "TIFF":
                if metadata_image.n_frames != 1:
                    raise ValueError("다중 페이지 TIFF입니다. 측정할 BED 페이지를 별도 파일로 저장하세요.")
                tiff_tags = {tag: metadata_image.tag_v2.get(tag) for tag in (258, 281, 341)}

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
    try:
        decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError("이미지를 읽지 못했습니다. 손상 여부와 형식을 확인하세요.") from exc

    if decoded is None:
        raise ValueError("이미지를 읽지 못했습니다. 지원 형식인지 확인하세요.")

    native_u16 = decoded.dtype == np.uint16
    if decoded.dtype == np.uint8:
        bit_depth = 8
        max_value = 255
    elif decoded.dtype == np.uint16:
        bit_depth = 16
        max_value = 65535
    else:
        # 예외적 형식은 실제 최소/최대값을 보존해 uint16로 정규화한다.
        arr = decoded.astype(np.float64)
        # Mapping a non-finite pixel to black would inflate the dark phase fraction.
        if not np.isfinite(arr).all():
            raise ValueError("유효하지 않은 밝기값(NaN 또는 무한대)이 있습니다. 원본을 확인하세요.")
        low = float(arr.min())
        high = float(arr.max())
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

    if native_u16 and tiff_tags is not None:
        observed = int(array.max())
        max_value, reason = _tiff_range(tiff_tags, observed)
        if tiff_limit is not None:
            if tiff_limit not in TIFF_LIMITS.values() or observed > tiff_limit:
                raise ValueError(f"영상 최댓값 {observed}이 지정 상한 {tiff_limit} 범위에 맞지 않습니다.")
            if reason == "TIFF 명시" and tiff_limit != max_value:
                raise ValueError(f"TIFF 명시 상한 {max_value}과 지정 상한 {tiff_limit}이 다릅니다.")
            max_value, reason = int(tiff_limit), "직접 지정"
        description += f" · 분석 상한 {max_value} ({reason})"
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
    if max_value == 255 and array.dtype == np.uint8:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2RGB) if array.ndim == 2 else array.copy()
    if array.ndim == 2:
        gray8 = percentile_scale_to_uint8(array, max_value)
        return np.repeat(gray8[:, :, None], 3, axis=2)

    channels = [percentile_scale_to_uint8(array[:, :, index], max_value) for index in range(3)]
    return np.stack(channels, axis=2)


def raw_to_gray_native(image_data: ImageData) -> np.ndarray:
    return image_data.gray_native


def _geometry_gray(frame):
    gray = raw_to_gray_native(frame)
    if frame.bit_depth == 16 and frame.max_value != 65535:
        return cv2.convertScaleAbs(gray, alpha=255 / frame.max_value)
    return gray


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


def sem_footer_top(gray):
    """Return a proposed exclusive bottom for a black SEM caption with white annotations."""
    h, w = gray.shape
    if h < 128 or w < 192:
        return None
    scale = 257 if gray.dtype == np.uint16 else 1
    start = h - h // 5
    band = gray[start:]
    dark = (band <= 22 * scale).mean(axis=1)
    # Find the last transition into a full-width dark strip. Allow rows containing type.
    for i in np.flatnonzero(dark >= 0.95):
        y = start + int(i)
        if h - y < max(10, h // 50):
            break
        if np.mean(gray[y - 5 : y] <= 22 * scale) > 0.35:
            continue
        if dark[i:].mean() < 0.72 or np.mean(dark[i:] >= 0.65) < 0.8:
            continue
        text = band[i:] >= 165 * scale
        if (
            text.mean() >= 0.006
            and text[:, : w // 2].mean() > 0.002
            and text[:, w // 2 :].mean() > 0.002
            and np.count_nonzero(text.any(axis=1)) >= 4
        ):
            return y
    return None


def _effective_roi(frame, rect, exclude):
    """Clip a valid user rectangle to the detected specimen. None means full frame."""
    if rect is not None:
        x, y, r, b = rect
        if not (0 <= x < r <= frame.width and 0 <= y < b <= frame.height):
            raise ValueError(f"영역 범위 초과 · {frame.width}×{frame.height}px")
    if not exclude:
        return rect
    top = _material_footer(_geometry_gray(frame))
    if top is None:
        return rect
    x, y, r, b = rect or (0, 0, frame.width, frame.height)
    if y >= top:
        raise ValueError("정보 띠 제외 후 남은 영역이 없습니다. 위쪽을 지정하세요.")
    return x, y, r, min(top, b)


def _exterior_depth(m, dev, level, texture, scale, block):
    """Measure inward from one edge, in blocks of paired mean and texture."""
    n = len(m)
    # At low exposure, even the section itself may look nearly black.
    # Only accept a broad, consistently smoother band on the outer edge.
    if level < 0.14 * 255 * scale:
        rim = (m[:2] < 0.42 * level) & (dev[:2] < 0.55 * texture)
        if rim[0].mean() < 0.84 or np.median(m[0]) > 0.32 * level:
            return 0
        starts = rim.all(axis=0)
        if starts.mean() < 0.66:
            return 0
        base = float(np.median(m[0]))
        noise = float(np.median(dev[0]))
        border = (m < base + 0.12 * level) & (dev < noise + 0.18 * texture)
        solid = ~border
        stops = solid[:-1] & solid[1:]
    else:
        low = m < 0.58 * level
        starts = low[:2].all(axis=0)
        if starts.mean() < 0.57 or np.median(m[:2]) > 0.49 * level:
            return 0
        border = low | ((m < 0.63 * level) & (dev > 0.7 * texture))
        solid = ~border
        stops = solid[:-2] & solid[1:-1] & solid[2:]
    depths = np.where(stops.any(0), stops.argmax(0), n)
    # A second adjoining exterior can run the whole length of a strip.
    d = depths[starts & (depths < n)]
    if len(d) < 0.50 * len(starts):
        return 0
    if np.median(d) < 2 or np.median(d) > 0.36 * n:
        return 0
    edge = int(np.ceil(np.percentile(d, 95)))
    # In nearly uniform surrounds a dark grain after the true border
    # can extend a run by tens of pixels. Bound the cut only when a
    # broad step back to textured material is visible independently.
    if level >= 0.14 * 255 * scale and np.percentile(m[0], 90) < 0.22 * level:
        base = float(np.median(m[0]))
        noise = float(np.median(dev[0]))
        changed = (m > base + max(scale, 0.10 * level)) | (dev > noise + 0.24 * texture)
        up = changed[:-1] & changed[1:]
        first = np.where(up.any(0), up.argmax(0), n)
        support = starts & (first < n - 3)
        cols = np.flatnonzero(support)
        if len(cols) > 0.85 * len(starts):
            rise = first[cols]
            strong = m[rise + 1, cols] > 0.58 * level
            early = int(np.ceil(np.percentile(rise, 98))) + 2
            if strong.mean() > 2.0 / 3.0 and early + 2 < edge:
                edge = early
    if edge > 0.4 * n:
        return 0
    return (edge + 4) * block


def _material_rect(gray):
    """Detect a broad, edge-connected band. Return a half-open interior rectangle or None."""
    h, w = gray.shape
    if min(h, w) < 256:
        return None
    # Do not rescale intensities by extrema. Use statistics from the central field.
    im = cv2.GaussianBlur(gray.astype(np.float32), (9, 9), 1.6)
    block = max(6, round(min(h, w) / 120))

    def metrics(view):
        rows, cols = view.shape
        across = block * 2
        y = rows // block
        x = cols // across
        st = (cols - x * across) // 2
        z = np.ascontiguousarray(view[: y * block, st : st + x * across])
        m = cv2.resize(z, (x, y), interpolation=cv2.INTER_AREA)
        dev = np.sqrt(np.maximum(0, cv2.resize(z * z, (x, y), interpolation=cv2.INTER_AREA) - m * m))
        return m, dev

    def pair(profile, skip_start=0, skip_end=0):
        m, dev = profile
        n, k = m.shape
        ref = np.s_[n // 3 : 2 * n // 3, k // 5 : 4 * k // 5]
        level = float(np.median(m[ref]))
        texture = float(np.median(dev[ref]))
        scale = 257 if gray.dtype == np.uint16 else 1
        if level < 6 * scale or texture < 0.012 * level:
            return 0, 0

        if skip_start or skip_end:
            first = skip_start // (2 * block)
            last = k - skip_end // (2 * block)
            if last - first < 4:
                return 0, 0
            m, dev = m[:, first:last], dev[:, first:last]

        return (
            _exterior_depth(m, dev, level, texture, scale, block),
            _exterior_depth(m[::-1], dev[::-1], level, texture, scale, block),
        )

    vertical, horizontal = metrics(im), metrics(im.T)
    top, bottom = pair(vertical)
    left, right = pair(horizontal)
    if (top or bottom) and (left or right):
        # First discard strips hidden behind the adjoining exterior. Restore
        # the corners once, using the same two estimates for both directions.
        y0, y1 = pair(vertical, left, right)
        x0, x1 = pair(horizontal, top, bottom)
        top, bottom = pair(vertical, x0, x1)
        left, right = pair(horizontal, y0, y1)
    if not any((left, top, right, bottom)) or (w - left - right) * (h - top - bottom) < 0.52 * w * h:
        return None
    return left, top, w - right, h - bottom


def _material_footer(gray):
    top = sem_footer_top(gray)
    # Standard SEM frame with a black exterior immediately adjoining its caption.
    h, w = gray.shape
    # Preserve the calibrated 5:4 instrument geometry. Permit rounding/padding
    # near this layout only if the nominal 4:3 field ends in a real caption.
    if h < 256:
        return top
    if 4 * w == 5 * h:
        edge = round(h * 15 / 16)
    elif w >= 640 and abs(h - 0.8 * w) <= max(2, round(h * 0.004)):
        edge = round(w * 0.75)
    else:
        return top
    strip = gray[edge:]
    scale = 257 if gray.dtype == np.uint16 else 1
    # A long, blank exterior before the instrument caption belongs to the optional crop.
    if top is not None and (top >= edge or np.any(gray[top:edge] >= 165 * scale)):
        return top
    white = strip >= 165 * scale
    if (
        (strip[: max(1, round(h / 256))] <= 4 * scale).mean() > 0.94
        and (strip <= 18 * scale).mean() > 0.74
        and white[:, : w // 2].mean() > 0.005
        and white[:, w // 2 :].mean() > 0.005
        and white.any(axis=1).sum() >= max(4, round(h / 128))
    ):
        return edge
    return top


def _plan_roi(frame, rect, exclude, crop):
    if not crop:
        return _effective_roi(frame, rect, exclude), "꺼짐"
    _effective_roi(frame, rect, False)  # validate requested coordinates before clipping
    raw = _geometry_gray(frame)
    caption = _material_footer(raw)
    end = caption if caption is not None and exclude else frame.height
    x, y, r, b = rect or (0, 0, frame.width, frame.height)
    if y >= end:
        raise ValueError("정보 띠 제외 후 남은 영역이 없습니다. 위쪽을 지정하세요.")
    limit = (x, y, r, min(b, end))
    full = (0, 0, frame.width, frame.height)
    inside = _material_rect(raw[:caption])
    if inside is None:
        return (None if rect is None and limit == full else limit), "외곽 미검출"
    l, t, right, bottom = inside
    if bottom == caption and not exclude:
        bottom = frame.height
    result = (max(x, l), max(y, t), min(r, right), min(limit[3], bottom))
    x0, y0, x1, y1 = result
    if x0 >= x1 or y0 >= y1:
        raise ValueError("자동 크롭과 겹치는 영역이 없습니다. 범위를 바꾸거나 자동 크롭을 끄세요.")
    if result == limit:
        return result, "지정 영역 유지"
    parts = [
        f"{k} {v}"
        for k, v in zip(("왼쪽", "위", "오른쪽", "아래"), (x0 - x, y0 - y, r - x1, limit[3] - y1))
        if v
    ]
    return result, "자동 크롭 · " + ", ".join(parts) + " px"


def _roi_line(rect, note):
    if rect is None:
        text = "전체 이미지"
    else:
        x, y, r, b = rect
        text = f"x {x}~{r - 1}, y {y}~{b - 1} / {r - x}×{b - y}px"
    return text if note == "꺼짐" else text + " · " + note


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
