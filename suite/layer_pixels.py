"""Decode one printable layer under the same pixel and memory rules."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
import os
import threading

from PIL import Image, ImageChops, ImageMath, ImageOps

from layer_formats import MAX_LAYER_PIXELS


MAX_LAYER_BYTES = 256 * 1024**2
LAYER_MEMORY_LIMIT = 512 * 1024**2
_FORMATS = ('PNG', 'BMP', 'JPEG', 'TIFF', 'WEBP')
_UINT16 = {'I;16', 'I;16L', 'I;16B', 'I;16N'}
_memory_available = threading.Condition()
_memory_in_use = 0


def validate_size(size):
    width, height = size
    if min(width, height) < 1 or width * height > MAX_LAYER_PIXELS:
        raise ValueError(f'레이어 픽셀 수가 허용 범위를 벗어났습니다. {width:,} × {height:,} px')


@contextmanager
def open_layer(source):
    """Check the encoded size and image header before requesting raster data."""
    with ExitStack() as cleanup:
        stream = (cleanup.enter_context(open(source, 'rb'))
                  if isinstance(source, (str, bytes, os.PathLike)) else source)
        position = stream.tell()
        size = stream.seek(0, os.SEEK_END)
        stream.seek(position)
        if size > MAX_LAYER_BYTES:
            raise ValueError('개별 이미지가 256 MiB를 초과했습니다.')
        try:
            image = cleanup.enter_context(Image.open(stream, formats=_FORMATS))
        except Image.DecompressionBombError as exc:
            raise ValueError('레이어 픽셀 수가 허용 범위를 벗어났습니다.') from exc
        validate_size(image.size)
        if getattr(image, 'is_animated', False):
            raise ValueError('여러 페이지 이미지는 층별 단일 이미지로 분리해서 넣으세요.')
        image._bjt_encoded_size = size
        yield image


def image_dpi(image):
    """Read a complete positive X/Y DPI pair, when present in the image."""
    if image.format == 'TIFF' and not all(tag in image.tag_v2 for tag in (282, 283)):
        return None  # Pillow reports a default 1×1 dpi even if the tags are absent.
    try:
        x, y = map(float, image.info['dpi'])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if min(x, y) > 0 and all(map(math.isfinite, (x, y))):
        return x, y
    return None


def same_dpi(left, right):
    # PNG and BMP store integer pixels per meter. Permit only their storage rounding.
    return all(abs(x - y) <= .026 for x, y in zip(left, right))


def _alpha(image):
    palette = getattr(image, 'palette', None)
    return ('A' in image.getbands() or 'a' in image.getbands() or
            'transparency' in image.info or getattr(palette, 'mode', None) == 'RGBA')


def _raw_mode(image):
    if image.format != 'PNG' or not image.tile:
        return ''
    args = image.tile[0][3]
    return args if isinstance(args, str) else args[0]


def _sample_depth(image):
    raw_mode = _raw_mode(image)
    if image.mode in _UINT16 or (image.mode == 'I' and raw_mode == 'I;16B'):
        return 16
    bits = getattr(image, 'tag_v2', {}).get(258, (8,))
    if isinstance(bits, int):
        bits = (bits,)
    if image.mode in ('I', 'F') or '16' in raw_mode or max(bits, default=8) > 8:
        raise ValueError('8비트 이미지 또는 부호 없는 16비트 회색조 레이어를 사용하세요.')
    return 8


def grayscale(image, background=0):
    """Return 8-bit luminance with alpha over the selected background.

    Unsigned 16-bit grayscale uses the entire 0..65535 range. One-bit
    samples retain their black/white endpoints. Hidden colors are discarded.
    """
    validate_size(image.size)
    depth = _sample_depth(image)
    alpha = None
    if depth == 16:
        integers = image.convert('I')
        gray = integers.point(lambda value: value / 257 + .5).convert('L')
        if 'transparency' in image.info:
            key = image.info['transparency']
            alpha = ImageMath.lambda_eval(lambda p: (p['values'] != key) * 255,
                                          values=integers).convert('L')
        del integers
    elif _alpha(image):
        channels = image if image.mode in ('RGBA', 'LA') else image.convert('RGBA')
        alpha = channels.getchannel('A')
        gray = channels.getchannel('L') if channels.mode == 'LA' else channels.convert('L')
        del channels
    else:
        gray = image.convert('L')

    if alpha is not None:
        if background == 0:
            gray = ImageChops.multiply(gray, alpha)
        elif background == 255:
            gray = ImageOps.invert(ImageChops.multiply(ImageOps.invert(gray), alpha))
        else:
            base = Image.new('L', image.size, background)
            base.paste(gray, mask=alpha)
            gray = base
    gray.info.pop('transparency', None)
    dpi = image_dpi(image)
    if dpi is not None:
        gray.info['dpi'] = dpi
    return gray


def estimate_decode(image):
    """Include the decoder, source raster, and grayscale/alpha temporaries."""
    depth = _sample_depth(image)
    if depth == 16:
        buffers = 18 if 'transparency' in image.info else 11
    elif _alpha(image):
        buffers = 10
    else:
        buffers = 3 if image.mode in ('1', 'L') else 6
    encoded = getattr(image, '_bjt_encoded_size', 0) if image.format in ('TIFF', 'WEBP') else 0
    return buffers * image.width * image.height + encoded + 4 * 1024**2


@dataclass(frozen=True)
class LayerInfo:
    size: tuple[int, int]
    mode: str
    format: str
    dpi: tuple[float, float] | None
    decode_bytes: int


def _info(image):
    return LayerInfo(image.size, image.mode, image.format, image_dpi(image), estimate_decode(image))


def layer_info(source):
    with open_layer(source) as image:
        return _info(image)


def load_gray(source, background=0, *, expected=None):
    with open_layer(source) as image:
        observed = _info(image)
        if expected is not None and observed != expected:
            raise RuntimeError(f'레이어 이미지 크기 또는 형식이 바뀌었습니다. {source}')
        return grayscale(image, background)


@contextmanager
def layer_memory(estimate, check_cancelled=None):
    """Share raster memory across workers. A large single frame runs alone."""
    global _memory_in_use
    reservation = min(LAYER_MEMORY_LIMIT, max(1, estimate))
    with _memory_available:
        while _memory_in_use + reservation > LAYER_MEMORY_LIMIT:
            if check_cancelled is not None:
                check_cancelled()
            _memory_available.wait(timeout=.1)
        if check_cancelled is not None:
            check_cancelled()
        _memory_in_use += reservation
    try:
        yield
    finally:
        with _memory_available:
            _memory_in_use -= reservation
            _memory_available.notify_all()
