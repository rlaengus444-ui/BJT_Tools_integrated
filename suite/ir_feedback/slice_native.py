"""Optional lossless IR decoder. Decline unsupported encodings to Pillow."""
import ctypes as C
from functools import lru_cache
import struct
import zlib

from . import rust_parser

# Bound inflated data separately from the existing input and pixel limits.
MAX_RAW = 96 * 1024 * 1024


@lru_cache(maxsize=1)
def backend():
    parser = rust_parser.backend()
    if parser is None:
        return None
    try:
        lib = parser._library
        version = lib.bjt_slice_abi_version
        version.argtypes, version.restype = [], C.c_uint32
        if version() != 1:
            return None
        fn = lib.bjt_slice_measure
        fn.argtypes = [C.c_char_p, C.c_size_t, C.POINTER(C.c_uint32), C.c_size_t,
                       C.c_uint32, C.c_uint32, C.c_uint32, C.c_uint8, C.c_uint8,
                       C.c_uint8, C.POINTER(C.c_uint64)]
        fn.restype = C.c_int32
        return fn
    except (AttributeError, OSError, C.ArgumentError):
        return None


def _png(data, image):
    # Pillow has parsed the header and applied pixel / format / frame guards.
    # Leave interlace, transparent keys, palettes and metadata to its decoder.
    if len(data) < 57 or data[8:16] != b'\0\0\0\rIHDR' or data[26:29] != b'\0\0\0':
        return None
    width, height, depth, kind = struct.unpack_from('>IIBB', data, 16)
    mode = {(8, 0): 1, (8, 4): 2, (8, 2): 3, (8, 6): 4, (1, 0): 5}.get((depth, kind))
    if not mode or image.size != (width, height):
        return None
    expected = height * (1 + ((width + 7) // 8 if mode == 5 else width * mode))
    if expected > MAX_RAW:
        return None
    parts = []
    view = memoryview(data)
    pos = 33
    while pos + 12 <= len(data):
        size, name = struct.unpack_from('>I4s', data, pos)
        end = pos + size + 12
        if end > len(data):
            return None
        if name == b'IEND':
            if size or end != len(data) or not parts:
                return None
            break
        if name == b'IDAT':
            if len(parts) >= 4096:
                return None
            parts.append(view[pos + 8:end - 4])
        elif parts or name not in (b'pHYs', b'gAMA', b'sRGB', b'cHRM'):
            return None
        if zlib.crc32(view[pos + 4:end - 4]) != struct.unpack_from('>I', data, end - 4)[0]:
            return None
        pos = end
    else:
        return None
    decoder = zlib.decompressobj()
    raw = decoder.decompress(parts[0] if len(parts) == 1 else b''.join(parts), expected + 1)
    if len(raw) != expected or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        return None
    return raw, mode, False


def _bmp(data, image):
    if len(image.tile) != 1 or not data.startswith(b'BM') or len(data) < 54:
        return None
    codec, box, offset, args = image.tile[0]
    if (codec != 'raw' or box != (0, 0, *image.size) or offset < 54
            or data[14:18] != b'\x28\0\0\0' or data[30:34] != bytes(4)):
        return None
    raw, stride, direction = args
    mode = {('L', 'L'): 11, ('RGB', 'BGR'): 13, ('RGB', 'BGRX'): 14,
            ('1', '1'): 15}.get((image.mode, raw))
    if not mode or direction not in (1, -1):
        return None
    row = (image.width + 7) // 8 if mode == 15 else image.width * (mode - 10)
    size = stride * image.height
    if stride != (row + 3) // 4 * 4 or size > MAX_RAW or offset + size > len(data):
        return None
    return data[offset:offset + size], mode, direction == -1


def measure(data, image, config, geometry):
    fn = backend()
    spans = getattr(geometry[2], '_ir_spans', None)
    if fn is None or spans is None or 'transparency' in image.info:
        return None
    try:
        if image.format == 'PNG':
            item = _png(data, image)
        elif image.format == 'BMP':
            item = _bmp(data, image)
        else:
            return None
        if item is None:
            return None
        raw, mode, flip = item
        result = (C.c_uint64 * 4)()
        if fn(raw, len(raw), spans, len(spans), image.width, image.height, mode, flip,
              not config.white_ink, config.threshold, result) != 0:
            return None
        whole, hits, intensity, count = result
        area = image.width * image.height
        if count != geometry[3] or hits > count or not hits <= whole <= area or intensity > 255 * count:
            return None
        return (100. * hits / count, 100. * intensity / (255. * count),
                100. * whole / area, count, image.width, image.height)
    except (OSError, C.ArgumentError, ValueError, TypeError, OverflowError, zlib.error, struct.error):
        return None
