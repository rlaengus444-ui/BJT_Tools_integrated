from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

SEM_GRID_SHA256 = "ae6907d55df2f4f321120539f0b75076e1c29bf12ebcc213edfe14c12899706b"


def _load_grid_kernel():
    global _KERNEL_NOTE
    _KERNEL_NOTE = "Windows 전용 가속 모듈"
    if sys.platform != "win32":
        return None
    import ctypes
    import hashlib

    bundled = getattr(sys, "_MEIPASS", None)
    home = Path(bundled) if bundled else Path(__file__).resolve().parent.parent
    path = home / "sem_grid.dll"
    try:
        if not path.is_file():
            _KERNEL_NOTE = "sem_grid.dll 없음"
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != SEM_GRID_SHA256:
            _KERNEL_NOTE = "가속 모듈 무결성 확인 실패"
            return None
        lib = ctypes.CDLL(str(path))
        lib.sem_grid_abi.argtypes = []
        lib.sem_grid_abi.restype = ctypes.c_uint32
        if lib.sem_grid_abi() != 7:
            _KERNEL_NOTE = "가속 모듈 버전 불일치"
            return None
        fn = lib.sem_otsu256
        numbers = np.ctypeslib.ndpointer(dtype=np.float64, shape=(256,), flags=("C_CONTIGUOUS", "ALIGNED"))
        fn.argtypes = [numbers, numbers, ctypes.c_size_t]
        fn.restype = ctypes.c_int32
        fn.owner_library = lib
        _KERNEL_NOTE = ""
        return fn
    except (OSError, AttributeError, TypeError, ValueError):
        _KERNEL_NOTE = "가속 모듈 로드 실패"
        return None


# Load once when the SEM module opens. The optional extension is bundled beside it.
_GRID_KERNEL = _load_grid_kernel()


# Optimized path for the fixed 7x7 / 15x15 8-bit grid only. Other
# strengths, manual modes, and unsupported platforms continue using OpenCV.
NLM_LEVELS = (4, 6, 8, 10, 12)


def _has_avx2():
    if _GRID_KERNEL is None or sys.platform != "win32":
        return False
    import ctypes

    try:
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    except (OSError, AttributeError):
        return False


_AVX2 = _has_avx2()


def _load_nlm():
    if not _AVX2 or cv2.__version__ != "4.13.0":
        return None
    import ctypes

    try:
        fn = _GRID_KERNEL.owner_library.sem_nlm5

        def buf(dtype, shape, writable=False):
            flags = ("C_CONTIGUOUS", "ALIGNED") + (("WRITEABLE",) if writable else ())
            return np.ctypeslib.ndpointer(dtype=dtype, shape=shape, flags=flags)

        fn.argtypes = [
            buf(np.uint8, (68, 148)),
            buf(np.int32, (768, 8)),
            buf(np.int32, (62, 142, 2, 8), True),
            buf(np.uint8, (5, 48, 128), True),
        ]
        fn.restype = ctypes.c_int32
        return fn
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return None


def _nlm_lut():
    # 49 samples per patch, integer SSD truncated to multiples of 64.
    # Even at h=12, all weights from bin 768 on round below the cutoff.
    mult = 2147483647 // (225 * 255)
    steps = np.arange(768)[:, None] * (64.0 / 49)
    w = np.rint(mult * np.exp(-steps / np.square(NLM_LEVELS)))
    lut = np.zeros((768, 8), np.int32)
    lut[:, :5] = np.where(w < 0.001 * mult, 0, w)
    lut.flags.writeable = False
    return lut


_NLM_LUT = _nlm_lut()
_NLM_KERNEL = _load_nlm()


def fused_nlm(raw, check):
    if (
        _NLM_KERNEL is None
        or raw.ndim != 2
        or raw.dtype != np.uint8
        or raw.size < 65536
        or raw.size > 2_000_000
        or min(raw.shape) < 96
    ):
        return None
    h, w = raw.shape
    ph, pw = (-h) % 48, (-w) % 128
    padded = cv2.copyMakeBorder(raw, 10, 10 + ph, 10, 10 + pw, cv2.BORDER_REFLECT_101 | cv2.BORDER_ISOLATED)
    dest = np.empty((5, h, w), np.uint8)
    scratch = np.empty((62, 142, 2, 8), np.int32)
    tile = np.empty((5, 48, 128), np.uint8)
    for y in range(0, h, 48):
        check()
        for x in range(0, w, 128):
            a = np.ascontiguousarray(padded[y : y + 68, x : x + 148])
            scratch.fill(0)
            if _NLM_KERNEL(a, _NLM_LUT, scratch, tile) != 1:
                return None
            dest[:, y : y + 48, x : x + 128] = tile[:, : min(h - y, 48), : min(w - x, 128)]
    return dest


_WEIGHTS5 = cv2.getGaussianKernel(5, 0.85, cv2.CV_32F)[2::-1, 0].copy()
_WEIGHTS5.flags.writeable = False


def _load_gauss5():
    """Check lane order against this OpenCV build before enabling native smoothing."""
    if not _AVX2 or not cv2.useOptimized():
        return None
    import ctypes

    try:
        lib = _GRID_KERNEL.owner_library
        supported = lib.sem_has_fma
        supported.argtypes = []
        supported.restype = ctypes.c_uint32
        if supported() != 1:
            return None
        fn = lib.sem_gauss5
        row = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS")
        plane = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        )
        coeff = np.ctypeslib.ndpointer(dtype=np.float32, shape=(3,), flags=("C_CONTIGUOUS", "ALIGNED"))
        fn.argtypes = [row, plane, plane, coeff, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int32]
        fn.restype = ctypes.c_int32
        for shape, shift in (((129, 512), 0), ((96, 1280), 27), ((125, 1096), 12), ((96, 816), 0)):
            src = np.random.default_rng(619).integers(0, 256 - shift, shape, dtype=np.uint8)
            tmp = np.empty(shape, dtype=np.float32)
            dst = np.empty_like(tmp)
            reference = cv2.GaussianBlur(src.astype(np.float32) + shift, (5, 5), 0.85)
            if fn(src, tmp, dst, _WEIGHTS5, *shape, shift) != 1 or not np.array_equal(dst, reference):
                return None
        return fn
    except (AttributeError, TypeError, ValueError, ctypes.ArgumentError, cv2.error):
        return None


_GAUSS5 = _load_gauss5()


def smooth_scores(z, shift, scratch, smooth):
    """Convert each input row only once, with a portable path for all other layouts."""
    if (
        _GAUSS5 is not None
        and cv2.useOptimized()
        and z.ndim == 2
        and z.dtype == np.uint8
        and z.flags.c_contiguous
        and 65536 <= z.size <= 2_000_000
        and min(z.shape) >= 96
        and z.shape[1] % 8 == 0
        and isinstance(shift, (int, np.integer))
        and 0 <= shift <= 255
        and all(
            p.dtype == np.float32
            and p.shape == z.shape
            and p.flags.c_contiguous
            and p.flags.aligned
            and p.flags.writeable
            for p in (scratch, smooth)
        )
        and not (
            np.shares_memory(scratch, smooth) or np.shares_memory(z, scratch) or np.shares_memory(z, smooth)
        )
        and _GAUSS5(z, scratch, smooth, _WEIGHTS5, *z.shape, shift) == 1
    ):
        return
    np.copyto(scratch, z)
    if shift:
        scratch += shift
    cv2.GaussianBlur(scratch, (5, 5), 0.85, dst=smooth)


def _load_gather():
    if not _AVX2:
        return None
    import ctypes

    fn = _GRID_KERNEL.owner_library.sem_gather
    src = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    idx = np.ctypeslib.ndpointer(dtype=np.intp, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    dst = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    fn.argtypes = [src, idx, dst, ctypes.c_size_t, ctypes.c_size_t] + [ctypes.c_uint32] * 3
    fn.restype = ctypes.c_int64
    return fn


_GATHER = _load_gather()


def _load_compact():
    if _GATHER is None:
        return None
    fn = _GRID_KERNEL.owner_library.sem_compact
    args = list(_GATHER.argtypes)
    args[1] = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = args
    fn.restype = _GATHER.restype
    return fn


_COMPACT = _load_compact()


@dataclass(frozen=True, slots=True)
class _PackedCore:
    bits: np.ndarray
    size: int


def prepare_core(region):
    """A bit per pixel saves index bandwidth for dense supports reused across the grid."""
    if _COMPACT is not None and 4096 <= region.size <= 2_000_000 and region.size % 8 == 0:
        n = np.count_nonzero(region)
        if 10 * n >= 3 * region.size:
            bits = np.packbits(region, bitorder="little")
            bits.flags.writeable = False
            return _PackedCore(bits, n)
    return np.flatnonzero(region)


def gather_core(z, mask, scratch, offset, first, second):
    """Copy a single core into private scratch, returning counts below the two cuts."""
    dense = isinstance(mask, _PackedCore)
    fn = _COMPACT if dense else _GATHER
    indices = mask.bits if dense else mask
    n = mask.size
    if (
        fn is not None
        and 0 < n <= z.size
        and (not dense or indices.size * 8 == z.size)
        and (z.size if dense else n) <= scratch.size
        and z.ndim == 2
        and z.dtype == np.uint8
        and z.flags.c_contiguous
        and indices.dtype == (np.uint8 if dense else np.intp)
        and indices.ndim == 1
        and indices.flags.c_contiguous
        and indices.flags.aligned
        and scratch.dtype == np.float32
        and scratch.flags.c_contiguous
        and scratch.flags.aligned
        and scratch.flags.writeable
        and not np.shares_memory(z, scratch)
        and not np.shares_memory(indices, scratch)
    ):
        buf = scratch.ravel()
        packed = fn(z, indices, buf, z.size, n, offset, first, second)
        if packed >= 0:
            return buf[:n], packed >> 32, packed & 0xFFFFFFFF
    if dense:
        mask = np.flatnonzero(np.unpackbits(indices, bitorder="little"))
    values = z.ravel()[mask].astype(np.float32)
    if offset:
        values += offset
    return values, np.count_nonzero(values < first), np.count_nonzero(values < second)


def _load_sobel():
    if not _AVX2 or not cv2.useOptimized():
        return None
    import ctypes

    try:
        fn = _GRID_KERNEL.owner_library.sem_sobel
        src = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
        dst = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        )
        fn.argtypes = [src, dst, dst, ctypes.c_size_t, ctypes.c_size_t]
        fn.restype = ctypes.c_int32
        # Confirm the backend's summation order, including the boundary conditions.
        rng = np.random.default_rng(125)
        for width in (320, 816, 1096, 1279):
            test = rng.uniform(0, 255, (96, width)).astype(np.float32)
            x, y = np.empty_like(test), np.empty_like(test)
            if (
                fn(test, x, y, *test.shape) != 1
                or not np.array_equal(x, cv2.Sobel(test, cv2.CV_32F, 1, 0, scale=0.125))
                or not np.array_equal(y, cv2.Sobel(test, cv2.CV_32F, 0, 1, scale=0.125))
            ):
                return None
        return fn
    except (AttributeError, ctypes.ArgumentError, ValueError, TypeError, cv2.error):
        pass
    return None


_SOBEL = _load_sobel()


def _site_plan(edge, size, align):
    """Keep the same eight-element neighbours as the dense IPP call.
    A zero gradient in one lane affects rounding in the other lanes.
    Two extra groups preserve the alignment of the partial first and last group.
    """
    if not edge.size or edge.min() < 0 or edge.max() >= size:
        return None
    gap = (-align) % 8
    n = (size - gap) // 8
    bins = (edge + 8 - gap) // 8
    used = np.zeros(n + 2, dtype=np.uint8)
    used[bins] = 1
    blocks = np.flatnonzero(used[1:-1])
    length = max(8192, ((len(blocks) * 8 + 127) // 64) * 64)
    if length > size * 3 // 4:
        return None
    destination = np.zeros(n + 2, dtype=np.intp)
    destination[1:-1] = (np.cumsum(used[1:-1], dtype=np.intp) + 1) * 8 + gap
    destination[0] = gap - 8
    destination[-1] = length - 8 + gap
    locate = destination[bins] + (edge - gap) % 8
    starts = np.zeros(length // 8 - 1, np.intp)
    starts[2 : 2 + len(blocks)] = blocks * 8 + gap
    starts[-1] = size - 8
    return starts, gap, locate


def _site_gradient(fn, smooth, bufx, bufy, plan):
    if plan is None:
        return None
    groups, gap, locations = plan
    n = 8 * groups.size
    length = n + 8
    if length > smooth.size:
        return None
    x, y = bufx.ravel()[:length], bufy.ravel()[:length]
    if fn(smooth, groups, x[gap : gap + n], y[gap : gap + n], *smooth.shape, groups.size) != 1:
        return None
    for data in (x, y):
        if gap:
            data[:gap] = data[gap : 2 * gap]
        data[n + gap :] = data[n - 8 + gap * 2 : n + gap]
    return cv2.magnitude(x, y, x).ravel()[locations]


def _load_sites():
    """Check the installed OpenCV backend before compacting any real gradients."""
    if _SOBEL is None:
        return None
    import ctypes

    try:
        fn = _GRID_KERNEL.owner_library.sem_site_groups
        src = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
        idx = np.ctypeslib.ndpointer(dtype=np.intp, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
        dst = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        )
        fn.argtypes = [src, idx, dst, dst] + [ctypes.c_size_t] * 3
        fn.restype = ctypes.c_int32
        rng = np.random.default_rng(177)
        a = rng.uniform(0, 255, (256, 320)).astype("f")
        x, y = np.empty_like(a), np.empty_like(a)
        edge = np.r_[np.arange(67), np.flatnonzero(a < 20), np.arange(a.size - 65, a.size)]
        cv2.Sobel(a, cv2.CV_32F, 1, 0, dst=x, scale=0.125)
        cv2.Sobel(a, cv2.CV_32F, 0, 1, dst=y, scale=0.125)
        expected = cv2.magnitude(x, y, x).ravel()[edge]
        actual = _site_gradient(fn, a, x, y, _site_plan(edge, a.size, x.ctypes.data // 4))
        if np.array_equal(expected, actual):
            return fn
    except (AttributeError, ctypes.ArgumentError, ValueError, TypeError, cv2.error):
        return None
    return None


_SITES = _load_sites()


def gradient_at_edges(smooth, edge, bufx, bufy, cache=None):
    """Compact only reusable grid workspaces. Standalone calls produce both full planes."""
    eligible = (
        _SOBEL is not None
        and cv2.useOptimized()
        and smooth.ndim == 2
        and min(smooth.shape) >= 32
        and 65536 <= smooth.size <= 2_000_000
        and all(
            p.dtype == np.float32 and p.shape == smooth.shape and p.flags.c_contiguous and p.flags.aligned
            for p in (smooth, bufx, bufy)
        )
        and bufx.flags.writeable
        and bufy.flags.writeable
        and not (
            np.shares_memory(bufx, smooth) or np.shares_memory(bufy, smooth) or np.shares_memory(bufx, bufy)
        )
    )
    if (
        eligible
        and cache is not None
        and _SITES is not None
        # Existing 32-wide groups support every alignment. For additional crop
        # widths only compact the validated aligned score workspaces.
        and smooth.shape[1] % 8 == 0
        and (smooth.shape[1] % 32 == 0 or (bufx.ctypes.data % 64 == 0 and bufy.ctypes.data % 64 == 0))
        and smooth.size % 64 == 0
        and edge.ndim == 1
        and edge.dtype == np.intp
        and 0 < edge.size <= smooth.size // 8
        and not (np.shares_memory(bufx, edge) or np.shares_memory(bufy, edge))
    ):
        align = (bufx.ctypes.data // 4) % 8
        if cache.sites is not None and cache.sites[0] is edge and cache.sites[1:3] == (smooth.size, align):
            plan = cache.sites[3]
        else:
            plan = _site_plan(edge, smooth.size, align)
            cache.sites = edge, smooth.size, align, plan
        value = _site_gradient(_SITES, smooth, bufx, bufy, plan)
        if value is not None:
            return value
    if not eligible or _SOBEL(smooth, bufx, bufy, *smooth.shape) != 1:
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0, dst=bufx, scale=0.125)
        cv2.Sobel(smooth, cv2.CV_32F, 0, 1, dst=bufy, scale=0.125)
    return cv2.magnitude(bufx, bufy, bufx).ravel()[edge]


def _load_render():
    if not _AVX2:
        return None
    import ctypes

    fn = _GRID_KERNEL.owner_library.sem_render
    src = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
    dst = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    fn.argtypes = [src] * 4 + [dst, ctypes.c_size_t, ctypes.c_float]
    fn.restype = ctypes.c_int32
    return fn


_RENDER = _load_render()


def _load_pack():
    if _RENDER is None:
        return None
    import ctypes

    fn = _GRID_KERNEL.owner_library.sem_render6
    dst = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    fn.argtypes = _RENDER.argtypes[:4] + [dst, ctypes.c_size_t]
    fn.restype = ctypes.c_int32
    return fn


_RENDER_PACK = _load_pack()


def render_pack(planes, levels):
    """Read the planes once for our six levels, or request the portable loop."""
    if (
        _RENDER_PACK is None
        or planes is None
        or len(planes) != 4
        or levels != (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    ):
        return None
    shape = planes[0].shape
    size = planes[0].size
    if (
        len(shape) != 2
        or not 65_536 <= size <= 2_000_000
        or size % 16 != 0
        or any(
            p.shape != shape or p.dtype != np.float32 or not (p.flags.c_contiguous and p.flags.aligned)
            for p in planes
        )
    ):
        return None
    out = np.empty((6, *shape), np.uint8)
    return out if _RENDER_PACK(*planes, out, size) == 1 else None


def _render_grid(planes, amount, work):
    # Keep the reference render for replay, noncontiguous inputs and odd ROIs.
    shape = planes[0].shape
    size = planes[0].size
    if (
        _RENDER is not None
        and len(shape) == 2
        and size % 8 == 0
        and size <= 12_000_000
        and all(
            p.shape == shape and p.dtype == np.float32 and p.flags.c_contiguous and p.flags.aligned
            for p in planes
        )
    ):
        image = np.empty(shape, np.uint8)
        if _RENDER(*planes, image, size, amount) == 1:
            return image
    return render_candidate(planes, amount, work)


def _load_crossings():
    if _GRID_KERNEL is None:
        return None
    import ctypes

    try:
        fn = _GRID_KERNEL.owner_library.sem_crossings
        flags = ("C_CONTIGUOUS", "ALIGNED")
        image = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags=flags)
        sites = np.ctypeslib.ndpointer(dtype=np.intp, ndim=2, flags=flags)
        out = np.ctypeslib.ndpointer(dtype=np.uint32, shape=(3,), flags=(*flags, "WRITEABLE"))
        fn.argtypes = [image, sites, out, ctypes.c_size_t, ctypes.c_size_t] + [ctypes.c_uint32] * 3
        fn.restype = ctypes.c_int32
        return fn
    except (AttributeError, TypeError, ValueError):
        return None


_CROSSINGS = _load_crossings()


def crossing_counts(z, sites, pair, upper):
    """Return exact counts or let the caller evaluate the NumPy expression."""
    if (
        _CROSSINGS is None
        or z.ndim != 2
        or z.dtype != np.uint8
        or not (z.flags.c_contiguous and z.flags.aligned)
        or sites.ndim != 2
        or sites.shape[1] != 6
        or sites.dtype != np.intp
        or not (sites.flags.c_contiguous and sites.flags.aligned)
        or not 0 < len(sites) <= 131072
        or not 0 < pair[0] < pair[1] <= 255
        or upper not in (0, 1)
    ):
        return None
    out = np.empty(3, dtype=np.uint32)
    if _CROSSINGS(z, sites, out, z.size, len(sites), int(pair[0]), int(pair[1]), upper) != 1:
        return None
    return out.tolist()


def engine_status():
    if _NLM_KERNEL is not None and _GRID_KERNEL is not None:
        return "Rust 가속 · AVX2"
    return "Rust 가속" if _GRID_KERNEL is not None else f"NumPy · {_KERNEL_NOTE}"


def render_candidate(planes, amount, work=None):
    """Render evaluated and replayed candidates with identical clipping and rounding."""
    if work is None:
        work = np.empty_like(planes[0], dtype=np.float32)
    base, delta, low, high = planes
    # Keep the two float32 roundings separate, even when FMA is available.
    np.multiply(delta, amount, out=work)
    np.add(work, base, out=work)
    cv2.max(work, low, dst=work)
    cv2.min(work, high, dst=work)
    # Both extrema come from a nonnegative guide, so abs is the identity.
    return cv2.convertScaleAbs(work)


def _aligned_workspace(shape):
    """Keep OpenCV magnitude lanes fixed even for differently aligned NumPy allocations."""
    from math import prod

    size = prod(map(int, shape))
    # Buffer origins can otherwise differ by 16 bytes between two runs.
    # An aligned first lane also matches the dense reference implementation.
    backing = np.empty(size + 15, dtype=np.float32)
    begin = (-backing.ctypes.data // backing.itemsize) % 16
    return backing[begin : begin + size].reshape(shape)


class _GridSearch:
    """Optional native loop for the candidate grid only. Final cuts use the original path."""

    def __init__(self, shape=None):
        self.kernel = _GRID_KERNEL
        self.native = self.fallback = 0
        self.sites = None
        # One grid owns these buffers. The rendered uint8 image is always independent.
        self.buffers = tuple(_aligned_workspace(shape) for _ in range(3)) if shape else None

    def render(self, planes, amount):
        return _render_grid(planes, amount, self.buffers[0])

    def search(self, omega, mu):
        if (
            self.kernel is not None
            and omega.shape == mu.shape == (256,)
            and np.isfinite(omega).all()
            and np.isfinite(mu).all()
        ):
            import ctypes

            try:
                # Only cumulative 1-D statistics cross this boundary, never the ROI.
                # Avoid copying normal, aligned float64 arrays on the hot path.
                if omega.dtype != np.float64 or not (omega.flags.c_contiguous and omega.flags.aligned):
                    omega = np.require(omega, dtype=np.float64, requirements=("C", "A"))
                if mu.dtype != np.float64 or not (mu.flags.c_contiguous and mu.flags.aligned):
                    mu = np.require(mu, dtype=np.float64, requirements=("C", "A"))
                packed = self.kernel(omega, mu, 256)
                a, b = divmod(packed, 256)
                if 1 <= a < b <= 254:
                    self.native += 1
                    return a, b
            except (OSError, ctypes.ArgumentError, TypeError, ValueError):
                self.kernel = None
        self.fallback += 1
        return None


def _grid_histogram(img):
    # A count <=12 million is exactly representable in OpenCV's float32 bins.
    return cv2.calcHist([img], [0], None, [256], [0, 256]).reshape(-1).astype(np.int64)


def intensity_histogram(values, max_value):
    """Use the fast 8-bit path only where every bin is exactly representable."""
    if values.dtype == np.uint8 and max_value == 255 and 0 < values.size <= 12_000_000:
        return _grid_histogram(values)
    return np.histogram(values, bins=256, range=(0, max_value + 1))[0].astype(np.int64, copy=False)
