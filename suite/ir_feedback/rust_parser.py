"""Optional IR-only ABI in the bundled native library. None means use Python."""
from __future__ import annotations

from array import array
import ctypes
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys

ABI_VERSION = 1
MAX_BYTES = 32 * 1024 * 1024
MAX_WORDS = 262_144


class IRParser:
    """Borrow immutable bytes during a call and privately own the output."""

    def __init__(self, path):
        if sys.byteorder != "little" or ctypes.sizeof(ctypes.c_void_p) != 8 or array("I").itemsize != 4:
            raise ValueError("Unsupported IR parser platform")
        self.path = Path(path).resolve()
        self._library = ctypes.CDLL(str(self.path))
        version = self._library.bjt_ir_abi_version
        version.argtypes = []
        version.restype = ctypes.c_uint32
        if version() != ABI_VERSION:
            raise ValueError("Unsupported IR parser ABI")
        self._time = self._library.bjt_ir_record_time
        self._time.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        self._time.restype = ctypes.c_uint64
        self._logs = self._library.bjt_ir_log_spans
        self._csv = self._library.bjt_ir_csv_ends
        for scan in (self._logs, self._csv):
            scan.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            scan.restype = ctypes.c_int32

    def record_time(self, text):
        if type(text) is not str or not 19 <= len(text) <= 26 or not text.isascii():
            return None
        try:
            fields = self._time(text.encode("ascii"), len(text))
            if fields:
                return datetime(fields >> 46, fields >> 42 & 15, fields >> 37 & 31,
                                fields >> 32 & 31, fields >> 26 & 63, fields >> 20 & 63,
                                fields & 0xfffff)
        except (OSError, ctypes.ArgumentError, ValueError, OverflowError):
            pass
        return None

    @staticmethod
    def _scan(function, data):
        if type(data) is not bytes or len(data) > MAX_BYTES:
            return None
        # Cap the private scratch buffer at 1 MiB even for a file full of LF.
        # Declined scans never expose a partial result to the caller.
        try:
            capacity = min(MAX_WORDS, 16 + len(data) // 16)
            offsets = array("I", [0]) * capacity
            count = function(data, len(data), offsets.buffer_info()[0], capacity)
            if 0 <= count <= capacity:
                del offsets[count:]
                return offsets
        except (OSError, ctypes.ArgumentError, MemoryError, OverflowError):
            pass
        return None

    def log_spans(self, data):
        offsets = self._scan(self._logs, data)
        return offsets if offsets is not None and len(offsets) % 2 == 0 else None

    def csv_ends(self, data):
        return self._scan(self._csv, data)


@lru_cache(maxsize=1)
def backend():
    """Only use the package's sibling native directory, never search PATH."""
    names = {"win32": "bjt_mesh_native.dll", "darwin": "libbjt_mesh_native.dylib"}
    name = names.get(sys.platform, "libbjt_mesh_native.so" if sys.platform.startswith("linux") else None)
    if not name:
        return None
    try:
        path = Path(__file__).resolve().parents[1] / "native" / name
        return IRParser(path) if path.is_file() else None
    except (OSError, AttributeError, ValueError, ctypes.ArgumentError):
        return None
