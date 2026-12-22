"""Shared pipeline parameters, reporting helpers, and memory limits."""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

from layer_formats import FORMATS
from layer_numbers import number


APP_NAME = "BJT 모델 → 슬라이싱 → 격자화 → STL 통합기"


APP_VERSION = '5.8-faithful-contact-aware'


MODEL_EXTS = {".stl", ".obj", ".ply", ".off", ".3mf", ".glb", ".gltf"}


IMAGE_FORMATS = {**FORMATS, ".tif": "TIFF", ".tiff": "TIFF", ".webp": "WEBP"}
IMAGE_EXTS = IMAGE_FORMATS.keys()


DEFAULT_WORKERS = max(1, min(4, os.cpu_count() or 4))


class CancelledError(Exception):
    pass


def check_cancel(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise CancelledError("작업이 사용자에 의해 중단되었습니다.")


def natural_key(value: Path | str) -> List[object]:
    name = Path(value).name if isinstance(value, Path) else str(value)
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", name)]


def format_seconds(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 60:
        return f"{sec:.0f}초"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m}분 {s}초"
    h, m = divmod(m, 60)
    return f"{h}시간 {m}분"


def format_bytes(value: int) -> str:
    n = float(max(0, value))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0 or unit == "TB":
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def dpi_to_mm(dpi: float) -> float:
    if dpi <= 0:
        raise ValueError("DPI는 0보다 커야 합니다.")
    return 25.4 / float(dpi)


def clear_generated_images(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            p.unlink()


def find_images(folder: Path, recursive: bool = False) -> List[Path]:
    entries = folder.rglob("*") if recursive else folder.iterdir()
    files = [p for p in entries if p.suffix.lower() in IMAGE_EXTS
             and not p.name.startswith(".") and (p.is_file() or p.is_symlink())]

    def order(path):
        index = number(path)
        return index is None, index if index is not None else 0, natural_key(path), str(path)

    return sorted(files, key=order)


class Logger(Protocol):
    def write(self, message: str = "") -> None: ...
    def progress(self, percent: float, message: str = "") -> None: ...


class StageLogger:
    """기존 코어의 0~100 진행률을 통합 파이프라인 구간으로 매핑."""

    def __init__(self, base: Logger, start: float, end: float, name: str):
        self.base = base
        self.start = float(start)
        self.end = float(end)
        self.name = name

    def write(self, message: str = "") -> None:
        self.base.write(message)

    def progress(self, percent: float, message: str = "") -> None:
        mapped = self.start + (self.end - self.start) * max(0.0, min(100.0, float(percent))) / 100.0
        label = self.name
        if message:
            label += f" | {message}"
        self.base.progress(mapped, label)


@dataclass(frozen=True)
class PipelineParams:
    mode: str
    input_path: Path
    output_stl: Path
    input_unit: str
    dpi_x: float
    dpi_y: float
    layer_thickness_mm: float
    slice_margin_px: int
    batch_layers: int
    shell_mm: float
    lattice_width_mm: float
    spacing_mm: float
    lattice_type: str
    pattern: str
    axes: str
    shell_method: str
    surface_mode: str
    crop_xy: bool
    crop_z: bool
    crop_margin_px: int
    center_xy: bool
    workers: int
    max_triangles: Optional[int]
    save_raw_slices: bool
    save_lattice_slices: bool
    intermediate_format: str
    verify_layer_xor: bool
    print_equivalent: bool = False


def _aio_v33_available_memory_bytes() -> int:
    """현재 사용 가능한 물리 메모리. 실패하면 보수적으로 8 GiB 반환."""
    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPhys)
        if hasattr(os, "sysconf"):
            pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            psize = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and psize > 0:
                return pages * psize
    except Exception:
        pass
    return 8 * 1024**3


def _bjt_memory_available():
    available=_aio_v33_available_memory_bytes()
    try:
        import psutil
        available=min(available,int(psutil.virtual_memory().available))
    except ImportError:
        pass
    # Respect Linux container limits during tests; Windows uses GlobalMemoryStatusEx.
    try:
        cap=Path('/sys/fs/cgroup/memory.max').read_text().strip()
        used=int(Path('/sys/fs/cgroup/memory.current').read_text())
        if cap!='max': available=min(available,max(0,int(cap)-used))
    except (OSError,ValueError):
        pass
    return int(available)


def _bjt_workers(requested, pixels, bytes_per_pixel=48, fixed=0):
    budget=max(0,min(4*1024**3,int(_bjt_memory_available()*0.45))-int(fixed))
    per=max(1,int(pixels)*int(bytes_per_pixel))
    if per>budget:
        raise MemoryError(f'현재 가용 RAM으로 단일 작업도 부족합니다. 예상 작업 메모리 {format_bytes(per)}, 예산 {format_bytes(budget)}. 다른 작업을 종료하거나 모델 범위를 나누십시오. DPI/레이어 두께는 자동으로 낮추지 않습니다.')
    return max(1,min(int(requested),os.cpu_count() or 1,budget//per))


_BJT_STAGE_LOCAL=threading.local()


def _bjt_timed(name,fn):
    def wrapped(*a,**kw):
        start=time.perf_counter()
        try:
            result=fn(*a,**kw)
            if name=='verification':_BJT_STAGE_LOCAL.verification=result
            return result
        finally:
            timings=getattr(_BJT_STAGE_LOCAL,'timings',None)
            if timings is None:timings={};_BJT_STAGE_LOCAL.timings=timings
            timings[name]=time.perf_counter()-start
    return wrapped
