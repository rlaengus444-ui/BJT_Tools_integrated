#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BJT 5.8 — 원본 충실형 쉘/격자 STL
지정 DPI와 층 두께의 복셀 표면을 이동·스무딩 없이 보존합니다.
축 정렬 복셀의 선 접촉은 네 반평면과 방향을 검사하여 별도 보고합니다.
선/점 접촉이 있는 출력은 엄격한 2-manifold 메시가 아닙니다.
열린 경계, 중복 접합, 방향 오류는 최종 저장을 차단합니다.
"""

from __future__ import annotations

# Standard-library-only bootstrap. Runs before any third-party import.
_BJT_BOOT_REQUIREMENTS = (
    'numpy==2.3.5', 'scipy==1.17.0', 'Pillow==12.3.0',
    'scikit-image==0.26.0', 'trimesh==5.1.0', 'shapely==2.1.2',
    'numba==0.67.0', 'rtree==1.4.1', 'opencv-python==5.0.0.93',
    'tkinterdnd2==0.6.3', 'vtk==9.3.1',
)
_BJT_BOOT_MODULES = ('numpy', 'scipy', 'PIL.ImageTk', 'skimage', 'trimesh',
                     'shapely', 'numba', 'rtree', 'cv2', 'tkinterdnd2', 'vtk', 'tkinter')


def _bjt_boot_process_env(executable):
    """Conda DLL and Tcl lookup also works outside an activated terminal."""
    import os
    from pathlib import Path
    env = os.environ.copy()
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    env.pop('TCL_LIBRARY', None)
    env.pop('TK_LIBRARY', None)
    env['PYTHONNOUSERSITE'] = '1'
    prefix = Path(executable).parent
    if prefix.name in ('bin', 'Scripts'):
        prefix = prefix.parent
    if (prefix / 'conda-meta').is_dir():
        bins = [prefix, prefix/'Library/mingw-w64/bin', prefix/'Library/usr/bin',
                prefix/'Library/bin', prefix/'Scripts', prefix/'bin']
        env['PATH'] = os.pathsep.join(str(p) for p in bins) + os.pathsep + env.get('PATH', '')
        env['CONDA_PREFIX'] = str(prefix)
    return env


def _bjt_boot_find_conda():
    import os, shutil, sys
    from pathlib import Path
    candidates = [os.environ.get('CONDA_EXE'), shutil.which('conda.exe'),
                  shutil.which('conda')]
    for prefix in [Path(sys.prefix), *Path(sys.executable).parents]:
        candidates.extend([prefix/'Scripts/conda.exe', prefix/'_conda.exe', prefix/'bin/conda'])
    for item in candidates:
        if item and Path(item).is_file() and Path(item).suffix.lower() not in ('.bat', '.cmd'):
            return str(Path(item).absolute())
    return None


def _bjt_boot_find_runtime():
    import os, shutil, subprocess, sys
    from pathlib import Path
    candidates = [[sys.executable]]
    launcher = shutil.which('py') if os.name == 'nt' else None
    if launcher:
        candidates.append([launcher, '-3.12-64'])
    executable = shutil.which('python3.12')
    if executable:
        candidates.append([executable])
    if os.name == 'nt':
        base = Path(os.environ.get('LOCALAPPDATA', str(Path.home())))
        candidates.append([str(base/'Programs/Python/Python312/python.exe')])
    for command in candidates:
        if not Path(command[0]).is_file():
            continue
        try:
            result = subprocess.run(command + ['-c',
                'import sys,struct;sys.exit(0 if sys.version_info[:2]==(3,12) and struct.calcsize("P")==8 else 1)'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                env=_bjt_boot_process_env(command[0]))
            if result.returncode == 0:
                return command
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


def _bjt_auto_start():
    import contextlib
    import hashlib
    import os
    from pathlib import Path
    import subprocess
    import sys
    import time
    import traceback

    signature = hashlib.sha256(repr((_BJT_BOOT_REQUIREMENTS, _BJT_BOOT_MODULES)).encode()).hexdigest()[:16]
    ticket = signature + '|' + os.path.abspath(sys.prefix)
    if os.environ.pop('BJT_BOOTSTRAP_READY', None) == ticket:
        return
    # Do not require requirements.txt or a separate setup script.
    probe = ('import sys,struct,importlib,importlib.metadata as m; '
             'assert struct.calcsize("P")==8; '
             'assert sys.version_info[:2]==(3,12); '
             f'reqs={_BJT_BOOT_REQUIREMENTS!r}; '
             'assert all(m.version(r.split("==")[0])==r.split("==")[1] for r in reqs); '
             f'[importlib.import_module(n) for n in {_BJT_BOOT_MODULES!r}]')
    def healthy(exe):
        try:
            return subprocess.run([str(exe), '-c', probe], stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=120,
                                  env=_bjt_boot_process_env(exe)).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False
    # Reuse a fully compatible environment, without downloading anything.
    if healthy(sys.executable):
        return
    root = Path(os.environ.get('LOCALAPPDATA') or (Path.home() / '.cache')) / 'BJT' / 'python-envs'
    log_path = root / 'automatic_setup.log'
    def status(message):
        if sys.stdout is not None:
            print(message, flush=True)
    @contextlib.contextmanager
    def lock(path):
        # Kernel-owned lock: releases even if the installing process crashes.
        with path.open('a+b') as handle:
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b'0'); handle.flush()
            deadline = time.monotonic() + 1800
            while True:
                try:
                    handle.seek(0)
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except (OSError, BlockingIOError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Another BJT installation is still running. Please retry later.')
                    time.sleep(.25)
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    try:
        root.mkdir(parents=True, exist_ok=True)
        env_dir = root / ('cp312-' + signature)
        env_python = env_dir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if os.name == 'nt' and (env_dir/'python.exe').is_file():
            env_python = env_dir/'python.exe'
        with lock(root / (signature + '.lock')):
            with log_path.open('a', encoding='utf-8') as log:
                log.write('\n=== Automatic setup ' + time.ctime() + ' ===\n'); log.flush()
                def run(command):
                    # No shell; paths with spaces and Korean characters are preserved.
                    result = subprocess.run([str(x) for x in command], stdout=log,
                                            stderr=subprocess.STDOUT, timeout=1800,
                                            env=_bjt_boot_process_env(command[0]))
                    if result.returncode:
                        raise RuntimeError('Automatic installation failed. See: ' + str(log_path))
                if not healthy(env_python):
                    status('BJT: 필요한 패키지를 전용 환경에 자동 설치합니다. 첫 실행에는 인터넷이 필요합니다.')
                    status('설치 기록: ' + str(log_path))
                    if not env_python.exists():
                        conda = _bjt_boot_find_conda()
                        if conda:
                            status('BJT: Anaconda/Miniconda로 Python 3.12 전용 환경을 자동 생성합니다.')
                            run([conda, 'create', '--yes', '--prefix', env_dir,
                                 '--override-channels', '--channel', 'conda-forge',
                                 'python=3.12', 'pip', 'tk'])
                            env_python = env_dir / ('python.exe' if os.name == 'nt' else 'bin/python')
                        else:
                            base = _bjt_boot_find_runtime()
                            if base is None:
                                raise RuntimeError('실행 가능한 Python 3.12 또는 Conda를 찾지 못했습니다. '
                                                   '확인되지 않은 py 명령은 실행하지 않았습니다.')
                            run(base + ['-m', 'venv', str(env_dir)])
                    pip_check = subprocess.run([str(env_python), '-m', 'pip', '--version'],
                                               stdout=log, stderr=subprocess.STDOUT, timeout=60,
                                               env=_bjt_boot_process_env(env_python))
                    if pip_check.returncode:
                        run([env_python, '-m', 'ensurepip', '--upgrade'])
                    run([env_python, '-m', 'pip', 'install', '--disable-pip-version-check',
                         '--no-input', '--only-binary=:all:', '--retries', '3', '--timeout', '30',
                         *_BJT_BOOT_REQUIREMENTS])
                    if not healthy(env_python):
                        # Exact version can still have damaged files / a broken DLL.
                        run([env_python, '-m', 'pip', 'install', '--disable-pip-version-check',
                             '--no-input', '--only-binary=:all:', '--force-reinstall',
                             *_BJT_BOOT_REQUIREMENTS])
                    if not healthy(env_python):
                        raise RuntimeError('Installed packages could not be loaded. See: ' + str(log_path))
        status('BJT: 패키지 준비 완료. 프로그램을 시작합니다.')
        child_env = _bjt_boot_process_env(env_python)
        child_env['BJT_BOOTSTRAP_READY'] = signature + '|' + os.path.abspath(env_dir)
        # Preserve working directory, all CLI arguments and the child's exit status.
        code = subprocess.call([str(env_python), str(Path(__file__).resolve()), *sys.argv[1:]], env=child_env)
    except Exception:
        message = 'BJT 자동 준비에 실패했습니다.\n' + traceback.format_exc() + '\n설치 기록: ' + str(log_path)
        status(message)
        if os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, 'BJT', 0x10)
        raise SystemExit(1)
    raise SystemExit(code)


if __name__ == '__main__':
    _bjt_auto_start()


import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import List, Optional


def _ensure_packages() -> None:
    required = {'numpy':'numpy', 'PIL':'pillow', 'scipy':'scipy', 'skimage':'scikit-image',
                'trimesh':'trimesh', 'shapely':'shapely>=2.1,<3', 'numba':'numba', 'rtree':'rtree'}
    missing = [pkg for mod,pkg in required.items() if importlib.util.find_spec(mod) is None]
    if missing:
        raise SystemExit('필수 패키지가 없습니다. setup_windows.cmd를 실행하거나:\n' +
                         sys.executable + ' -m pip install ' + ' '.join(missing))
    from importlib import metadata as package_metadata
    parts = package_metadata.version('shapely').split('.')
    if tuple(int(x) for x in parts[:2]) < (2,1):
        raise SystemExit('Shapely 2.1 이상이 필요합니다. setup_windows.cmd로 별도 환경을 구성하십시오.')
    if struct.calcsize('P') != 8:
        raise SystemExit('대형 모델 처리는 64-bit Python이 필요합니다.')


_ensure_packages()


_BJT_LAUNCH_AS_MAIN = (__name__ == '__main__')
_SUITE_PATH = str(Path(__file__).resolve().parents[1])
if _SUITE_PATH not in sys.path:
    sys.path.insert(0, _SUITE_PATH)

from PIL import Image, ImageOps, ImageTk
import trimesh as trimesh
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from bjt_model import lattice as lattice_core, reconstruction as recon_core
from bjt_model.common import (
    APP_NAME, APP_VERSION as APP_VERSION, DEFAULT_WORKERS, CancelledError,
    PipelineParams as PipelineParams, find_images as find_images,
)
from bjt_model.pipeline import _bjt_environment_report, run_pipeline as run_pipeline, validate_pipeline
from bjt_model.stl import (
    _BJT_EDGE_DTYPE as _BJT_EDGE_DTYPE, _bjt_edges_and_buckets as _bjt_edges_and_buckets,
    _bjt_native_edge_backend as _bjt_native_edge_backend, binary_stl_stats as binary_stl_stats,
)
from bjt_model.voxel_surface import _bjt_rectangles as _bjt_rectangles

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except Exception:
    DND_FILES = None
    TkinterDnD = None

lattice_core.prepare_acceleration()


def _settings_path() -> Path:
    root = Path(os.getenv("APPDATA", str(Path.home()))) / "BJT_Tools"
    return root / "model_lattice_pipeline_settings.json"


SETTINGS_PATH = _settings_path()


class UILogger:
    def __init__(self, app: "App"):
        self.app = app

    def write(self, message: str = "") -> None:
        self.app.after(0, self.app._append_log, str(message))

    def progress(self, percent: float, message: str = "") -> None:
        self.app.after(0, self.app._set_progress, float(percent), str(message))


BaseTk = TkinterDnD.Tk if TkinterDnD is not None else tk.Tk


class App(BaseTk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} v{APP_VERSION}")
        self.geometry("1320x900")
        self.minsize(1120, 760)

        self.cancel_event = threading.Event()
        self.worker_thread: Optional[threading.Thread] = None
        self.temp_root: Optional[Path] = None
        self.preview_raw: List[Path] = []
        self.preview_lattice: List[Path] = []
        self.preview_photo_raw = None
        self.preview_photo_lattice = None

        self._create_vars()
        self._build_ui()
        self._load_settings()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _create_vars(self) -> None:
        self.mode_var = tk.StringVar(value="3D 모델 → 전체 처리")
        self.input_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.input_var.trace_add("write", lambda *_: self._input_changed())
        self.unit_var = tk.StringVar(value="mm")
        self.dpi_x_var = tk.StringVar(value="400")
        self.dpi_y_var = tk.StringVar(value="400")
        self.same_dpi_var = tk.BooleanVar(value=True)
        self.layer_var = tk.StringVar(value="0.1")
        self.slice_margin_var = tk.StringVar(value="2")
        self.batch_var = tk.StringVar(value="8")

        self.shell_var = tk.StringVar(value="2.0")
        self.lattice_width_var = tk.StringVar(value="0.4")
        self.spacing_var = tk.StringVar(value="2.0")
        self.lattice_type_var = tk.StringVar(value="선격자")
        self.pattern_var = tk.StringVar(value="헥사고날")
        self.axes_var = tk.StringVar(value="xyz")
        self.shell_method_var = tk.StringVar(value="고속 정밀 EDT (정밀도 고정)")

        self.surface_mode_var = tk.StringVar(value="원본 충실형")
        self.crop_xy_var = tk.BooleanVar(value=True)
        self.crop_z_var = tk.BooleanVar(value=True)
        self.crop_margin_var = tk.StringVar(value="2")
        self.center_var = tk.BooleanVar(value=True)
        self.workers_var = tk.StringVar(value=str(DEFAULT_WORKERS))
        self.max_triangles_var = tk.StringVar(value="0")

        self.save_raw_var = tk.BooleanVar(value=False)
        self.save_lattice_var = tk.BooleanVar(value=False)
        self.intermediate_format_var = tk.StringVar(value="BMP")
        self.verify_layer_xor_var = tk.BooleanVar(value=False)
        self.print_equivalent_var = tk.BooleanVar(value=False)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_text_var = tk.StringVar(value="0.0%")
        self.preview_index_var = tk.IntVar(value=1)
        self.preview_info_var = tk.StringVar(value="작업 중 생성되는 원본/격자 슬라이스를 비교합니다.")

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        top = ttk.Frame(self, padding=8)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="처리 모드").grid(row=0, column=0, sticky="w", padx=(0, 8))
        mode_cb = ttk.Combobox(
            top, textvariable=self.mode_var, state="readonly", width=34,
            values=("3D 모델 → 전체 처리", "기존 슬라이스 → 격자화+재구성", "격자 슬라이스 → 재구성"),
        )
        mode_cb.grid(row=0, column=1, sticky="w")
        mode_cb.bind("<<ComboboxSelected>>", lambda _e: self._mode_changed())

        ttk.Label(top, text="입력").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(6, 0))
        input_entry = ttk.Entry(top, textvariable=self.input_var)
        input_entry.grid(row=1, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(top, text="찾기", command=self._browse_input).grid(row=1, column=2, padx=(6, 0), pady=(6, 0))

        ttk.Label(top, text="최종 STL").grid(row=2, column=0, sticky="w", padx=(0, 8), pady=(6, 0))
        ttk.Entry(top, textvariable=self.output_var).grid(row=2, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(top, text="저장 위치", command=self._browse_output).grid(row=2, column=2, padx=(6, 0), pady=(6, 0))

        if DND_FILES is not None:
            input_entry.drop_target_register(DND_FILES)
            input_entry.dnd_bind("<<Drop>>", self._on_drop)

        body = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        body.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=2)
        body.add(right, weight=3)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        notebook = ttk.Notebook(left)
        notebook.grid(row=0, column=0, sticky="nsew")

        slice_tab = ttk.Frame(notebook, padding=10)
        lattice_tab = ttk.Frame(notebook, padding=10)
        recon_tab = ttk.Frame(notebook, padding=10)
        output_tab = ttk.Frame(notebook, padding=10)
        notebook.add(slice_tab, text="1. 슬라이싱")
        notebook.add(lattice_tab, text="2. 쉘·격자")
        notebook.add(recon_tab, text="3. 재구성")
        notebook.add(output_tab, text="출력·성능")

        self._build_slice_tab(slice_tab)
        self._build_lattice_tab(lattice_tab)
        self._build_recon_tab(recon_tab)
        self._build_output_tab(output_tab)

        preview = ttk.LabelFrame(right, text="레이어 비교 미리보기", padding=6)
        preview.grid(row=0, column=0, sticky="ew")
        preview.columnconfigure(0, weight=1)
        preview.columnconfigure(1, weight=1)

        self.raw_label = ttk.Label(preview, text="원본 슬라이스", anchor="center")
        self.lattice_label = ttk.Label(preview, text="격자 슬라이스", anchor="center")
        self.raw_label.grid(row=0, column=0, sticky="nsew", padx=3)
        self.lattice_label.grid(row=0, column=1, sticky="nsew", padx=3)
        self.raw_label.bind("<MouseWheel>", self._preview_wheel)
        self.lattice_label.bind("<MouseWheel>", self._preview_wheel)

        control = ttk.Frame(preview)
        control.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        control.columnconfigure(1, weight=1)
        ttk.Label(control, text="Layer").grid(row=0, column=0, padx=(0, 6))
        self.preview_scale = ttk.Scale(control, from_=1, to=1, variable=self.preview_index_var, command=self._preview_scale_changed)
        self.preview_scale.grid(row=0, column=1, sticky="ew")
        ttk.Label(control, textvariable=self.preview_info_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        log_frame = ttk.LabelFrame(right, text="진행 로그", padding=6)
        log_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, wrap="word", height=20)
        scroll = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scroll.set)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")

        bottom = ttk.Frame(self, padding=(8, 0, 8, 8))
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(0, weight=1)
        ttk.Progressbar(bottom, variable=self.progress_var, maximum=100).grid(row=0, column=0, sticky="ew")
        ttk.Label(bottom, textvariable=self.progress_text_var, width=46).grid(row=0, column=1, padx=8)
        self.run_button = ttk.Button(bottom, text="전체 처리 시작", command=self.start)
        self.run_button.grid(row=0, column=2, padx=(0, 6))
        self.cancel_button = ttk.Button(bottom, text="중단", command=self.cancel, state=tk.DISABLED)
        self.cancel_button.grid(row=0, column=3)

        self.same_dpi_var.trace_add("write", lambda *_: self._sync_dpi())
        self.dpi_x_var.trace_add("write", lambda *_: self._sync_dpi())
        self.surface_mode_var.trace_add("write", lambda *_: self._surface_changed())
        self._surface_changed()

    def _add_row(self, parent, row: int, label: str, variable, width=16, values=None):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=5)
        if values:
            widget = ttk.Combobox(parent, textvariable=variable, state="readonly", values=values, width=width)
        else:
            widget = ttk.Entry(parent, textvariable=variable, width=width)
        widget.grid(row=row, column=1, sticky="ew", pady=5)
        return widget

    def _build_slice_tab(self, tab) -> None:
        tab.columnconfigure(1, weight=1)
        self._add_row(tab, 0, "모델 입력 단위", self.unit_var, values=("mm", "cm", "m", "inch"))
        self._add_row(tab, 1, "X DPI", self.dpi_x_var)
        self._add_row(tab, 2, "Y DPI", self.dpi_y_var)
        ttk.Checkbutton(tab, text="X/Y DPI 동일", variable=self.same_dpi_var).grid(row=3, column=0, columnspan=2, sticky="w", pady=5)
        self._add_row(tab, 4, "레이어 두께 (mm)", self.layer_var)
        self._add_row(tab, 5, "슬라이스 여백 (px)", self.slice_margin_var)
        self._add_row(tab, 6, "멀티섹션 batch", self.batch_var)
        ttk.Label(
            tab,
            text="단면은 각 레이어 중심에서 계산하고, 각 픽셀 중심의 포함 여부로 이진화합니다.\n"
                 "업샘플링 없이 입력 DPI가 곧 X/Y 정보 한계입니다.",
            wraplength=390, justify="left",
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _build_lattice_tab(self, tab) -> None:
        tab.columnconfigure(1, weight=1)
        self._add_row(tab, 0, "쉘 두께 (mm)", self.shell_var)
        self._add_row(tab, 1, "격자 살 두께 (mm)", self.lattice_width_var)
        self._add_row(tab, 2, "격자 간격 (mm)", self.spacing_var)
        self._add_row(tab, 3, "격자 형식", self.lattice_type_var, values=("선격자", "면격자", "없음(쉘만)"))
        self._add_row(tab, 4, "패턴", self.pattern_var, values=("헥사고날", "사각"))
        self._add_row(tab, 5, "축", self.axes_var, values=("xy", "xyz"))
        self._add_row(tab, 6, "쉘 계산", self.shell_method_var, values=("고속 정밀 EDT (정밀도 고정)",))
        ttk.Label(
            tab,
            text="xyz 선격자는 모든 층의 Z-strut와 주기적인 XY edge를 조합합니다.\n"
                 "쉘은 XY 외곽과 Z 상·하부 cap을 exact EDT로 보존합니다. 근사 모드는 사용하지 않습니다.",
            wraplength=390, justify="left",
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _build_recon_tab(self, tab) -> None:
        tab.columnconfigure(1, weight=1)
        self._add_row(tab, 0, "3D 재구성", self.surface_mode_var, values=("원본 충실형",))
        ttk.Checkbutton(tab, text="XY 빈 여백 제거", variable=self.crop_xy_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(tab, text="앞뒤 빈 레이어 제거", variable=self.crop_z_var).grid(row=2, column=0, columnspan=2, sticky="w", pady=5)
        self._add_row(tab, 3, "Crop 여백 (px)", self.crop_margin_var)
        ttk.Checkbutton(tab, text="최종 STL XY 중심 정렬", variable=self.center_var).grid(row=4, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Label(
            tab,
            text="원본 충실형: 지정 DPI·층 두께의 복셀 표면을 정확히 보존합니다.\n"
                 "형상 이동·스무딩·틈 생성 없이 병합합니다. 복셀 선 접촉은 별도 검사·보고하며, 열린 경계와 잘못된 접합은 차단합니다.",
            wraplength=390, justify="left",
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _build_output_tab(self, tab) -> None:
        tab.columnconfigure(1, weight=1)
        self._add_row(tab, 0, "Workers", self.workers_var)
        self._add_row(tab, 1, "최대 Triangle (0=무제한)", self.max_triangles_var)
        self._add_row(tab, 2, "중간 이미지 형식", self.intermediate_format_var, values=("BMP", "PNG"))
        self.verify_xor_check = ttk.Label(tab, text="최종 검증: 파일 무결성 + 전체 edge 접합/방향 검사")
        self.verify_xor_check.grid(row=3, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(tab, text="원본 슬라이스 저장", variable=self.save_raw_var).grid(row=4, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Checkbutton(tab, text="격자 슬라이스 저장", variable=self.save_lattice_var).grid(row=5, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Label(
            tab,
            text="입력과 같은 폴더에 <원본이름>_shell.stl을 기본 저장합니다.\n"
                 "STL 무결성·퇴화면·edge 접합과 방향을 검사합니다. 자체 교차와 점 접촉 검사는 포함하지 않습니다.",
            wraplength=390, justify="left",
        ).grid(row=6, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _mode_changed(self) -> None:
        mode = self.mode_var.get()
        if mode == "3D 모델 → 전체 처리":
            self.run_button.config(text="전체 처리 시작")
        elif mode == "기존 슬라이스 → 격자화+재구성":
            self.run_button.config(text="격자화 + 재구성 시작")
        else:
            self.run_button.config(text="STL 재구성 시작")

    def _surface_changed(self) -> None:
        # 전 레이어 XOR는 production 경로에서 사용하지 않는다.
        self.verify_layer_xor_var.set(False)

    def _sync_dpi(self) -> None:
        if self.same_dpi_var.get():
            x = self.dpi_x_var.get()
            if self.dpi_y_var.get() != x:
                self.dpi_y_var.set(x)

    def _input_changed(self) -> None:
        value = self.input_var.get().strip()
        if value:
            p = Path(value).expanduser()
            stem = p.name if p.is_dir() else p.stem
            self.output_var.set(str(p.parent / f"{stem}_shell.stl"))

    def _browse_input(self) -> None:
        mode = self.mode_var.get()
        if mode == "3D 모델 → 전체 처리":
            path = filedialog.askopenfilename(
                title="3D 모델 선택",
                filetypes=[("3D model", "*.stl *.obj *.ply *.off *.3mf *.glb *.gltf"), ("All", "*.*")],
            )
        else:
            path = filedialog.askdirectory(title="슬라이스 이미지 폴더 선택")
        if path:
            self.input_var.set(path)
            self._input_changed()

    def _browse_output(self) -> None:
        initial = Path(self.output_var.get()).name if self.output_var.get() else "model_shell.stl"
        path = filedialog.asksaveasfilename(
            title="최종 STL 저장",
            defaultextension=".stl",
            initialfile=initial,
            filetypes=[("STL", "*.stl")],
        )
        if path:
            self.output_var.set(path)

    def _on_drop(self, event) -> None:
        try:
            values = self.tk.splitlist(event.data)
            if values:
                self.input_var.set(values[0])
        except Exception:
            self.input_var.set(str(event.data).strip("{}"))

    def _collect_params(self) -> PipelineParams:
        max_tri = int(self.max_triangles_var.get())
        return PipelineParams(
            mode=self.mode_var.get(),
            input_path=Path(self.input_var.get()).expanduser(),
            output_stl=Path(self.output_var.get()).expanduser(),
            input_unit=self.unit_var.get(),
            dpi_x=float(self.dpi_x_var.get()),
            dpi_y=float(self.dpi_y_var.get()),
            layer_thickness_mm=float(self.layer_var.get()),
            slice_margin_px=int(self.slice_margin_var.get()),
            batch_layers=int(self.batch_var.get()),
            shell_mm=float(self.shell_var.get()),
            lattice_width_mm=float(self.lattice_width_var.get()),
            spacing_mm=float(self.spacing_var.get()),
            lattice_type=self.lattice_type_var.get(),
            pattern=self.pattern_var.get(),
            axes=self.axes_var.get(),
            shell_method="고속 정밀 EDT (정밀도 고정)",
            surface_mode=self.surface_mode_var.get(),
            crop_xy=self.crop_xy_var.get(),
            crop_z=self.crop_z_var.get(),
            crop_margin_px=int(self.crop_margin_var.get()),
            center_xy=self.center_var.get(),
            workers=int(self.workers_var.get()),
            max_triangles=None if max_tri <= 0 else max_tri,
            save_raw_slices=self.save_raw_var.get(),
            save_lattice_slices=self.save_lattice_var.get(),
            intermediate_format=self.intermediate_format_var.get(),
            verify_layer_xor=False,
            print_equivalent=self.print_equivalent_var.get(),
        )

    def start(self) -> None:
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return
        try:
            params = self._collect_params()
            validate_pipeline(params)
        except Exception as exc:
            messagebox.showerror("입력 오류", str(exc))
            return

        self._save_settings()
        self.cancel_event.clear()
        self.progress_var.set(0.0)
        self.progress_text_var.set("0.0%")
        self.log_text.delete("1.0", tk.END)
        self.run_button.config(state=tk.DISABLED)
        self.cancel_button.config(state=tk.NORMAL)
        self.preview_raw = []
        self.preview_lattice = []
        self._cleanup_temp()
        self.temp_root = Path(tempfile.mkdtemp(prefix="bjt_model_pipeline_"))

        logger = UILogger(self)

        def worker():
            try:
                output, raw, lattice = run_pipeline(
                    params,
                    logger,
                    self.cancel_event,
                    self.temp_root,
                    self._set_preview_folders_threadsafe,
                )
                def _show_done():
                    if hasattr(self, "_task_event"):
                        self._task_event("완료", str(output))
                        self._recent([output], "output")
                    else:
                        messagebox.showinfo("완료", f"최종 STL 생성 완료\n\n{output}")
                self.after(0, _show_done)
            except (CancelledError, lattice_core.CancelledError, recon_core.CancelledError) as exc:
                logger.write(str(exc))
                self.after(0, lambda: getattr(self, "_task_event", lambda *_: None)("중단", "모델 처리 중단"))
                if not hasattr(self, "_task_event"):
                    self.after(0, lambda: messagebox.showinfo("중단", "작업이 중단되었습니다."))
            except Exception as exc:
                logger.write("ERROR:")
                logger.write(str(exc))
                logger.write(traceback.format_exc())
                self.after(0, lambda: getattr(self, "_task_event", lambda *_: None)("오류", "모델 처리 실패"))
                self.after(0, lambda msg=str(exc): messagebox.showerror("오류", msg))
            finally:
                self.after(0, lambda: self.run_button.config(state=tk.NORMAL))
                self.after(0, lambda: self.cancel_button.config(state=tk.DISABLED))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        try:
            self.worker_thread.start()
        except (RuntimeError, OSError) as exc:
            self.run_button.config(state=tk.NORMAL)
            self.cancel_button.config(state=tk.DISABLED)
            getattr(self, "_task_event", lambda *_: None)("오류", str(exc))
            messagebox.showerror("시작 오류", str(exc))
            return
        getattr(self, "_task_event", lambda *_: None)("시작", "모델 처리")

    def cancel(self) -> None:
        self.cancel_event.set()
        self.cancel_button.config(state=tk.DISABLED)
        self.progress_text_var.set("중단 요청됨 - 현재 단계 정리 중")
        self._append_log("중단 요청됨")

    def _append_log(self, message: str) -> None:
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def _set_progress(self, percent: float, message: str) -> None:
        value = max(0.0, min(100.0, percent))
        self.progress_var.set(value)
        self.progress_text_var.set(f"{value:.1f}%  |  {message}" if message else f"{value:.1f}%")

    def _set_preview_folders_threadsafe(self, raw: Optional[Path], lattice: Optional[Path]) -> None:
        self.after(0, self._set_preview_folders, raw, lattice)

    def _set_preview_folders(self, raw: Optional[Path], lattice: Optional[Path]) -> None:
        if raw is not None and raw.exists():
            self.preview_raw = find_images(raw)
        if lattice is not None and lattice.exists():
            self.preview_lattice = find_images(lattice)
        count = max(len(self.preview_raw), len(self.preview_lattice), 1)
        self.preview_scale.config(to=count)
        self.preview_index_var.set(max(1, min(self.preview_index_var.get(), count)))
        self._update_preview()

    def _preview_scale_changed(self, _value=None) -> None:
        self.preview_index_var.set(max(1, int(round(float(self.preview_index_var.get())))))
        self._update_preview()

    def _preview_wheel(self, event) -> None:
        count = max(len(self.preview_raw), len(self.preview_lattice), 1)
        delta = 1 if event.delta < 0 else -1
        self.preview_index_var.set(max(1, min(count, self.preview_index_var.get() + delta)))
        self._update_preview()

    def _preview_image(self, path: Path, max_size=(500, 310)):
        with Image.open(path) as im:
            image = ImageOps.grayscale(im).convert("RGB")
            image.thumbnail(max_size, Image.Resampling.NEAREST)
            return ImageTk.PhotoImage(image)

    def _update_preview(self) -> None:
        idx = max(1, self.preview_index_var.get()) - 1
        raw_name = "-"
        lattice_name = "-"
        if idx < len(self.preview_raw):
            try:
                self.preview_photo_raw = self._preview_image(self.preview_raw[idx])
                self.raw_label.config(image=self.preview_photo_raw, text="")
                raw_name = self.preview_raw[idx].name
            except Exception:
                pass
        else:
            self.raw_label.config(image="", text="원본 슬라이스 없음")
        if idx < len(self.preview_lattice):
            try:
                self.preview_photo_lattice = self._preview_image(self.preview_lattice[idx])
                self.lattice_label.config(image=self.preview_photo_lattice, text="")
                lattice_name = self.preview_lattice[idx].name
            except Exception:
                pass
        else:
            self.lattice_label.config(image="", text="격자 슬라이스 없음")
        count = max(len(self.preview_raw), len(self.preview_lattice), 0)
        self.preview_info_var.set(f"Layer {idx+1}/{count or 1} | raw={raw_name} | lattice={lattice_name}")

    def _load_settings(self) -> None:
        try:
            if not SETTINGS_PATH.exists():
                return
            data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            data["surface_mode"] = "원본 충실형"
            data["print_equivalent"] = False
            data.pop("output", None)
            mapping = {
                "mode": self.mode_var, "input": self.input_var, "output": self.output_var,
                "unit": self.unit_var, "dpi_x": self.dpi_x_var, "dpi_y": self.dpi_y_var,
                "layer": self.layer_var, "slice_margin": self.slice_margin_var, "batch": self.batch_var,
                "shell": self.shell_var, "lattice_width": self.lattice_width_var, "spacing": self.spacing_var,
                "lattice_type": self.lattice_type_var, "pattern": self.pattern_var, "axes": self.axes_var,
                "shell_method": self.shell_method_var, "surface_mode": self.surface_mode_var,
                "crop_margin": self.crop_margin_var,
                "workers": self.workers_var, "max_triangles": self.max_triangles_var,
                "intermediate_format": self.intermediate_format_var,
            }
            for key, var in mapping.items():
                if key in data:
                    var.set(data[key])
            bools = {
                "same_dpi": self.same_dpi_var, "crop_xy": self.crop_xy_var,
                "crop_z": self.crop_z_var, "center": self.center_var,
                "save_raw": self.save_raw_var, "save_lattice": self.save_lattice_var,
                "verify_layer_xor": self.verify_layer_xor_var,
                "print_equivalent": self.print_equivalent_var,
            }
            for key, var in bools.items():
                if key in data:
                    var.set(bool(data[key]))
        except Exception:
            pass
        # 통합 v4는 정밀도 저하가 가능한 근사 erosion 경로를 UI에서 사용하지 않는다.
        self.shell_method_var.set("고속 정밀 EDT (정밀도 고정)")
        self._mode_changed()
        self._surface_changed()

    def _save_settings(self) -> None:
        try:
            SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            data = {
                "mode": self.mode_var.get(), "input": self.input_var.get(), "output": self.output_var.get(),
                "unit": self.unit_var.get(), "dpi_x": self.dpi_x_var.get(), "dpi_y": self.dpi_y_var.get(),
                "same_dpi": self.same_dpi_var.get(), "layer": self.layer_var.get(),
                "slice_margin": self.slice_margin_var.get(), "batch": self.batch_var.get(),
                "shell": self.shell_var.get(), "lattice_width": self.lattice_width_var.get(),
                "spacing": self.spacing_var.get(), "lattice_type": self.lattice_type_var.get(),
                "pattern": self.pattern_var.get(), "axes": self.axes_var.get(),
                "shell_method": self.shell_method_var.get(), "surface_mode": self.surface_mode_var.get(),
                "crop_xy": self.crop_xy_var.get(),
                "crop_z": self.crop_z_var.get(), "crop_margin": self.crop_margin_var.get(),
                "center": self.center_var.get(), "workers": self.workers_var.get(),
                "max_triangles": self.max_triangles_var.get(), "save_raw": self.save_raw_var.get(),
                "save_lattice": self.save_lattice_var.get(),
                "verify_layer_xor": self.verify_layer_xor_var.get(),
                "print_equivalent": self.print_equivalent_var.get(),
                "intermediate_format": self.intermediate_format_var.get(),
            }
            SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _cleanup_temp(self) -> None:
        if self.temp_root is not None:
            try:
                shutil.rmtree(self.temp_root, ignore_errors=True)
            except Exception:
                pass
            self.temp_root = None

    def on_close(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            if not messagebox.askyesno(APP_NAME,'작업을 중단하고 정리 후 종료할까요?'):return
            self.cancel_event.set()
            self.run_button.config(state=tk.DISABLED)
            def wait_worker():
                if self.worker_thread.is_alive():self.after(100,wait_worker)
                else:self._save_settings();self._cleanup_temp();self.destroy()
            self.after(100,wait_worker)
        else:
            self._save_settings();self._cleanup_temp();self.destroy()


def main():
    import argparse
    parser=argparse.ArgumentParser(description='BJT exact voxel/lattice STL converter')
    parser.add_argument('--config',type=Path,help='PipelineParams JSON; omit to open GUI')
    parser.add_argument('--diagnose',type=Path,help='write machine and dependency report')
    args=parser.parse_args()
    if args.diagnose:
        args.diagnose.write_text(json.dumps(_bjt_environment_report(),ensure_ascii=False,indent=2),encoding='utf-8')
        print(args.diagnose);return
    if args.config:
        data=json.loads(args.config.read_text(encoding='utf-8-sig'))
        data['input_path']=Path(data['input_path'])
        data['output_stl']=Path(data['output_stl']) if data.get('output_stl') else data['input_path'].with_name(data['input_path'].stem+'_shell.stl')
        data['surface_mode']='원본 충실형'
        data['print_equivalent']=False
        params=PipelineParams(**data)
        class ConsoleLog:
            def write(self,message=''):print(message,flush=True)
            def progress(self,percent,message=''):print(f'[{percent:.1f}%] {message}',flush=True)
        with tempfile.TemporaryDirectory(prefix='bjt_model_pipeline_') as td:
            run_pipeline(params,ConsoleLog(),threading.Event(),Path(td),lambda *a:None)
        return
    app=App();app.mainloop()


if _BJT_LAUNCH_AS_MAIN:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
