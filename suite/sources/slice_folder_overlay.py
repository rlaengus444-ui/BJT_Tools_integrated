#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Slice Folder N-Way Overlay Tool

목적
----
슬라이싱 이미지 폴더를 N개 입력받아,
각 폴더의 1번, 2번, 3번... 이미지를 모두 겹쳐서
새로운 슬라이싱 이미지 폴더를 생성한다.

예)
A/1.png + B/1.png + C/1.png -> OUT/1.png
A/2.png + B/2.png + C/2.png -> OUT/2.png
...

지원
----
- 폴더 N개 드래그앤드롭
- 폴더 추가/삭제/전체 삭제
- 자연 정렬: 1.png, 2.png, 10.png 순서
- 같은 파일명 기준 매칭 또는 정렬 순서 기준 매칭
- grayscale max overlay
- grayscale min overlay
- binary union overlay
- add clamp overlay
- 이미지 크기 다를 때 오류/패딩/크롭 선택
- 로그, 진행률, 중단 버튼

필요 패키지
----------
pip install pillow numpy

드래그앤드롭 사용 시
pip install tkinterdnd2

실행
----
python slice_folder_overlay_N_gui.py
"""

from __future__ import annotations

import re
import queue
import time
import threading
import traceback
from collections import Counter
from pathlib import Path
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Tuple, Dict, Optional

import numpy as np
from PIL import Image, ImageOps

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = None
    TkinterDnD = None


SUPPORTED_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}


class CancelledError(Exception):
    pass


def natural_key(path_or_name):
    name = path_or_name.name if isinstance(path_or_name, Path) else str(path_or_name)
    return [int(t) if t.isdecimal() else t.lower() for t in re.split(r"(\d+)", name)], name


def find_images(folder: Path) -> List[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"폴더가 없습니다: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"폴더가 아닙니다: {folder}")
    files = [p for p in folder.iterdir() if not p.name.startswith('.bjt-')
             and p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    if any(p.is_symlink() for p in files):
        raise RuntimeError(f"이미지 링크가 있는 폴더는 사용할 수 없습니다. {folder}")
    files.sort(key=natural_key)
    return files


def clamp_uint8(v: int) -> int:
    return max(0, min(255, int(v)))


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(ImageOps.grayscale(image), dtype=np.uint8)


def align_arrays(arrays: List[np.ndarray], mode: str, bg_value: int) -> List[np.ndarray]:
    """
    N개 이미지 크기 처리.
    - 오류: 크기가 하나라도 다르면 에러
    - 작은 이미지 패딩: 가장 큰 캔버스에 좌상단 기준 배치
    - 큰 이미지 크롭: 가장 작은 공통 영역으로 크롭
    """
    if not arrays:
        raise ValueError("align할 이미지 배열이 없습니다.")

    shapes = [a.shape for a in arrays]
    if len(set(shapes)) == 1:
        return arrays

    mode_key = mode.strip().lower()
    bg = clamp_uint8(bg_value)

    heights = [s[0] for s in shapes]
    widths = [s[1] for s in shapes]

    if "오류" in mode_key or "error" in mode_key:
        shape_text = ", ".join([f"{w}x{h}" for h, w in shapes])
        raise ValueError(f"이미지 크기가 서로 다릅니다: {shape_text}")

    if "패딩" in mode_key or "pad" in mode_key:
        h = max(heights)
        w = max(widths)
        out = []
        for a in arrays:
            hh, ww = a.shape
            canvas = np.full((h, w), bg, dtype=np.uint8)
            canvas[:hh, :ww] = a
            out.append(canvas)
        return out

    if "크롭" in mode_key or "crop" in mode_key:
        h = min(heights)
        w = min(widths)
        return [a[:h, :w] for a in arrays]

    raise ValueError(f"알 수 없는 크기 처리 옵션: {mode}")


@lru_cache(maxsize=1)
def _overlay_wrapper():
    """Load only the sibling BJT wrapper, using the same alias as the mesh tool."""
    import hashlib
    import importlib.util
    import sys
    folder = Path(__file__).resolve().parent
    root = folder.parent if folder.name == "sources" else folder
    path = root / "bjt_mesh_native.py"
    if not path.is_file():
        return None
    alias = "_bjt_mesh_native_" + hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:16]
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return sys.modules.setdefault(alias, module)


def _overlay_backend():
    try:
        wrapper = _overlay_wrapper()
        if wrapper is not None:
            backend = wrapper.get_backend()
            if backend is not None and backend.can_overlay:
                return backend
    except (ImportError, AttributeError, OSError, ValueError, RuntimeError):
        pass
    return None


def overlay_arrays(
    arrays: List[np.ndarray],
    overlay_mode: str,
    threshold: int,
    material_is_white: bool,
    background_value: int,
    material_value: int,
) -> np.ndarray:
    """
    overlay_mode:
    - grayscale max: 모든 이미지 중 최대 밝기값
    - grayscale min: 모든 이미지 중 최소 밝기값
    - binary union: threshold 기준 material mask OR
    - add clamp: 모든 이미지 합산 후 255 clamp
    """
    if not arrays:
        raise ValueError("겹칠 이미지가 없습니다.")

    mode = overlay_mode.strip().lower()
    t = clamp_uint8(threshold)
    bg = clamp_uint8(background_value)
    mat = clamp_uint8(material_value)

    if "binary" in mode or "union" in mode or mode == "or":
        operation = "white" if material_is_white else "black"
    elif "add" in mode or "더하기" in mode:
        operation = "add"
    elif "min" in mode or "어두" in mode:
        operation = "min"
    else:
        operation = "max"

    backend = _overlay_backend()
    if backend is not None:
        result = backend.overlay_u8(arrays, operation, t, bg, mat)
        if result is not None:
            return result

    stack = np.stack(arrays, axis=0)
    if operation in ("white", "black"):
        if material_is_white:
            mask = np.any(stack >= t, axis=0)
        else:
            mask = np.any(stack <= t, axis=0)
        out = np.full_like(arrays[0], bg, dtype=np.uint8)
        out[mask] = mat
        return out

    if operation == "add":
        return np.clip(stack.astype(np.uint16).sum(axis=0), 0, 255).astype(np.uint8)

    if operation == "min":
        return np.min(stack, axis=0).astype(np.uint8)

    return np.max(stack, axis=0).astype(np.uint8)


@dataclass(frozen=True)
class Params:
    folders: List[Path]
    output_dir: Path
    match_mode: str
    overlay_mode: str
    size_mode: str
    threshold: int
    material_is_white: bool
    background_value: int
    material_value: int
    output_name_mode: str
    overwrite: bool


class Logger:
    def __init__(self, text_widget: tk.Text, progress_var=None, progress_label_var=None):
        self.text_widget = text_widget
        self.progress_var = progress_var
        self.progress_label_var = progress_label_var

    def write(self, msg: str):
        self.text_widget.after(0, self._append, str(msg))

    def _append(self, msg: str):
        self.text_widget.insert(tk.END, msg + "\n")
        self.text_widget.see(tk.END)

    def progress(self, percent: float, msg: str = ""):
        p = max(0.0, min(100.0, float(percent)))
        if self.progress_var is not None:
            self.text_widget.after(0, self.progress_var.set, p)
        if self.progress_label_var is not None:
            label = f"{p:.1f}%"
            if msg:
                label += f" - {msg}"
            self.text_widget.after(0, self.progress_label_var.set, label)


def format_seconds(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 60:
        return f"{sec:.0f}s"
    m, s = divmod(int(sec), 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


def _uses_sequence(output_name_mode):
    mode = output_name_mode.strip().lower()
    return "순번" in mode or "index" in mode


def build_jobs(folder_files: List[List[Path]], match_mode: str, output_name_mode: str) -> List[Tuple[List[Path], str]]:
    """
    반환: [([folder1_img, folder2_img, ...], output_name), ...]
    """
    mode = match_mode.strip().lower()
    sequence = _uses_sequence(output_name_mode)

    if "파일명" in mode or "name" in mode:
        dicts = [{p.name: p for p in files} for files in folder_files]
        common = set(dicts[0].keys())
        for d in dicts[1:]:
            common &= set(d.keys())

        names = sorted(common, key=natural_key)
        if not names:
            raise ValueError("모든 폴더에 공통으로 존재하는 파일명이 없습니다.")

        jobs = []
        for name in names:
            paths = [d[name] for d in dicts]
            if sequence:
                suffix = paths[0].suffix.lower()
                out_name = f"{len(jobs) + 1}{suffix}"
            else:
                out_name = name
            jobs.append((paths, out_name))
        return jobs

    # 기본: 정렬 순서 기준
    n = min(len(files) for files in folder_files)
    if n == 0:
        raise ValueError("처리할 이미지 쌍/묶음이 없습니다.")

    jobs = []
    for i in range(n):
        paths = [files[i] for files in folder_files]
        if sequence:
            out_name = f"{i + 1}{paths[0].suffix.lower()}"
        else:
            out_name = paths[0].name
        jobs.append((paths, out_name))
    return jobs


@dataclass(frozen=True)
class OverlayMapping:
    folders: Tuple[Path, ...]
    jobs: Tuple[Tuple[Tuple[Path, ...], str], ...]
    excluded: Tuple[Tuple[Path, ...], ...]
    origins: Tuple[Optional[int], ...]
    warnings: Tuple[str, ...]

    def review_text(self):
        lines = [*self.warnings, "", "입력 폴더와 제외 파일"]
        for i, (folder, omitted) in enumerate(zip(self.folders, self.excluded), 1):
            lines.append(f"[{i}] {folder} · 제외 {len(omitted):,}장")
            lines.extend(f"    {path.name}" for path in omitted)
        lines += ["", "출력 파일 → 각 입력 폴더의 원본 파일"]
        for sources, output in self.jobs:
            inputs = "  |  ".join(f"[{i}] {path.name}" for i, path in enumerate(sources, 1))
            lines.append(f"{output}   →   {inputs}")
        return "\n".join(lines)

    def as_record(self, params):
        return {
            "match_mode": params.match_mode,
            "output_name_mode": params.output_name_mode,
            "folders": [
                {"path": str(folder.resolve()), "first_number": origin,
                 "excluded": [path.name for path in omitted]}
                for folder, origin, omitted in zip(self.folders, self.origins, self.excluded)
            ],
            "layers": [
                {"output": output, "inputs": [path.name for path in sources]}
                for sources, output in self.jobs
            ],
        }


def analyze_mapping(folders, folder_files, match_mode, output_name_mode):
    jobs = tuple((tuple(paths), name) for paths, name in build_jobs(folder_files, match_mode, output_name_mode))
    selected = [set() for _ in folders]
    for sources, _ in jobs:
        for paths, source in zip(selected, sources):
            paths.add(source)
    excluded = tuple(tuple(path for path in files if path not in paths)
                     for files, paths in zip(folder_files, selected))

    warnings, origins, numbers = [], [], {}
    for i, (files, omitted) in enumerate(zip(folder_files, excluded), 1):
        unnumbered, ambiguous, values = [], [], []
        for path in files:
            parts = re.findall(r"[0-9]+", path.stem)
            if len(parts) == 1:
                number = int(parts[0])
                numbers[path] = number
                values.append(number)
            else:
                (ambiguous if parts else unnumbered).append(path.name)
        if unnumbered:
            warnings.append(f"[{i}] 번호 없음 {len(unnumbered):,}장 · {unnumbered[0]}")
        if ambiguous:
            warnings.append(f"[{i}] 파일명에 번호가 여러 개 있는 레이어 {len(ambiguous):,}장 · {ambiguous[0]}")
        counts = Counter(values)
        unique = sorted(counts)
        origin = numbers.get(files[0]) if files else None
        origins.append(origin)
        if origin not in (None, 0, 1):
            warnings.append(f"[{i}] 시작 번호 {origin} · 처음 번호는 0 또는 1인지 확인하세요.")
        duplicates = [number for number, count in counts.items() if count > 1]
        if duplicates:
            warnings.append(f"[{i}] 중복 번호 {len(duplicates):,}개 · 예 {duplicates[0]}")
        if any(left > right for left, right in zip(values, values[1:])):
            warnings.append(f"[{i}] 파일 정렬 순서와 레이어 번호 순서가 다릅니다.")
        gaps = [(left + 1, right - 1) for left, right in zip(unique, unique[1:]) if right > left + 1]
        if gaps:
            count = sum(end - start + 1 for start, end in gaps)
            first, last = gaps[0]
            example = str(first) if first == last else f"{first}~{last}"
            warnings.append(f"[{i}] 누락 번호 {count:,}개 · 예 {example}")
        if omitted:
            warnings.append(f"[{i}] 합성에서 제외되는 파일 {len(omitted):,}장")

    number_differences = sum(len({numbers[path] for path in paths if path in numbers}) > 1 for paths, _ in jobs)
    name_differences = sum(len({path.name for path in paths}) > 1 for paths, _ in jobs)
    if number_differences:
        warnings.append(f"서로 다른 번호가 대응된 출력 {number_differences:,}장")
    if name_differences:
        warnings.append(f"서로 다른 원본 파일명이 대응된 출력 {name_differences:,}장")
    return OverlayMapping(tuple(folders), jobs, excluded, tuple(origins), tuple(warnings))


def run_overlay(params: Params, log: Logger, cancel_event: threading.Event, *, confirm_mapping=None):
    from slice_file_safety import input_stamps, reserve_folders
    from slice_stack_publish import MAPPING_NAME, staged_stack

    folders = tuple(params.folders)
    if len(folders) < 2:
        raise ValueError("입력 폴더는 최소 2개 이상 필요합니다.")

    def check_cancelled():
        if cancel_event.is_set():
            raise CancelledError("작업이 사용자에 의해 중단되었습니다.")

    with reserve_folders("빠른 합성", read=folders, write=[params.output_dir], recover_stacks=True) as refresh:
        check_cancelled()
        folder_files = [find_images(folder) for folder in folders]
        for folder, files in zip(folders, folder_files):
            if not files:
                raise FileNotFoundError(f"이미지가 없는 폴더입니다: {folder}")
        inputs = tuple(path for files in folder_files for path in files)
        original = input_stamps(inputs)
        mapping = analyze_mapping(folders, folder_files, params.match_mode, params.output_name_mode)

        def validate_inputs():
            if [find_images(folder) for folder in folders] != folder_files or input_stamps(inputs) != original:
                raise RuntimeError("입력 레이어가 바뀌었습니다. 현재 폴더에서 대응을 다시 확인하세요.")

        if mapping.warnings:
            if confirm_mapping is None:
                raise ValueError("레이어 대응표 확인이 필요합니다.\n" + "\n".join(mapping.warnings))
            if not confirm_mapping(mapping):
                raise CancelledError("레이어 대응 확인에서 합성을 취소했습니다.")
            check_cancelled()
            refresh()
            validate_inputs()

        sequence = _uses_sequence(params.output_name_mode)
        with staged_stack(params.output_dir, inputs, (name for _, name in mapping.jobs), SUPPORTED_EXTS,
                          refresh=refresh, overwrite=params.overwrite, write_mapping=sequence) as stage:
            _compose_overlay(params, log, mapping, stage, check_cancelled)
            if sequence:
                stage.save_mapping(mapping.as_record(params))
            stack = stage.publish(refresh=refresh, validate_inputs=validate_inputs, check_cancelled=check_cancelled)
        if sequence:
            log.write(f"레이어 대응표 · {stack.folder / MAPPING_NAME}")
        log.progress(100, "완료")
        return stack


def _compose_overlay(params, log, mapping, stage, check_cancelled):
    jobs = mapping.jobs
    log.write("========== Slice Folder N-Way Overlay Tool ==========")
    log.write(f"입력 폴더 수: {len(mapping.folders):,}")
    for i, (folder, origin, omitted) in enumerate(zip(mapping.folders, mapping.origins, mapping.excluded), 1):
        start_number = f"{origin}번부터" if origin is not None else "시작 번호 미확인"
        log.write(f"[{i}] {folder} · {start_number} · 전체 {len(jobs) + len(omitted):,}장 · 제외 {len(omitted):,}장")
    log.write(f"출력 폴더: {params.output_dir}")
    log.write(f"처리 이미지 묶음 수: {len(jobs):,}")
    log.write(f"매칭 방식: {params.match_mode}")
    log.write(f"겹침 방식: {params.overlay_mode}")
    log.write(f"크기 처리: {params.size_mode}")
    log.write("====================================================")

    for warning in mapping.warnings:
        log.write(warning)

    total = len(jobs)
    start = time.time()
    input_material_total = 0
    output_material_total = 0

    for idx, (paths, out_name) in enumerate(jobs, start=1):
        check_cancelled()

        arrays = [load_gray(p) for p in paths]
        arrays = align_arrays(arrays, params.size_mode, params.background_value)

        out = overlay_arrays(
            arrays,
            params.overlay_mode,
            params.threshold,
            params.material_is_white,
            params.background_value,
            params.material_value,
        )

        stage.write_layer(out_name, lambda temporary: Image.fromarray(out, mode="L").save(temporary))

        # 통계
        t = clamp_uint8(params.threshold)
        if params.material_is_white:
            input_material_total += sum(int((a >= t).sum()) for a in arrays)
            output_material_total += int((out >= t).sum())
        else:
            input_material_total += sum(int((a <= t).sum()) for a in arrays)
            output_material_total += int((out <= t).sum())

        elapsed = time.time() - start
        per = elapsed / max(1, idx)
        remain = per * (total - idx)
        pct = idx / total * 99.0
        log.progress(pct, f"{idx:,}/{total:,} ETA {format_seconds(remain)}")

        if idx == 1:
            h, w = out.shape
            log.write("--- 첫 출력 이미지 기준 ---")
            log.write("입력:")
            for p in paths:
                log.write(f"  - {p.name}")
            log.write(f"출력: {out_name}")
            log.write(f"출력 이미지 크기: {w} x {h}")
            log.write("--------------------------")

        if idx % 20 == 0 or idx == total:
            log.write(f"progress {idx:,}/{total:,}")

    elapsed = time.time() - start
    log.write("")
    log.write("================ 합성 요약 ================")
    log.write(f"입력 폴더 수: {len(mapping.folders):,}")
    log.write(f"처리 이미지 묶음 수: {total:,}")
    log.write(f"입력 material pixel 합산: {input_material_total:,}")
    log.write(f"출력 material pixel: {output_material_total:,}")
    if input_material_total > 0:
        log.write(f"출력/입력 material 비율 참고: {output_material_total / input_material_total:.4f}")
    log.write(f"소요 시간: {format_seconds(elapsed)}")
    log.write("==========================================")
    check_cancelled()


BaseTk = TkinterDnD.Tk if TkinterDnD is not None else tk.Tk


class App(BaseTk):
    def __init__(self):
        super().__init__()
        self.title("Slice Folder N-Way Overlay Tool")
        self.geometry("1080x780")

        self.folders: List[Path] = []
        self.undo_stack = []
        self.redo_stack = []
        self._overlay_busy = False
        self.output_dir_var = tk.StringVar()

        self.match_mode_var = tk.StringVar(value="정렬 순서 기준")
        self.overlay_mode_var = tk.StringVar(value="grayscale max")
        self.size_mode_var = tk.StringVar(value="오류")
        self.threshold_var = tk.StringVar(value="128")
        self.material_is_white_var = tk.BooleanVar(value=True)
        self.background_value_var = tk.StringVar(value="0")
        self.material_value_var = tk.StringVar(value="255")
        self.output_name_mode_var = tk.StringVar(value="첫 번째 폴더 파일명")
        self.overwrite_var = tk.BooleanVar(value=True)

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_label_var = tk.StringVar(value="0.0%")

        self.cancel_event = threading.Event()
        self.worker_thread: Optional[threading.Thread] = None

        self._build_ui()
        self._setup_dnd()
        for key, fn in (("<Control-z>", self.undo_last_action), ("<Control-y>", self.redo_last_action),
                        ("<Control-Shift-Z>", self.redo_last_action)):
            self.bind_all(key, fn)

    def _build_ui(self):
        pad = {"padx": 6, "pady": 3}

        root = ttk.Frame(self)
        root.pack(fill=tk.BOTH, expand=True, padx=5, pady=2)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        root.rowconfigure(8, weight=1)

        folder_frame = ttk.LabelFrame(root, text="입력 폴더 · 여러 폴더를 끌어 놓으세요")
        folder_frame.grid(row=0, column=0, columnspan=3, sticky="nsew", padx=8, pady=4)
        folder_frame.columnconfigure(0, weight=1)
        folder_frame.rowconfigure(0, weight=1)

        self.folder_listbox = tk.Listbox(folder_frame, height=4, selectmode=tk.EXTENDED)
        self.folder_listbox.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=4)

        folder_scroll = ttk.Scrollbar(folder_frame, orient="vertical", command=self.folder_listbox.yview)
        folder_scroll.grid(row=0, column=1, sticky="ns", pady=4)
        self.folder_listbox.configure(yscrollcommand=folder_scroll.set)

        folder_buttons = ttk.Frame(folder_frame)
        folder_buttons.grid(row=0, column=2, sticky="ns", padx=8, pady=4)

        ttk.Button(folder_buttons, text="폴더 추가", command=self.add_folders_dialog).pack(fill="x", pady=3)
        ttk.Button(folder_buttons, text="선택 삭제", command=self.remove_selected_folders).pack(fill="x", pady=3)
        ttk.Button(folder_buttons, text="전체 삭제", command=self.clear_folders).pack(fill="x", pady=3)

        ttk.Label(root, text="출력 폴더").grid(row=1, column=0, sticky="w", **pad)
        self.entry_out = ttk.Entry(root, textvariable=self.output_dir_var)
        self.entry_out.grid(row=1, column=1, sticky="we", **pad)
        ttk.Button(root, text="찾기", command=self.browse_out).grid(row=1, column=2, **pad)

        settings = ttk.LabelFrame(root, text="겹치기 설정")
        settings.grid(row=2, column=0, columnspan=3, sticky="we", padx=8, pady=4)
        for c in range(6):
            settings.columnconfigure(c, weight=1)

        ttk.Label(settings, text="매칭 방식").grid(row=0, column=0, sticky="w", **pad)
        ttk.Combobox(
            settings,
            textvariable=self.match_mode_var,
            values=["정렬 순서 기준", "파일명 기준"],
            state="readonly",
        ).grid(row=0, column=1, sticky="we", **pad)

        ttk.Label(settings, text="겹침 방식").grid(row=0, column=2, sticky="w", **pad)
        ttk.Combobox(
            settings,
            textvariable=self.overlay_mode_var,
            values=["grayscale max", "grayscale min", "binary union", "add clamp"],
            state="readonly",
        ).grid(row=0, column=3, sticky="we", **pad)

        ttk.Label(settings, text="크기 처리").grid(row=0, column=4, sticky="w", **pad)
        ttk.Combobox(
            settings,
            textvariable=self.size_mode_var,
            values=["오류", "작은 이미지 패딩", "큰 이미지 크롭"],
            state="readonly",
        ).grid(row=0, column=5, sticky="we", **pad)

        ttk.Label(settings, text="임계값").grid(row=1, column=0, sticky="w", **pad)
        ttk.Entry(settings, textvariable=self.threshold_var, width=12).grid(row=1, column=1, sticky="we", **pad)

        ttk.Checkbutton(settings, text="프린팅 영역이 밝은색/흰색", variable=self.material_is_white_var).grid(row=1, column=2, columnspan=2, sticky="w", **pad)

        ttk.Label(settings, text="배경 밝기").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(settings, textvariable=self.background_value_var, width=12).grid(row=2, column=1, sticky="we", **pad)

        ttk.Label(settings, text="소재 밝기 (이진)").grid(row=2, column=2, sticky="w", **pad)
        ttk.Entry(settings, textvariable=self.material_value_var, width=12).grid(row=2, column=3, sticky="we", **pad)

        ttk.Label(settings, text="출력 파일명").grid(row=2, column=4, sticky="w", **pad)
        ttk.Combobox(
            settings,
            textvariable=self.output_name_mode_var,
            values=["첫 번째 폴더 파일명", "순번 파일명"],
            state="readonly",
        ).grid(row=2, column=5, sticky="we", **pad)

        ttk.Checkbutton(settings, text="덮어쓰기", variable=self.overwrite_var).grid(row=3, column=0, sticky="w", **pad)

        help_text = "정렬 순서는 정렬한 위치끼리, 파일명 기준은 모든 폴더에 공통인 이름끼리 합성합니다."
        ttk.Label(root, text=help_text, foreground="#555555").grid(row=3, column=0, columnspan=3, sticky="w", padx=8, pady=6)

        button_frame = ttk.Frame(root)
        button_frame.grid(row=4, column=0, columnspan=3, sticky="we", padx=8, pady=4)
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)

        self.run_button = ttk.Button(button_frame, text="빠른 합성 시작", command=self.start)
        self.run_button.grid(row=0, column=0, sticky="we", padx=(0, 5))

        self.cancel_button = ttk.Button(button_frame, text="작업 중단", command=self.cancel, state=tk.DISABLED)
        self.cancel_button.grid(row=0, column=1, sticky="we", padx=(5, 0))

        progress_frame = ttk.Frame(root)
        progress_frame.grid(row=5, column=0, columnspan=3, sticky="we", padx=8, pady=5)
        progress_frame.columnconfigure(0, weight=1)
        ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100).grid(row=0, column=0, sticky="we", padx=(0, 8))
        ttk.Label(progress_frame, textvariable=self.progress_label_var, width=36).grid(row=0, column=1, sticky="e")

        ttk.Label(root, text="로그").grid(row=8, column=0, sticky="nw", **pad)
        log_frame = ttk.Frame(root)
        log_frame.grid(row=8, column=1, columnspan=2, sticky="nsew", padx=8, pady=5)
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)

        self.log_text = tk.Text(log_frame, height=2)
        self.log_text.grid(row=0, column=0, sticky="nsew")

        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scroll.set)

    def _setup_dnd(self):
        if TkinterDnD is None or DND_FILES is None:
            return
        try:
            self.folder_listbox.drop_target_register(DND_FILES)
            self.folder_listbox.dnd_bind("<<Drop>>", self.on_drop_folders)
            self.entry_out.drop_target_register(DND_FILES)
            self.entry_out.dnd_bind("<<Drop>>", self.on_drop_out)
        except Exception:
            pass

    def _parse_drop_paths(self, data: str) -> List[Path]:
        data = str(data).strip()
        paths = []
        cur = ""
        in_brace = False
        for ch in data:
            if ch == "{":
                in_brace = True
                cur = ""
            elif ch == "}":
                in_brace = False
                if cur:
                    paths.append(Path(cur))
                    cur = ""
            elif ch == " " and not in_brace:
                if cur:
                    paths.append(Path(cur))
                    cur = ""
            else:
                cur += ch
        if cur:
            paths.append(Path(cur))
        return paths

    def refresh_folder_listbox(self):
        self.folder_listbox.delete(0, tk.END)
        for i, folder in enumerate(self.folders, start=1):
            self.folder_listbox.insert(tk.END, f"{i}. {folder}")

    def _snapshot(self):
        return tuple(self.folders), self.output_dir_var.get()

    def _edit(self):
        self.undo_stack.append(self._snapshot())
        del self.undo_stack[:-50]
        self.redo_stack.clear()

    def _travel(self, old, new, event):
        if event and event.widget.winfo_class() in ("Entry", "TEntry", "Text", "TSpinbox", "TCombobox"):
            return
        if old and not self._overlay_busy:
            new.append(self._snapshot())
            folders, output = old.pop()
            self.folders = list(folders)
            self.output_dir_var.set(output)
            self.refresh_folder_listbox()
        return "break"

    def undo_last_action(self, event=None):
        return self._travel(self.undo_stack, self.redo_stack, event)

    def redo_last_action(self, event=None):
        return self._travel(self.redo_stack, self.undo_stack, event)

    def add_folder_paths(self, folders: List[Path]):
        if self._overlay_busy:
            return
        added = 0
        for f in folders:
            if f.is_dir() and f not in self.folders:
                if not added:
                    self._edit()
                self.folders.append(f)
                added += 1
        self.refresh_folder_listbox()

        if not self.output_dir_var.get().strip() and self.folders:
            self.output_dir_var.set(str(self.folders[0].with_name(self.folders[0].name + "_N_overlay")))

        if added:
            if hasattr(self, "_recent"):
                self._recent(self.folders[-added:])
            self.log_text.insert(tk.END, f"폴더 {added}개 추가됨\n")
            self.log_text.see(tk.END)

    def add_folders_dialog(self):
        # tkinter 기본 filedialog는 askdirectory가 다중 선택을 지원하지 않아 반복 추가 방식.
        d = filedialog.askdirectory(title="입력 폴더 선택")
        if d:
            self.add_folder_paths([Path(d)])

    def remove_selected_folders(self):
        selected = list(self.folder_listbox.curselection())
        if not selected or self._overlay_busy:
            return
        self._edit()
        selected_set = set(selected)
        self.folders = [f for i, f in enumerate(self.folders) if i not in selected_set]
        self.refresh_folder_listbox()

    def clear_folders(self):
        if not self.folders or self._overlay_busy:
            return
        self._edit()
        self.folders = []
        self.refresh_folder_listbox()

    def on_drop_folders(self, event):
        paths = self._parse_drop_paths(event.data)
        folders = []
        for p in paths:
            if p.is_dir():
                folders.append(p)
            elif p.is_file():
                folders.append(p.parent)
        self.add_folder_paths(folders)

    def on_drop_out(self, event):
        paths = self._parse_drop_paths(event.data)
        if paths:
            p = paths[0]
            if p.is_file():
                p = p.parent
            self.output_dir_var.set(str(p))

    def browse_out(self):
        d = filedialog.askdirectory(title="출력 폴더 선택")
        if d:
            self.output_dir_var.set(d)

    def parse_params(self, *, preview=False) -> Params:
        if len(self.folders) < 2:
            raise ValueError("입력 폴더를 최소 2개 이상 추가하세요.")

        output_text = self.output_dir_var.get().strip()
        if not output_text and not preview:
            raise ValueError("출력 폴더를 지정하세요.")
        output_dir = Path(output_text)

        return Params(
            folders=list(self.folders),
            output_dir=output_dir,
            match_mode=self.match_mode_var.get(),
            overlay_mode=self.overlay_mode_var.get(),
            size_mode=self.size_mode_var.get(),
            threshold=int(float(self.threshold_var.get())),
            material_is_white=bool(self.material_is_white_var.get()),
            background_value=int(float(self.background_value_var.get())),
            material_value=int(float(self.material_value_var.get())),
            output_name_mode=self.output_name_mode_var.get(),
            overwrite=bool(self.overwrite_var.get()),
        )

    def _review_mapping(self, mapping, match_mode, answer):
        parent = self.winfo_toplevel()
        dialog = tk.Toplevel(parent)
        dialog.title("빠른 합성 · 레이어 대응 확인")
        dialog.geometry("930x610")
        dialog.minsize(540, 370)
        dialog.transient(parent)
        panel = ttk.Frame(dialog, padding=12)
        panel.pack(fill=tk.BOTH, expand=True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)
        excluded = sum(map(len, mapping.excluded))
        ttk.Label(panel, text=f"{match_mode} · 출력 {len(mapping.jobs):,}장 · 제외 {excluded:,}장").grid(
            row=0, column=0, sticky="w", pady=(0, 8))
        details = tk.Text(panel, wrap="none")
        details.grid(row=1, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(panel, orient="vertical", command=details.yview)
        horizontal = ttk.Scrollbar(panel, orient="horizontal", command=details.xview)
        vertical.grid(row=1, column=1, sticky="ns")
        horizontal.grid(row=2, column=0, sticky="ew")
        details.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
        details.insert("1.0", mapping.review_text())
        details.configure(state=tk.DISABLED)

        def decide(approved):
            answer.put_nowait(approved)
            dialog.destroy()

        buttons = ttk.Frame(panel)
        buttons.grid(row=3, column=0, sticky="e", pady=(10, 0))
        reject = ttk.Button(buttons, text="합성 취소", command=lambda: decide(False))
        reject.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(buttons, text="대응 확인 후 합성", command=lambda: decide(True)).pack(side=tk.LEFT)
        dialog.protocol("WM_DELETE_WINDOW", lambda: decide(False))
        dialog.bind("<Escape>", lambda _event: decide(False))
        dialog.grab_set()
        reject.focus_set()
        return dialog

    def start(self):
        if self._overlay_busy:
            return
        self.log_text.delete("1.0", tk.END)
        self.progress_var.set(0.0)
        self.progress_label_var.set("0.0%")
        self.cancel_event.clear()

        try:
            params = self.parse_params()
        except Exception as exc:
            messagebox.showerror("입력 오류", str(exc))
            return

        self.completed_stack = None
        self.run_button.config(state=tk.DISABLED)
        self.cancel_button.config(state=tk.NORMAL)

        messages = queue.SimpleQueue()
        self._overlay_busy = True
        class Events:
            tick = None
            def write(self, msg):
                messages.put(("log", msg))
            def progress(self, percent, text=""):
                self.tick = (percent, text)
        log = Events()

        def confirm_mapping(mapping):
            answer = queue.Queue(maxsize=1)
            messages.put(("대응 확인", (mapping, answer)))
            while not self.cancel_event.is_set():
                try:
                    return answer.get(timeout=0.06)
                except queue.Empty:
                    continue
            return False

        def worker():
            try:
                stack = run_overlay(params, log, self.cancel_event, confirm_mapping=confirm_mapping)
                messages.put(("완료", stack))
            except CancelledError as exc:
                messages.put(("중단", str(exc)))
            except Exception as exc:
                log.write(traceback.format_exc())
                messages.put(("오류", str(exc)))

        review = None

        def drain():
            nonlocal review
            if log.tick is not None:
                pct, text = log.tick
                self.progress_var.set(pct)
                self.progress_label_var.set(f"{pct:.1f}% · {text}")
            for _ in range(100):
                try:
                    kind, detail = messages.get_nowait()
                except queue.Empty:
                    break
                if kind == "log":
                    self.log_text.insert(tk.END, str(detail) + "\n")
                    self.log_text.see(tk.END)
                    continue
                if kind == "대응 확인":
                    mapping, answer = detail
                    if self.cancel_event.is_set():
                        answer.put_nowait(False)
                    else:
                        self.progress_label_var.set("레이어 대응 확인 대기")
                        try:
                            review = self._review_mapping(mapping, params.match_mode, answer)
                        except tk.TclError:
                            answer.put_nowait(False)
                    continue
                if review is not None and review.winfo_exists():
                    review.destroy()
                self.run_button.configure(state=tk.NORMAL)
                self.cancel_button.configure(state=tk.DISABLED)
                self._overlay_busy = False
                if kind == "완료":
                    self.completed_stack = detail
                    detail = "빠른 합성 완료 · " + str(params.output_dir)
                self.progress_label_var.set(kind)
                if hasattr(self, "_task_event"):
                    self._task_event(kind, detail)
                    if kind == "완료":
                        self._recent([params.output_dir], "output")
                if kind == "오류":
                    messagebox.showerror(kind, detail)
                elif not hasattr(self, "_task_event"):
                    messagebox.showinfo(kind, detail)
                return
            self.after(60, drain)

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        try:
            self.worker_thread.start()
        except (RuntimeError, OSError) as exc:
            messages.put(("오류", str(exc)))
        if hasattr(self, "_task_event"):
            self._task_event("시작", "빠른 합성")
        self.after(60, drain)

    def cancel(self):
        self.cancel_event.set()
        self.cancel_button.config(state=tk.DISABLED)
        self.progress_label_var.set("중단 요청됨")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    app = App()
    app.mainloop()
